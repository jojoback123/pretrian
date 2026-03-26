import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelArgs


class Embedding(nn.Module):
    """词嵌入层: 将 token ID 映射为向量"""

    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty((num_embeddings, embedding_dim))
        )
        std = 1.0
        nn.init.trunc_normal_(self.weight, mean=0.0, std=std, a=-3 * std, b=3 * std)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.weight[token_ids]


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        rms = torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)
        x_norm = x / rms
        return self.weight * x_norm


# --------------- RoPE ---------------

def precompute_rope_freqs(head_dim, max_seq_len, device):
    """预计算 RoPE 的 cos/sin 表"""
    freqs = 1.0 / (10000 ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    pos = torch.arange(max_seq_len, device=device).float()
    angles = torch.outer(pos, freqs)  # [max_seq_len, head_dim/2]
    cos = torch.cos(angles)
    sin = torch.sin(angles)
    return cos, sin


def apply_rope(x, cos, sin):
    """
    对 q 或 k 施加旋转位置编码
    x: [B, H, T, D]
    cos, sin: [max_seq_len, D/2]  （会自动截取前 T 个位置）
    """
    B, H, T, D = x.shape
    x = x.view(B, H, T, D // 2, 2)

    x1 = x[..., 0]  # [B, H, T, D/2]
    x2 = x[..., 1]

    cos_t = cos[:T].unsqueeze(0).unsqueeze(0)  # [1, 1, T, D/2]
    sin_t = sin[:T].unsqueeze(0).unsqueeze(0)

    out1 = x1 * cos_t - x2 * sin_t
    out2 = x1 * sin_t + x2 * cos_t

    out = torch.stack((out1, out2), dim=-1)  # [B, H, T, D/2, 2]
    return out.view(B, H, T, D)


# --------------- Attention ---------------

class GQAAttention(nn.Module):
    """训练用 GQA 注意力（带 RoPE，带因果 mask，无 KV cache）"""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.n_q_heads = args.n_q_heads
        self.n_kv_heads = args.n_kv_heads
        self.head_dim = args.head_dim
        self.n_rep = args.n_rep

        self.wq = nn.Linear(args.dim, args.n_q_heads * args.head_dim, bias=False)
        self.wk = nn.Linear(args.dim, args.n_kv_heads * args.head_dim, bias=False)
        self.wv = nn.Linear(args.dim, args.n_kv_heads * args.head_dim, bias=False)
        self.wo = nn.Linear(args.n_q_heads * args.head_dim, args.dim, bias=False)

    def forward(self, x, cos, sin):
        """
        x: [B, T, C]
        cos, sin: 预计算的 RoPE 表
        """
        B, T, C = x.shape

        q = self.wq(x).view(B, T, self.n_q_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # 先 RoPE，再 GQA 扩展
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # GQA: 复制 kv head 以匹配 q head 数量
        k = k.repeat_interleave(self.n_rep, dim=1)
        v = v.repeat_interleave(self.n_rep, dim=1)

        # Scaled dot-product attention
        scores = q @ k.transpose(-2, -1) / (self.head_dim ** 0.5)

        # 因果 mask
        mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        scores = scores.masked_fill(mask, float("-inf"))

        attn = torch.softmax(scores, dim=-1)
        out = attn @ v

        out = out.transpose(1, 2).contiguous().view(B, T, self.n_q_heads * self.head_dim)
        return self.wo(out)


class GQAAttentionWithCache(nn.Module):
    """推理用 GQA 注意力（带 KV Cache）"""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.n_q_heads = args.n_q_heads
        self.n_kv_heads = args.n_kv_heads
        self.head_dim = args.head_dim
        self.n_rep = args.n_rep
        self.max_seq_len = args.max_seq_len

        self.wq = nn.Linear(args.dim, args.n_q_heads * args.head_dim, bias=False)
        self.wk = nn.Linear(args.dim, args.n_kv_heads * args.head_dim, bias=False)
        self.wv = nn.Linear(args.dim, args.n_kv_heads * args.head_dim, bias=False)
        self.wo = nn.Linear(args.n_q_heads * args.head_dim, args.dim, bias=False)

        self.k_cache = None
        self.v_cache = None

    def forward(self, x, start_pos, cos, sin):
        B, T, C = x.shape

        q = self.wq(x).view(B, T, self.n_q_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # RoPE — 注意推理时用 start_pos 偏移
        q = apply_rope(q, cos[start_pos:], sin[start_pos:])
        k = apply_rope(k, cos[start_pos:], sin[start_pos:])

        # 初始化 cache
        if self.k_cache is None:
            self.k_cache = torch.zeros(
                B, self.n_kv_heads, self.max_seq_len, self.head_dim,
                device=x.device, dtype=x.dtype
            )
            self.v_cache = torch.zeros(
                B, self.n_kv_heads, self.max_seq_len, self.head_dim,
                device=x.device, dtype=x.dtype
            )

        # 写入 cache
        self.k_cache[:, :, start_pos:start_pos + T, :] = k
        self.v_cache[:, :, start_pos:start_pos + T, :] = v

        # 读取全部已缓存的 kv
        k = self.k_cache[:, :, :start_pos + T, :]
        v = self.v_cache[:, :, :start_pos + T, :]

        # GQA 扩展
        k = k.repeat_interleave(self.n_rep, dim=1)
        v = v.repeat_interleave(self.n_rep, dim=1)

        # Attention（推理时无需因果 mask，因为只看已生成的 token）
        scores = q @ k.transpose(-2, -1) / (self.head_dim ** 0.5)
        attn = torch.softmax(scores, dim=-1)
        out = attn @ v

        out = out.transpose(1, 2).contiguous().view(B, T, self.n_q_heads * self.head_dim)
        return self.wo(out)

    def reset_cache(self):
        self.k_cache = None
        self.v_cache = None


# --------------- FFN ---------------

class SwiGLU(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)  # up
        self.w2 = nn.Linear(dim, hidden_dim, bias=False)   # gate
        self.w3 = nn.Linear(hidden_dim, dim, bias=False)   # down

    def forward(self, x):
        return self.w3(F.silu(self.w2(x)) * self.w1(x))


# --------------- Transformer Block ---------------

class TransformerBlock(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.attn_norm = RMSNorm(args.dim)
        self.attn = GQAAttention(args)
        self.ffn_norm = RMSNorm(args.dim)
        self.mlp = SwiGLU(args.dim, args.hidden_dim)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.attn_norm(x), cos, sin)
        x = x + self.mlp(self.ffn_norm(x))
        return x


# --------------- 完整语言模型（训练用）---------------

class TransformerLM(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args

        self.token_embeddings = Embedding(args.vocab_size, args.dim)
        self.layers = nn.ModuleList([
            TransformerBlock(args) for _ in range(args.n_layers)
        ])
        self.norm = RMSNorm(args.dim)
        self.lm_head = nn.Linear(args.dim, args.vocab_size, bias=False)

        # 预计算 RoPE
        cos, sin = precompute_rope_freqs(args.head_dim, args.max_seq_len, device="cpu")
        self.register_buffer("rope_cos", cos)
        self.register_buffer("rope_sin", sin)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        token_ids: [B, T]
        returns: logits [B, T, vocab_size]
        """
        x = self.token_embeddings(token_ids)  # [B, T, dim]

        for layer in self.layers:
            x = layer(x, self.rope_cos, self.rope_sin)

        x = self.norm(x)
        return self.lm_head(x)


# --------------- 损失函数 ---------------

def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """
    手写交叉熵损失 (数值稳定版本)
    logits: [B, T, vocab_size]
    targets: [B, T]
    """
    # flatten 到二维
    B, T, V = logits.shape
    logits = logits.view(B * T, V)
    targets = targets.view(B * T)

    # log-sum-exp trick
    m = torch.max(logits, dim=-1, keepdim=True).values
    target_logits = torch.gather(logits, dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)

    shifted = logits - m
    log_sum_exp = m.squeeze(-1) + torch.log(torch.sum(torch.exp(shifted), dim=-1))

    loss = log_sum_exp - target_logits
    return torch.mean(loss)
