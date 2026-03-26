"""
使用 KV Cache 的推理生成脚本

用法:
    python -m pretrain.generate \
        --checkpoint out/ckpt_final.pt \
        --tokenizer_dir data/tokenizer \
        --prompt "Once upon a time" \
        --max_new_tokens 200
"""

import argparse
import torch
import torch.nn as nn

from .config import ModelArgs
from .model import (
    Embedding, RMSNorm, GQAAttentionWithCache, SwiGLU,
    precompute_rope_freqs,
)
from .tokenizer import BPETokenizer


class TransformerBlockInfer(nn.Module):
    """推理用 TransformerBlock，使用 KV Cache 版本的 Attention"""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.attn_norm = RMSNorm(args.dim)
        self.attn = GQAAttentionWithCache(args)
        self.ffn_norm = RMSNorm(args.dim)
        self.mlp = SwiGLU(args.dim, args.hidden_dim)

    def forward(self, x, start_pos, cos, sin):
        x = x + self.attn(self.attn_norm(x), start_pos, cos, sin)
        x = x + self.mlp(self.ffn_norm(x))
        return x


class TransformerLMInfer(nn.Module):
    """推理用语言模型，带 KV Cache"""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args

        self.token_embeddings = Embedding(args.vocab_size, args.dim)
        self.layers = nn.ModuleList([
            TransformerBlockInfer(args) for _ in range(args.n_layers)
        ])
        self.norm = RMSNorm(args.dim)
        self.lm_head = nn.Linear(args.dim, args.vocab_size, bias=False)

        cos, sin = precompute_rope_freqs(args.head_dim, args.max_seq_len, device="cpu")
        self.register_buffer("rope_cos", cos)
        self.register_buffer("rope_sin", sin)

    def forward(self, token_ids: torch.Tensor, start_pos: int) -> torch.Tensor:
        x = self.token_embeddings(token_ids)
        for layer in self.layers:
            x = layer(x, start_pos, self.rope_cos, self.rope_sin)
        x = self.norm(x)
        return self.lm_head(x)

    def reset_cache(self):
        for layer in self.layers:
            layer.attn.reset_cache()

    @torch.no_grad()
    def generate(self, prompt_ids: torch.Tensor, max_new_tokens: int,
                 temperature: float = 1.0, top_p: float = 1.0,
                 eos_token_id: int = None) -> torch.Tensor:
        """自回归生成，使用 KV Cache"""
        self.eval()
        self.reset_cache()

        B, S = prompt_ids.shape
        generated = prompt_ids.clone()

        # Prefill: 一次性处理整个 prompt
        logits = self.forward(prompt_ids, start_pos=0)  # [B, S, V]
        next_logits = logits[:, -1, :]  # [B, V]

        for step in range(max_new_tokens):
            # 采样
            next_token = _sample(next_logits, temperature, top_p)  # [B, 1]
            generated = torch.cat([generated, next_token], dim=1)

            if eos_token_id is not None and (next_token == eos_token_id).all():
                break

            # Decode: 每次只输入新 token
            cur_pos = S + step
            if cur_pos >= self.args.max_seq_len - 1:
                break

            next_logits = self.forward(next_token, start_pos=cur_pos)[:, -1, :]

        return generated


def _sample(logits: torch.Tensor, temperature: float, top_p: float) -> torch.Tensor:
    """温度 + top-p 采样"""
    if temperature != 1.0:
        logits = logits / (temperature + 1e-8)

    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)

        sorted_indices_to_remove = cumulative_probs > top_p
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = False

        indices_to_remove = sorted_indices_to_remove.scatter(
            1, sorted_indices, sorted_indices_to_remove
        )
        logits = logits.masked_fill(indices_to_remove, float("-inf"))

    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


def load_model_for_inference(checkpoint_path: str, model_args: ModelArgs, device: str):
    """
    从训练 checkpoint 加载权重到推理模型
    训练模型用 GQAAttention，推理模型用 GQAAttentionWithCache，
    但权重 (wq, wk, wv, wo) 完全相同，可以直接加载。
    """
    # 加载训练时保存的 state_dict
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    train_state = ckpt["model_state_dict"]

    # 创建推理模型
    model = TransformerLMInfer(model_args).to(device)

    # 直接加载（层名完全一致：layers.0.attn.wq.weight 等）
    model.load_state_dict(train_state, strict=True)
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser(description="使用 KV Cache 生成文本")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--tokenizer_dir", type=str, required=True)
    parser.add_argument("--prompt", type=str, default="Once upon a time")
    parser.add_argument("--max_new_tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_p", type=float, default=0.9)

    # 模型参数（需要与训练时一致）
    parser.add_argument("--dim", type=int, default=512)
    parser.add_argument("--n_layers", type=int, default=8)
    parser.add_argument("--n_q_heads", type=int, default=8)
    parser.add_argument("--n_kv_heads", type=int, default=2)
    parser.add_argument("--vocab_size", type=int, default=10000)
    parser.add_argument("--max_seq_len", type=int, default=2048)
    parser.add_argument("--hidden_dim", type=int, default=1536)

    parser.add_argument("--device", type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--special_tokens", type=str, nargs="*", default=["<|endoftext|>"])

    args = parser.parse_args()

    model_args = ModelArgs(
        dim=args.dim, n_layers=args.n_layers,
        n_q_heads=args.n_q_heads, n_kv_heads=args.n_kv_heads,
        vocab_size=args.vocab_size, max_seq_len=args.max_seq_len,
        hidden_dim=args.hidden_dim,
    )

    # 加载 tokenizer
    tokenizer = BPETokenizer.from_files(args.tokenizer_dir, args.special_tokens)

    # 加载模型
    model = load_model_for_inference(args.checkpoint, model_args, args.device)

    # 编码 prompt
    prompt_ids = tokenizer.encode(args.prompt)
    prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=args.device)

    print(f"Prompt: {args.prompt}")
    print(f"Prompt tokens: {len(prompt_ids)}")
    print("---")

    # 生成
    output_ids = model.generate(
        prompt_tensor,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )

    # 解码输出
    output_text = tokenizer.decode(output_ids[0].tolist())
    print(output_text)


if __name__ == "__main__":
    main()
