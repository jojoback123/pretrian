"""
预训练主脚本

用法:
    python -m pretrain.train \
        --train_data data/train.bin \
        --val_data data/val.bin \
        --tokenizer_dir data/tokenizer \
        --vocab_size 10000 \
        --dim 512 \
        --n_layers 8 \
        --n_q_heads 8 \
        --n_kv_heads 2 \
        --max_seq_len 256 \
        --batch_size 32 \
        --max_iters 10000
"""

import os
import argparse
import torch

from .config import ModelArgs, TrainConfig
from .model import TransformerLM, cross_entropy
from .optimizer import AdamW, clip_gradient_norm, get_lr_cosine_schedule
from .data import load_data, get_batch


def save_checkpoint(model, optimizer, iteration, path):
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "iteration": iteration,
    }
    torch.save(checkpoint, path)
    print(f"Checkpoint 已保存: {path} (iter={iteration})")


def load_checkpoint(path, model, optimizer):
    checkpoint = torch.load(path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint["iteration"]


def train(model_args: ModelArgs, train_cfg: TrainConfig):
    device = train_cfg.device
    print(f"Device: {device}")

    # 1. 加载数据
    train_data = load_data(train_cfg.train_data_path)
    val_data = load_data(train_cfg.val_data_path)
    print(f"训练集: {len(train_data)} tokens, 验证集: {len(val_data)} tokens")

    # 2. 初始化模型
    model = TransformerLM(model_args).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {num_params / 1e6:.2f}M")

    # 3. 初始化优化器
    optimizer = AdamW(
        model.parameters(),
        lr=train_cfg.lr,
        weight_decay=train_cfg.weight_decay,
    )

    # 4. 恢复检查点
    start_iter = 0
    ckpt_path = os.path.join(train_cfg.out_dir, "ckpt.pt")
    if os.path.exists(ckpt_path):
        start_iter = load_checkpoint(ckpt_path, model, optimizer)
        print(f"从 iter={start_iter} 恢复训练")

    os.makedirs(train_cfg.out_dir, exist_ok=True)

    # 5. 可选 wandb
    if train_cfg.use_wandb:
        import wandb
        wandb.init(
            project=train_cfg.wandb_project,
            name=train_cfg.run_name,
            config={**vars(model_args), **vars(train_cfg)},
        )

    # 6. 训练循环
    context_length = model_args.max_seq_len

    for it in range(start_iter, train_cfg.max_iters):
        # 学习率调度
        lr = get_lr_cosine_schedule(
            it, train_cfg.lr, train_cfg.min_lr,
            train_cfg.warmup_iters, train_cfg.max_iters,
        )
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        # 前向 + 损失
        model.train()
        x, y = get_batch(train_data, train_cfg.batch_size, context_length, device)
        logits = model(x)
        loss = cross_entropy(logits, y)

        # 反向 + 梯度裁剪 + 更新
        optimizer.zero_grad()
        loss.backward()
        grad_norm = clip_gradient_norm(model.parameters(), train_cfg.max_norm)
        optimizer.step()

        # 验证 & 日志
        if it % train_cfg.eval_interval == 0 or it == train_cfg.max_iters - 1:
            model.eval()
            with torch.no_grad():
                vx, vy = get_batch(val_data, train_cfg.batch_size, context_length, device)
                v_logits = model(vx)
                v_loss = cross_entropy(v_logits, vy)

            print(
                f"[iter {it:>6d}] "
                f"train_loss={loss.item():.4f}  "
                f"val_loss={v_loss.item():.4f}  "
                f"lr={lr:.2e}  "
                f"grad_norm={grad_norm:.2f}"
            )

            if train_cfg.use_wandb:
                import wandb
                wandb.log({
                    "train/loss": loss.item(),
                    "val/loss": v_loss.item(),
                    "lr": lr,
                    "grad_norm": grad_norm,
                    "iter": it,
                })

        # 保存检查点
        if it > 0 and it % train_cfg.save_interval == 0:
            save_checkpoint(model, optimizer, it, ckpt_path)

    # 保存最终模型
    final_path = os.path.join(train_cfg.out_dir, "ckpt_final.pt")
    save_checkpoint(model, optimizer, train_cfg.max_iters, final_path)

    if train_cfg.use_wandb:
        import wandb
        wandb.finish()

    print("训练完成!")


def main():
    parser = argparse.ArgumentParser(description="预训练 Transformer LM")

    # 模型参数
    parser.add_argument("--dim", type=int, default=512)
    parser.add_argument("--n_layers", type=int, default=8)
    parser.add_argument("--n_q_heads", type=int, default=8)
    parser.add_argument("--n_kv_heads", type=int, default=2)
    parser.add_argument("--vocab_size", type=int, default=10000)
    parser.add_argument("--max_seq_len", type=int, default=256)
    parser.add_argument("--hidden_dim", type=int, default=1536)

    # 训练参数
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_iters", type=int, default=10000)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--min_lr", type=float, default=6e-5)
    parser.add_argument("--warmup_iters", type=int, default=1000)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--max_norm", type=float, default=1.0)

    # 路径
    parser.add_argument("--train_data", type=str, required=True)
    parser.add_argument("--val_data", type=str, required=True)
    parser.add_argument("--tokenizer_dir", type=str, default="data/tokenizer")
    parser.add_argument("--out_dir", type=str, default="out")

    # 日志
    parser.add_argument("--eval_interval", type=int, default=100)
    parser.add_argument("--save_interval", type=int, default=1000)
    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument("--run_name", type=str, default=None)

    # 设备
    parser.add_argument("--device", type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")

    args = parser.parse_args()

    model_args = ModelArgs(
        dim=args.dim,
        n_layers=args.n_layers,
        n_q_heads=args.n_q_heads,
        n_kv_heads=args.n_kv_heads,
        vocab_size=args.vocab_size,
        max_seq_len=args.max_seq_len,
        hidden_dim=args.hidden_dim,
    )

    train_cfg = TrainConfig(
        batch_size=args.batch_size,
        max_iters=args.max_iters,
        lr=args.lr,
        min_lr=args.min_lr,
        warmup_iters=args.warmup_iters,
        weight_decay=args.weight_decay,
        max_norm=args.max_norm,
        eval_interval=args.eval_interval,
        save_interval=args.save_interval,
        train_data_path=args.train_data,
        val_data_path=args.val_data,
        tokenizer_dir=args.tokenizer_dir,
        out_dir=args.out_dir,
        device=args.device,
        use_wandb=args.use_wandb,
        run_name=args.run_name,
    )

    train(model_args, train_cfg)


if __name__ == "__main__":
    main()
