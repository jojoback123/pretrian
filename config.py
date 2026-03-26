from dataclasses import dataclass, field


@dataclass
class ModelArgs:
    dim: int = 512
    n_layers: int = 8
    n_q_heads: int = 8
    n_kv_heads: int = 2
    vocab_size: int = 10000
    max_seq_len: int = 2048
    hidden_dim: int = 1536

    def __post_init__(self):
        assert self.dim % self.n_q_heads == 0, "dim must be divisible by n_q_heads"
        assert self.n_q_heads % self.n_kv_heads == 0, "n_q_heads must be divisible by n_kv_heads"

    @property
    def head_dim(self):
        return self.dim // self.n_q_heads

    @property
    def n_rep(self):
        return self.n_q_heads // self.n_kv_heads


@dataclass
class TrainConfig:
    # 训练超参数
    batch_size: int = 32
    max_iters: int = 10000
    lr: float = 6e-4
    min_lr: float = 6e-5
    warmup_iters: int = 1000
    weight_decay: float = 0.1
    max_norm: float = 1.0
    grad_accum_steps: int = 1

    # 日志 & 保存
    eval_interval: int = 100
    save_interval: int = 1000

    # 路径
    train_data_path: str = "data/train.bin"
    val_data_path: str = "data/val.bin"
    tokenizer_dir: str = "data/tokenizer"
    out_dir: str = "out"

    # 设备
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # wandb (可选)
    use_wandb: bool = False
    wandb_project: str = "zero2llm-pretrain"
    run_name: str = None
