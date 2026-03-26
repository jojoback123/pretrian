"""
数据预处理与批次采样

用法:
    # 将文本文件编码为 .bin (token 序列)
    python -m pretrain.data --input data/train.txt --tokenizer_dir data/tokenizer --output data/train.bin
"""

import os
import argparse
import numpy as np
import torch

from .tokenizer import BPETokenizer


def prepare_data(text_path: str, tokenizer: BPETokenizer, out_path: str):
    """将文本文件 tokenize 后保存为 np.uint16 二进制文件"""
    print(f"读取 {text_path} ...")
    with open(text_path, "r", encoding="utf-8") as f:
        text = f.read()

    print(f"Tokenizing ({len(text)} chars) ...")
    token_ids = tokenizer.encode(text)
    print(f"得到 {len(token_ids)} tokens")

    arr = np.array(token_ids, dtype=np.uint16)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    arr.tofile(out_path)
    print(f"已保存到 {out_path} ({arr.nbytes / 1024 / 1024:.2f} MB)")


def load_data(path: str) -> np.ndarray:
    """加载 .bin 文件为 memmap"""
    return np.memmap(path, dtype=np.uint16, mode="r")


def get_batch(dataset: np.ndarray, batch_size: int, context_length: int, device: str):
    """
    从 token 数据集中随机采样一个 batch

    返回:
        x: [B, T]  输入 token
        y: [B, T]  目标 token (右移一位)
    """
    n = len(dataset)
    max_idx = n - context_length - 1
    ix = torch.randint(0, max_idx + 1, (batch_size,))

    x = torch.stack([torch.from_numpy(dataset[i: i + context_length].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(dataset[i + 1: i + context_length + 1].astype(np.int64)) for i in ix])

    return x.to(device), y.to(device)


def main():
    parser = argparse.ArgumentParser(description="预处理文本数据为 token 二进制文件")
    parser.add_argument("--input", type=str, required=True, help="输入文本文件")
    parser.add_argument("--tokenizer_dir", type=str, required=True, help="tokenizer 目录")
    parser.add_argument("--output", type=str, required=True, help="输出 .bin 文件路径")
    parser.add_argument("--special_tokens", type=str, nargs="*", default=["<|endoftext|>"])
    args = parser.parse_args()

    tokenizer = BPETokenizer.from_files(args.tokenizer_dir, args.special_tokens)
    prepare_data(args.input, tokenizer, args.output)


if __name__ == "__main__":
    main()
