"""
BPE 分词器训练脚本

用法:
    python -m pretrain.train_bpe --input data/train.txt --vocab_size 10000 --output data/tokenizer
"""

import os
import re
import json
import argparse
from collections import Counter, defaultdict


def train_bpe(input_path: str, vocab_size: int, special_tokens: list[str]):
    """
    训练 byte-level BPE 分词器

    返回:
        vocab: {token_id: token_bytes}
        merges: [(bytes, bytes), ...]
    """
    min_vocab_size = 256 + len(special_tokens)
    if vocab_size < min_vocab_size:
        raise ValueError(f"vocab_size 不能小于 {min_vocab_size}")

    # 初始化基础词表 (0~255 单字节)
    vocab = {i: bytes([i]) for i in range(256)}
    num_merges = vocab_size - 256 - len(special_tokens)

    print(f"基础词表: 256, 特殊token: {len(special_tokens)}, 计划merge: {num_merges}")

    with open(input_path, "r", encoding="utf-8") as f:
        text = f.read()

    # 按 special token 切分
    if special_tokens:
        special_regex = "|".join(re.escape(t) for t in special_tokens)
        parts = re.split(f"({special_regex})", text)
        train_segments = [p for p in parts if p not in special_tokens]
    else:
        train_segments = [text]

    # GPT2 预分词 + 词频统计
    gpt2_pat = re.compile(
        r"""'(?:[sdmt]|ll|ve|re)| ?\w+| ?[^\w\s]+|\s+(?!\S)|\s+"""
    )

    raw_counts = Counter()
    for segment in train_segments:
        words = gpt2_pat.findall(segment)
        for word in words:
            byte_tuple = tuple(bytes([b]) for b in word.encode("utf-8"))
            raw_counts[byte_tuple] += 1

    words_list = []
    counts_list = []
    for word_tuple, freq in raw_counts.items():
        words_list.append(list(word_tuple))
        counts_list.append(freq)

    # 初始化 pair 统计 + 倒排索引
    stats = defaultdict(int)
    indices = defaultdict(set)

    for idx, word in enumerate(words_list):
        freq = counts_list[idx]
        for i in range(len(word) - 1):
            pair = (word[i], word[i + 1])
            stats[pair] += freq
            indices[pair].add(idx)

    # 执行 merge
    merges = []
    for merge_i in range(num_merges):
        if not stats:
            break

        best_pair = max(stats.items(), key=lambda x: x[1])[0]
        merges.append(best_pair)
        new_token = best_pair[0] + best_pair[1]

        affected_words = list(indices[best_pair])

        for idx in affected_words:
            word = words_list[idx]
            freq = counts_list[idx]

            i = 0
            while i < len(word) - 1:
                if word[i] == best_pair[0] and word[i + 1] == best_pair[1]:
                    if i > 0:
                        prev_pair = (word[i - 1], word[i])
                        stats[prev_pair] -= freq

                    if i < len(word) - 2:
                        next_pair = (word[i + 1], word[i + 2])
                        stats[next_pair] -= freq

                    word[i] = new_token
                    del word[i + 1]

                    if i > 0:
                        new_prev = (word[i - 1], word[i])
                        stats[new_prev] += freq
                        indices[new_prev].add(idx)

                    if i < len(word) - 1:
                        new_next = (word[i], word[i + 1])
                        stats[new_next] += freq
                        indices[new_next].add(idx)
                else:
                    i += 1

        if best_pair in stats:
            del stats[best_pair]
        if best_pair in indices:
            del indices[best_pair]

        if (merge_i + 1) % 500 == 0:
            print(f"  merge {merge_i + 1}/{num_merges}")

    # 构建最终词表
    for pair in merges:
        vocab[len(vocab)] = pair[0] + pair[1]

    for s_tok in special_tokens:
        vocab[len(vocab)] = s_tok.encode("utf-8")

    return vocab, merges


def bytes_to_unicode():
    """GPT-2 标准 byte → unicode 映射"""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    cs = [chr(n) for n in cs]
    return dict(zip(bs, cs))


def save_tokenizer_files(vocab, merges, out_dir):
    """保存 vocab.json 和 merges.txt"""
    os.makedirs(out_dir, exist_ok=True)
    byte_encoder = bytes_to_unicode()

    # vocab.json
    json_vocab = {}
    for k, v in vocab.items():
        json_vocab[str(k)] = "".join(byte_encoder[b] for b in v)

    with open(os.path.join(out_dir, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(json_vocab, f, indent=2, ensure_ascii=False)

    # merges.txt
    with open(os.path.join(out_dir, "merges.txt"), "w", encoding="utf-8") as f:
        for p1, p2 in merges:
            s1 = "".join(byte_encoder[b] for b in p1)
            s2 = "".join(byte_encoder[b] for b in p2)
            f.write(f"{s1} {s2}\n")

    print(f"Tokenizer 已保存到 {out_dir}/")


def main():
    parser = argparse.ArgumentParser(description="训练 BPE 分词器")
    parser.add_argument("--input", type=str, required=True, help="训练语料文件路径")
    parser.add_argument("--vocab_size", type=int, default=10000, help="目标词表大小")
    parser.add_argument("--output", type=str, default="data/tokenizer", help="输出目录")
    parser.add_argument(
        "--special_tokens", type=str, nargs="*",
        default=["<|endoftext|>"], help="特殊 token 列表"
    )
    args = parser.parse_args()

    vocab, merges = train_bpe(args.input, args.vocab_size, args.special_tokens)
    print(f"训练完成: vocab={len(vocab)}, merges={len(merges)}")

    save_tokenizer_files(vocab, merges, args.output)


if __name__ == "__main__":
    main()
