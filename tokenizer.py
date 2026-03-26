import os
import json
import regex as re
from collections.abc import Iterable


class BPETokenizer:
    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] = None,
    ):
        self.vocab = vocab
        self.id_to_byte = vocab
        self.byte_to_id = {v: k for k, v in vocab.items()}

        # merges -> rank 字典，rank 越小优先级越高
        self.merges = {pair: i for i, pair in enumerate(merges)}

        self.special_tokens = special_tokens or []

        # special token 正则
        if self.special_tokens:
            sorted_special = sorted(self.special_tokens, key=len, reverse=True)
            special_pattern = "|".join(re.escape(t) for t in sorted_special)
            self.special_regex = re.compile(special_pattern)
        else:
            self.special_regex = None

        # GPT2 预分词正则
        self.gpt2_pat = re.compile(
            r"""'(?:[sdmt]|ll|ve|re)|"""
            r""" ?\p{L}+|"""
            r""" ?\p{N}+|"""
            r""" ?[^\s\p{L}\p{N}]+|"""
            r""" \s+(?!\S)|"""
            r""" \s+"""
        )

    def encode(self, text: str) -> list[int]:
        """将文本编码为 token id 序列"""
        if not text:
            return []

        if not self.special_regex:
            return self._encode_text_segment(text)

        tokens = []
        last_pos = 0

        for match in self.special_regex.finditer(text):
            pre_text = text[last_pos:match.start()]
            if pre_text:
                tokens.extend(self._encode_text_segment(pre_text))

            special_bytes = match.group().encode("utf-8")
            tokens.append(self.byte_to_id[special_bytes])
            last_pos = match.end()

        remaining = text[last_pos:]
        if remaining:
            tokens.extend(self._encode_text_segment(remaining))

        return tokens

    def _encode_text_segment(self, text: str) -> list[int]:
        """对不含 special token 的文本做 BPE 编码"""
        ids = []
        pre_tokens = self.gpt2_pat.findall(text)

        for p_tok in pre_tokens:
            byte_parts = [bytes([b]) for b in p_tok.encode("utf-8")]

            while len(byte_parts) >= 2:
                best_pair = None
                min_rank = float("inf")

                for i in range(len(byte_parts) - 1):
                    pair = (byte_parts[i], byte_parts[i + 1])
                    if pair in self.merges:
                        rank = self.merges[pair]
                        if rank < min_rank:
                            min_rank = rank
                            best_pair = pair

                if best_pair is None:
                    break

                new_byte_parts = []
                i = 0
                while i < len(byte_parts):
                    if (
                        i < len(byte_parts) - 1
                        and (byte_parts[i], byte_parts[i + 1]) == best_pair
                    ):
                        new_byte_parts.append(byte_parts[i] + byte_parts[i + 1])
                        i += 2
                    else:
                        new_byte_parts.append(byte_parts[i])
                        i += 1
                byte_parts = new_byte_parts

            for part in byte_parts:
                ids.append(self.byte_to_id[part])

        return ids

    def decode(self, ids: list[int]) -> str:
        """将 token id 序列解码回字符串"""
        byte_segments = [self.id_to_byte[i] for i in ids]
        full_bytes = b"".join(byte_segments)
        return full_bytes.decode("utf-8", errors="replace")

    @classmethod
    def from_files(cls, tokenizer_dir: str, special_tokens: list[str] = None):
        """从 vocab.json + merges.txt 加载 tokenizer"""
        vocab_path = os.path.join(tokenizer_dir, "vocab.json")
        merges_path = os.path.join(tokenizer_dir, "merges.txt")

        # 加载 vocab.json
        with open(vocab_path, "r", encoding="utf-8") as f:
            json_vocab = json.load(f)

        # 构建 byte → unicode 反映射
        byte_encoder = _bytes_to_unicode()
        unicode_to_byte = {v: k for k, v in byte_encoder.items()}

        # 将 unicode 字符串还原为 bytes
        vocab = {}
        for token_id_str, unicode_str in json_vocab.items():
            token_id = int(token_id_str)
            token_bytes = bytes([unicode_to_byte[c] for c in unicode_str])
            vocab[token_id] = token_bytes

        # 加载 merges.txt
        merges = []
        with open(merges_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(" ")
                s1, s2 = parts[0], parts[1]
                b1 = bytes([unicode_to_byte[c] for c in s1])
                b2 = bytes([unicode_to_byte[c] for c in s2])
                merges.append((b1, b2))

        return cls(vocab, merges, special_tokens)


def _bytes_to_unicode():
    """GPT-2 标准的 byte → unicode 映射"""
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
