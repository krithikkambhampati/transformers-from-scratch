"""
From-scratch Byte-Pair Encoding (BPE) tokenizer.
Supports 'char' and 'byte' modes.
"""

import json
import os
import re
from collections import defaultdict

# Special tokens
PAD_TOKEN = "<pad>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"
EOW_TOKEN = "</w>"  # end-of-word marker for char mode

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3


def _binary_string_to_bytes(binary_str: str, bits: int = 8) -> list:
    """Groups a binary string into byte values."""
    remainder = len(binary_str) % bits
    if remainder:
        binary_str += "0" * (bits - remainder)
    return [int(binary_str[i : i + bits], 2) for i in range(0, len(binary_str), bits)]


class BPETokenizer:
    """Byte-Pair Encoding tokenizer."""

    def __init__(self, mode: str = "char"):
        if mode not in ("char", "byte"):
            raise ValueError(f"mode must be 'char' or 'byte', got '{mode}'")
        self.mode = mode
        self.merges = []  # list of tuples: [ (tok_a, tok_b), ... ]
        self.merge_ranks = {}  # (tok_a, tok_b) -> int (priority rank)
        self.vocab = {}  # token_str -> token_id
        self.id_to_token = {}  # token_id -> token_str
        self.trained = False

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def _pre_tokenize(self, text: str) -> list:
        """Splits raw text into a list of word tuples."""
        text = text.strip()
        if not text:
            return []

        if self.mode == "byte":
            byte_vals = _binary_string_to_bytes(text)
            return [tuple(f"<b{b}>" for b in byte_vals)]
        else:
            words = text.split()
            return [tuple(list(w) + [EOW_TOKEN]) for w in words if w]

    def train(self, texts: list, vocab_size: int, min_frequency: int = 2) -> None:
        """Learns BPE merge rules from the given corpus of texts."""
        print(f"[BPE-{self.mode}] Starting training for target vocab size = {vocab_size}...")

        # 1. Pre-tokenize and count word frequencies
        word_freqs = defaultdict(int)
        for text in texts:
            for word_tuple in self._pre_tokenize(text):
                word_freqs[word_tuple] += 1

        total_words = len(word_freqs)
        total_tokens = sum(len(w) * f for w, f in word_freqs.items())
        print(f"[BPE-{self.mode}] {total_words:,} unique words, {total_tokens:,} base tokens.")

        # 2. Represent corpus as a list of [tokens_list, freq]
        corpus = [[list(w), f] for w, f in word_freqs.items()]
        del word_freqs

        # 3. Base vocabulary with special tokens
        base_tokens = set()
        for entry in corpus:
            base_tokens.update(entry[0])

        self.vocab = {
            PAD_TOKEN: PAD_ID,
            BOS_TOKEN: BOS_ID,
            EOS_TOKEN: EOS_ID,
            UNK_TOKEN: UNK_ID,
        }
        for tok in sorted(base_tokens):
            if tok not in self.vocab:
                self.vocab[tok] = len(self.vocab)

        print(f"[BPE-{self.mode}] Initial base vocab: {len(self.vocab)} tokens.")

        # 4. Inverted index: pair -> set of word indices, and pair -> total frequency
        pair_freqs = defaultdict(int)
        pair_to_word_indices = defaultdict(set)

        for idx, (word, freq) in enumerate(corpus):
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                pair_freqs[pair] += freq
                pair_to_word_indices[pair].add(idx)

        # 5. Iteratively learn merge rules
        n_merges_target = max(0, vocab_size - len(self.vocab))
        self.merges = []
        self.merge_ranks = {}

        for step in range(n_merges_target):
            if not pair_freqs:
                break

            # Find best pair with maximum frequency
            best_pair = max(pair_freqs, key=pair_freqs.get)
            best_freq = pair_freqs[best_pair]

            if best_freq < min_frequency:
                print(f"[BPE-{self.mode}] Stopping at step {step}: best pair frequency {best_freq} < {min_frequency}")
                break

            a, b = best_pair
            merged_token = a + b

            # Register merge rule and new token in vocab
            self.merges.append(best_pair)
            self.merge_ranks[best_pair] = step
            self.vocab[merged_token] = len(self.vocab)

            # Update words that contain best_pair
            affected_indices = list(pair_to_word_indices.pop(best_pair, set()))
            pair_freqs.pop(best_pair, None)

            for idx in affected_indices:
                word, freq = corpus[idx]
                
                # Subtract old pairs
                for i in range(len(word) - 1):
                    p = (word[i], word[i + 1])
                    pair_freqs[p] -= freq
                    if pair_freqs[p] <= 0:
                        del pair_freqs[p]

                new_word = []
                i = 0
                n_w = len(word)
                while i < n_w:
                    if i < n_w - 1 and word[i] == a and word[i + 1] == b:
                        new_word.append(merged_token)
                        i += 2
                    else:
                        new_word.append(word[i])
                        i += 1

                corpus[idx][0] = new_word
                
                # Add new pairs
                for i in range(len(new_word) - 1):
                    p = (new_word[i], new_word[i + 1])
                    pair_freqs[p] += freq
                    pair_to_word_indices[p].add(idx)

            if (step + 1) % 200 == 0 or step < 3:
                print(f"  Merge {step + 1}/{n_merges_target}: {a!r} + {b!r} -> {merged_token!r} (freq={best_freq})")

        self.id_to_token = {v: k for k, v in self.vocab.items()}
        self.trained = True
        print(f"[BPE-{self.mode}] Training finished: Vocab={self.vocab_size}, Merges={len(self.merges)}")

    def _encode_word(self, tokens: list) -> list:
        """Applies BPE merges to a single word's token list using merge ranks."""
        if len(tokens) <= 1:
            return tokens

        while True:
            # Find all valid merge pairs in the current word
            pairs = [(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)]
            valid = [(p, self.merge_ranks[p]) for p in pairs if p in self.merge_ranks]
            if not valid:
                break

            # Select the merge with lowest rank (earliest learned rule)
            best_pair, _ = min(valid, key=lambda x: x[1])
            a, b = best_pair
            merged = a + b

            new_tokens = []
            i = 0
            while i < len(tokens):
                if i < len(tokens) - 1 and tokens[i] == a and tokens[i + 1] == b:
                    new_tokens.append(merged)
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1
            tokens = new_tokens
            if len(tokens) <= 1:
                break

        return tokens

    def encode(self, text: str, add_special_tokens: bool = True) -> list:
        """Encodes text into a list of integer token IDs."""
        if not self.trained:
            raise RuntimeError("BPETokenizer has not been trained or loaded yet.")

        ids = []
        if add_special_tokens:
            ids.append(BOS_ID)

        for word_tuple in self._pre_tokenize(text):
            merged_tokens = self._encode_word(list(word_tuple))
            ids.extend(self.vocab.get(t, UNK_ID) for t in merged_tokens)

        if add_special_tokens:
            ids.append(EOS_ID)

        return ids

    def decode(self, ids: list) -> str:
        """Decodes a list of token IDs back into human-readable string."""
        tokens = []
        for tid in ids:
            if tid in (PAD_ID, BOS_ID, EOS_ID):
                continue
            tok = self.id_to_token.get(tid, UNK_TOKEN)
            if tok == UNK_TOKEN:
                continue
            tokens.append(tok)

        if self.mode == "byte":
            byte_vals = []
            for tok in tokens:
                for match in re.finditer(r"<b(\d+)>", tok):
                    byte_vals.append(int(match.group(1)))
            return bytes(byte_vals).decode("utf-8", errors="replace")
        else:
            text = "".join(tokens)
            text = text.replace(EOW_TOKEN, " ")
            return text.rstrip()

    def save(self, path: str) -> None:
        """Saves tokenizer state to JSON."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        data = {
            "mode": self.mode,
            "vocab": self.vocab,
            "merges": [list(m) for m in self.merges],
        }
        with open(path, "w") as f:
            json.dump(data, f)
        print(f"[BPE] Saved to {path}")

    def load(self, path: str):
        """Loads tokenizer state from JSON."""
        with open(path) as f:
            data = json.load(f)
        self.mode = data["mode"]
        self.vocab = data["vocab"]
        self.merges = [tuple(m) for m in data["merges"]]
        self.merge_ranks = {m: i for i, m in enumerate(self.merges)}
        self.id_to_token = {v: k for k, v in self.vocab.items()}
        self.trained = True
        print(f"[BPE] Loaded from {path} (vocab={self.vocab_size}, merges={len(self.merges)})")
        return self

    def __repr__(self):
        return f"BPETokenizer(mode='{self.mode}', vocab_size={self.vocab_size}, merges={len(self.merges)})"
