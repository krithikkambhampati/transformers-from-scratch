import os
import torch
from torch.utils.data import Dataset, DataLoader

from src.tokenizer import BPETokenizer
from src.models.blt import (
    BYTE_VOCAB_SIZE,
    PATCH_SIZE,
    PAD_BYTE_ID,
    BOS_BYTE_ID,
    EOS_BYTE_ID,
    binary_string_to_bytes,
    text_to_bytes,
    bytes_to_text,
)

DATA_DIR = "dataset"
CIPHER_FILE = os.path.join(DATA_DIR, "brown_cipher.txt")
PLAIN_FILE = os.path.join(DATA_DIR, "brown_plain.txt")

TOKENIZER_DIR = "dataset/tokenizers"
CIPHER_TOK_FILE = os.path.join(TOKENIZER_DIR, "cipher_bpe.json")
PLAIN_TOK_FILE = os.path.join(TOKENIZER_DIR, "plain_bpe.json")

TRAIN_SPLIT = 0.8
VAL_SPLIT = 0.1
TEST_SPLIT = 0.1

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3

BITS_PER_BYTE = 8


# ─────────────────────────────────────────────────────────────────────
# Tokenizer training & loading
# ─────────────────────────────────────────────────────────────────────

def get_or_train_tokenizers(cipher_vocab_size: int = 1000, plain_vocab_size: int = 4000):
    os.makedirs(TOKENIZER_DIR, exist_ok=True)

    with open(CIPHER_FILE) as f:
        cipher_lines = [line.strip() for line in f if line.strip()]
    with open(PLAIN_FILE) as f:
        plain_lines = [line.strip() for line in f if line.strip()]

    n_train = int(len(cipher_lines) * TRAIN_SPLIT)
    train_cipher = cipher_lines[:n_train]
    train_plain = plain_lines[:n_train]

    cipher_tok = BPETokenizer(mode="byte")
    if os.path.exists(CIPHER_TOK_FILE):
        cipher_tok.load(CIPHER_TOK_FILE)
    else:
        cipher_tok.train(train_cipher, vocab_size=cipher_vocab_size)
        cipher_tok.save(CIPHER_TOK_FILE)

    plain_tok = BPETokenizer(mode="char")
    if os.path.exists(PLAIN_TOK_FILE):
        plain_tok.load(PLAIN_TOK_FILE)
    else:
        plain_tok.train(train_plain, vocab_size=plain_vocab_size)
        plain_tok.save(PLAIN_TOK_FILE)

    return cipher_tok, plain_tok


# ─────────────────────────────────────────────────────────────────────
# Byte Conversion Helpers (Fixed Patching)
# ─────────────────────────────────────────────────────────────────────

def _pad_seq_to_patch_multiple(byte_ids: list, patch_size: int = PATCH_SIZE) -> list:
    """Pad a byte-id list with PAD_BYTE_ID so its length is a multiple of patch_size."""
    rem = len(byte_ids) % patch_size
    if rem:
        byte_ids = byte_ids + [PAD_BYTE_ID] * (patch_size - rem)
    return byte_ids


def cipher_to_byte_ids(cipher_str: str, max_bytes: int = None) -> list:
    byte_ids = binary_string_to_bytes(cipher_str, BITS_PER_BYTE)
    if max_bytes is not None and len(byte_ids) > max_bytes:
        byte_ids = byte_ids[:max_bytes]
    return _pad_seq_to_patch_multiple(byte_ids, PATCH_SIZE)


def plain_to_byte_ids(plain_str: str, max_bytes: int = None) -> list:
    byte_ids = text_to_bytes(plain_str)
    if max_bytes is not None and len(byte_ids) > max_bytes - 1:
        byte_ids = byte_ids[:max_bytes - 1]
    byte_ids.append(EOS_BYTE_ID)
    return _pad_seq_to_patch_multiple(byte_ids, PATCH_SIZE)


# ─────────────────────────────────────────────────────────────────────
# C1-C4 Dataset
# ─────────────────────────────────────────────────────────────────────

class TokenizedDataset(Dataset):
    """Dataset for C1-C4 (learned subword tokenization)."""

    def __init__(
        self,
        cipher_lines: list,
        plain_lines: list,
        cipher_tok: BPETokenizer,
        plain_tok: BPETokenizer,
        max_src_len: int = 2700,
        max_tgt_len: int = 700,
    ):
        self.cipher_tok = cipher_tok
        self.plain_tok = plain_tok
        self.max_src_len = max_src_len
        self.max_tgt_len = max_tgt_len

        self.data = []
        for cipher, plain in zip(cipher_lines, plain_lines):
            src = cipher_tok.encode(cipher, add_special_tokens=True)[:max_src_len]
            if src[-1] != EOS_ID:
                src[-1] = EOS_ID

            tgt = plain_tok.encode(plain, add_special_tokens=True)[:max_tgt_len]
            if tgt[-1] != EOS_ID:
                tgt[-1] = EOS_ID

            self.data.append((src, tgt))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        src, tgt = self.data[idx]
        return torch.tensor(src, dtype=torch.long), torch.tensor(tgt, dtype=torch.long)


# ─────────────────────────────────────────────────────────────────────
# C5 Dataset (Fixed-Size Patching)
# ─────────────────────────────────────────────────────────────────────

class ByteDataset(Dataset):
    """Dataset for C5 (token-free BLT) with fixed patch size."""

    def __init__(
        self,
        cipher_lines: list,
        plain_lines: list,
        max_src_bytes: int = 2672,
        max_tgt_bytes: int = 2672,
    ):
        self.max_src_bytes = max_src_bytes
        self.max_tgt_bytes = max_tgt_bytes

        self.data = []
        for cipher, plain in zip(cipher_lines, plain_lines):
            src = cipher_to_byte_ids(cipher, max_bytes=max_src_bytes)
            tgt = plain_to_byte_ids(plain, max_bytes=max_tgt_bytes)
            self.data.append((src, tgt))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        src, tgt = self.data[idx]
        return torch.tensor(src, dtype=torch.long), torch.tensor(tgt, dtype=torch.long)


# ─────────────────────────────────────────────────────────────────────
# Collate functions
# ─────────────────────────────────────────────────────────────────────

def collate_tokenized(batch):
    """For C1-C4: standard pad to max in batch."""
    srcs, tgts = zip(*batch)
    max_src = max(s.size(0) for s in srcs)
    max_tgt = max(t.size(0) for t in tgts)

    src_padded = torch.full((len(srcs), max_src), PAD_ID, dtype=torch.long)
    tgt_padded = torch.full((len(tgts), max_tgt), PAD_ID, dtype=torch.long)

    for i, (s, t) in enumerate(zip(srcs, tgts)):
        src_padded[i, :s.size(0)] = s
        tgt_padded[i, :t.size(0)] = t

    return {"src": src_padded, "tgt": tgt_padded}


def _ceil_multiple(n: int, m: int) -> int:
    return ((n + m - 1) // m) * m


def collate_bytes(batch):
    """For BLT (C5): pads byte sequences keeping patch alignment."""
    srcs, tgts = zip(*batch)
    max_src = max(s.size(0) for s in srcs)
    max_tgt = max(t.size(0) for t in tgts)

    max_src = _ceil_multiple(max_src, PATCH_SIZE)
    max_tgt = _ceil_multiple(max_tgt, PATCH_SIZE)

    src_padded = torch.full((len(srcs), max_src), PAD_BYTE_ID, dtype=torch.long)
    tgt_padded = torch.full((len(tgts), max_tgt), PAD_BYTE_ID, dtype=torch.long)

    for i, (s, t) in enumerate(zip(srcs, tgts)):
        src_padded[i, :s.size(0)] = s
        tgt_padded[i, :t.size(0)] = t

    return {"src": src_padded, "tgt": tgt_padded}


def segment_dataset(cipher_lines, plain_lines, chunk_chars=64):
    chunked_cipher = []
    chunked_plain = []
    for c_line, p_line in zip(cipher_lines, plain_lines):
        for i in range(0, len(p_line), chunk_chars):
            p_chunk = p_line[i:i + chunk_chars]
            c_chunk = c_line[i * 8:(i + chunk_chars) * 8]
            if len(p_chunk) > 0:
                chunked_cipher.append(c_chunk)
                chunked_plain.append(p_chunk)
    return chunked_cipher, chunked_plain


# ─────────────────────────────────────────────────────────────────────
# DataLoader factory
# ─────────────────────────────────────────────────────────────────────

def get_dataloader(split: str, hp: dict, tokenizers: tuple = None) -> DataLoader:
    """Returns a DataLoader for the given split ("train" | "val" | "test")."""
    with open(CIPHER_FILE) as f:
        cipher_lines = [line.strip() for line in f if line.strip()]
    with open(PLAIN_FILE) as f:
        plain_lines = [line.strip() for line in f if line.strip()]

    n = len(cipher_lines)
    n_train = int(n * TRAIN_SPLIT)
    n_val = int(n * VAL_SPLIT)

    splits = {
        "train": (0, n_train),
        "val": (n_train, n_train + n_val),
        "test": (n_train + n_val, n),
    }
    if split not in splits:
        raise ValueError(f"Unknown split '{split}'. Choose from: train, val, test")

    lo, hi = splits[split]
    cipher_lines = cipher_lines[lo:hi]
    plain_lines = plain_lines[lo:hi]

    # Segment into fixed-length chunks for consistent training/evaluation
    chunk_chars = hp.get("chunk_chars", 64)
    cipher_lines, plain_lines = segment_dataset(cipher_lines, plain_lines, chunk_chars=chunk_chars)

    use_blt = (hp.get("config", "C1") == "C5")


    if use_blt:
        dataset = ByteDataset(
            cipher_lines,
            plain_lines,
            max_src_bytes=hp.get("max_src_bytes", 2672),
            max_tgt_bytes=hp.get("max_tgt_bytes", 2672),
        )
        collate = collate_bytes
    else:
        if tokenizers is None:
            cipher_tok, plain_tok = get_or_train_tokenizers(
                cipher_vocab_size=hp.get("src_vocab_size", 1000),
                plain_vocab_size=hp.get("tgt_vocab_size", 4000),
            )
        else:
            cipher_tok, plain_tok = tokenizers

        dataset = TokenizedDataset(
            cipher_lines,
            plain_lines,
            cipher_tok,
            plain_tok,
            max_src_len=hp.get("max_src_len", 2700),
            max_tgt_len=hp.get("max_tgt_len", 700),
        )
        collate = collate_tokenized

    _PIN_MEMORY = torch.cuda.is_available()

    return DataLoader(
        dataset,
        batch_size=hp.get("batch_size", 32),
        shuffle=(split == "train"),
        collate_fn=collate,
        num_workers=2,
        pin_memory=_PIN_MEMORY,
    )
