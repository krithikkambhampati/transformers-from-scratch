"""
Mains training script for sequence-to-sequence transformer ablation study.
"""

import argparse
import math
import os
import time
import torch
import torch.nn as nn
import wandb

from src.models.transformer import (
    build_model,
    Seq2SeqTransformer,
    make_causal_mask,
    make_pad_mask,
    PATCH_SIZE,
)
from src.dataset import (
    get_dataloader, get_or_train_tokenizers,
    segment_dataset,
    CIPHER_FILE, PLAIN_FILE, TRAIN_SPLIT,
)
from src.tokenizer import BOS_ID, EOS_ID, PAD_ID
from src.utils import compute_metrics, compute_metrics_blt


# ---------------------------------------------------------------------------
# Default Hyperparameters
# ---------------------------------------------------------------------------

HPARAMS = {
    "config":          "C1",    # C1 | C2 | C3 | C4 | C5
    "src_vocab_size":  1000,    # Learned Cipher BPE vocab size
    "tgt_vocab_size":  4000,    # Learned Plaintext BPE vocab size
    "d_model":         256,
    "n_heads":         8,
    "n_kv_heads":      4,       # for C3 (GQA)
    "n_enc_layers":    4,
    "n_dec_layers":    4,
    "d_ff":            1024,
    "dropout":         0.2,
    "max_seq_len":     2700,    # max sequence length for PE table
    "blt_n_layers":    1,
    "blt_patch_size":  4,       # Fixed patch size P=4 for BLT
    "src_pad_idx":     0,
    "tgt_pad_idx":     0,
    "batch_size":      128,
    "accum_steps":     1,       # No gradient accumulation
    "lr":              5e-4,
    "n_epochs":        50,
    "clip_grad":       1.0,
    "label_smoothing": 0.05,
    "max_src_len":     2700,    # max source token length (after BPE + BOS/EOS)
    "max_tgt_len":     700,     # max target token length (after BPE + BOS/EOS)
    "max_src_bytes":   2672,    # max source byte length for BLT (C5)
    "max_tgt_bytes":   2672,    # max target byte length for BLT (C5)
    "max_decode_len":  2672,    # max decoding length for greedy decode
}


# ---------------------------------------------------------------------------
# Training & Validation Step
# ---------------------------------------------------------------------------

def train_epoch(model: nn.Module, loader, optimizer, criterion, device: torch.device, clip_grad: float, accum_steps: int = 8, scheduler=None) -> float:
    """Runs a single training epoch across the dataset."""
    model.train()
    total_loss = 0.0
    optimizer.zero_grad()
    for i, batch in enumerate(loader):
        src = batch["src"].to(device)

        if model.use_blt:
            tgt = batch["tgt"].to(device)
            B = tgt.size(0)
            from src.models.blt import PAD_BYTE_ID, BOS_BYTE_ID
            bos = torch.full((B, 1), BOS_BYTE_ID, dtype=tgt.dtype, device=tgt.device)
            tgt_with_bos = torch.cat([bos, tgt], dim=1)

            remainder = tgt_with_bos.size(1) % PATCH_SIZE
            if remainder != 0:
                pad = torch.full((B, PATCH_SIZE - remainder), PAD_BYTE_ID, dtype=tgt.dtype, device=tgt.device)
                tgt_with_bos = torch.cat([tgt_with_bos, pad], dim=1)

            logits = model(src, tgt_with_bos)
            logits = logits[:, :tgt.size(1), :].contiguous()
            tgt_out = tgt.contiguous()
        else:
            tgt = batch["tgt"].to(device)
            tgt_in, tgt_out = tgt[:, :-1], tgt[:, 1:]
            logits = model(src, tgt_in)

        B, T, V = logits.shape
        loss = criterion(logits.reshape(B * T, V), tgt_out.reshape(B * T)) / accum_steps

        loss.backward()
        
        if (i + 1) % accum_steps == 0 or (i + 1) == len(loader):
            nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            optimizer.zero_grad()
            
        total_loss += loss.item() * accum_steps

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return total_loss / len(loader)


def decode_to_string(ids: list, use_blt: bool, tokenizer=None) -> str:
    if use_blt:
        return bytes(b for b in ids if 0 <= b <= 255).decode("utf-8", errors="replace")
    return tokenizer.decode(ids)


@torch.no_grad()
def evaluate(model: nn.Module, loader, criterion, device: torch.device, tokenizers: dict = None):
    """Teacher-forced evaluation for loss tracking during training."""
    model.eval()
    total_loss = 0.0
    all_preds, all_targets = [], []
    all_preds_str, all_targets_str = [], []

    for batch in loader:
        src = batch["src"].to(device)

        if model.use_blt:
            tgt = batch["tgt"].to(device)
            B = tgt.size(0)
            from src.models.blt import PAD_BYTE_ID, BOS_BYTE_ID
            bos = torch.full((B, 1), BOS_BYTE_ID, dtype=tgt.dtype, device=tgt.device)
            tgt_with_bos = torch.cat([bos, tgt], dim=1)

            remainder = tgt_with_bos.size(1) % PATCH_SIZE
            if remainder != 0:
                pad = torch.full((B, PATCH_SIZE - remainder), PAD_BYTE_ID, dtype=tgt.dtype, device=tgt.device)
                tgt_with_bos = torch.cat([tgt_with_bos, pad], dim=1)

            logits = model(src, tgt_with_bos)
            logits = logits[:, :tgt.size(1), :].contiguous()
            tgt_out = tgt.contiguous()
        else:
            tgt = batch["tgt"].to(device)
            tgt_in, tgt_out = tgt[:, :-1], tgt[:, 1:]
            logits = model(src, tgt_in)

        B, T, V = logits.shape
        loss = criterion(logits.reshape(B * T, V), tgt_out.reshape(B * T))
        total_loss += loss.item()

        all_preds.extend(logits.argmax(dim=-1).tolist())
        all_targets.extend(tgt_out.tolist())

    if model.use_blt:
        from src.models.blt import PAD_BYTE_ID
        cleaned_preds, cleaned_targets = [], []
        for p_seq, t_seq in zip(all_preds, all_targets):
            t_clean = []
            p_clean = []
            for p_tok, t_tok in zip(p_seq, t_seq):
                if t_tok == PAD_BYTE_ID:
                    continue
                t_clean.append(t_tok)
                p_clean.append(p_tok)
            cleaned_targets.append(t_clean)
            cleaned_preds.append(p_clean)
        metrics = compute_metrics_blt(cleaned_preds, cleaned_targets)
    else:
        tgt_tok = tokenizers[1] if tokenizers else None
        for p, t in zip(all_preds, all_targets):
            p_clean, t_clean = [], []
            for tok in p:
                if tok in (EOS_ID, PAD_ID):
                    break
                p_clean.append(tok)
            for tok in t:
                if tok in (EOS_ID, PAD_ID):
                    break
                t_clean.append(tok)
            all_preds_str.append(decode_to_string(p_clean, False, tgt_tok))
            all_targets_str.append(decode_to_string(t_clean, False, tgt_tok))
        metrics = compute_metrics(all_preds_str, all_targets_str, use_blt=False)

    return total_loss / len(loader), metrics


# ---------------------------------------------------------------------------
# Autoregressive Greedy Decoding
# ---------------------------------------------------------------------------

@torch.no_grad()
def greedy_decode(model: Seq2SeqTransformer, src: torch.Tensor, max_len: int, bos_id: int = BOS_ID, eos_id: int = EOS_ID, pad_idx: int = 0) -> list:
    """Autoregressive greedy decoding for tokenized models."""
    device = src.device
    batch_size = src.size(0)

    src_mask = make_pad_mask(src, pad_idx)
    enc_output = model.encode(src, src_mask)

    ys = torch.full((batch_size, 1), bos_id, dtype=torch.long, device=device)
    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

    for _ in range(max_len):
        tgt_mask = make_causal_mask(ys.size(1), device) & make_pad_mask(ys, pad_idx)
        dec_output = model.decode(ys, enc_output, tgt_mask, src_mask)
        logits = model.output_proj(dec_output)
        next_token = logits[:, -1, :].argmax(dim=-1)

        next_token = next_token.masked_fill(finished, pad_idx)
        ys = torch.cat([ys, next_token.unsqueeze(1)], dim=1)

        finished = finished | (next_token == eos_id)
        if finished.all():
            break

    preds = []
    for seq in ys.tolist():
        tokens = []
        for t in seq[1:]:  # skip BOS
            if t == eos_id or t == pad_idx:
                break
            tokens.append(t)
        preds.append(tokens)
    return preds


@torch.no_grad()
def greedy_decode_blt(model: Seq2SeqTransformer, src: torch.Tensor, max_bytes: int, patch_size: int = PATCH_SIZE) -> list:
    """Autoregressive byte-by-byte greedy decoding for BLT."""
    device = src.device
    batch_size = src.size(0)

    # Encode src
    from src.models.blt import PAD_BYTE_ID, BOS_BYTE_ID, EOS_BYTE_ID
    byte_mask = (src != PAD_BYTE_ID)
    n_src_patches = src.size(1) // patch_size
    patch_mask = byte_mask.view(batch_size, n_src_patches, patch_size).any(dim=2)
    src_mask = patch_mask.unsqueeze(1).unsqueeze(2)
    enc_output = model.encode(src, src_mask)

    # Start with BOS_BYTE_ID
    ys = torch.full((batch_size, 1), BOS_BYTE_ID, dtype=torch.long, device=device)
    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

    for _ in range(max_bytes):
        # Pad ys to multiple of patch_size to feed to tgt_local_enc
        remainder = ys.size(1) % patch_size
        if remainder == 0:
            ys_padded = ys
        else:
            pad = torch.full((batch_size, patch_size - remainder), PAD_BYTE_ID, dtype=torch.long, device=device)
            ys_padded = torch.cat([ys, pad], dim=1)
        
        n_patches = ys_padded.size(1) // patch_size
        tgt_mask = make_causal_mask(n_patches, device)
        dec_output = model.decode(ys_padded, enc_output, tgt_mask, src_mask)
        
        # Local decode
        logits = model.local_dec(dec_output, ys)
        next_bytes = logits[:, -1, :].argmax(dim=-1)
        next_bytes = next_bytes.masked_fill(finished, PAD_BYTE_ID)
        ys = torch.cat([ys, next_bytes.unsqueeze(1)], dim=1)
        
        finished = finished | (next_bytes == EOS_BYTE_ID)
        if finished.all():
            break

    preds = []
    for seq in ys.tolist():
        trimmed = []
        for t in seq[1:]: # skip BOS
            if t == EOS_BYTE_ID or t == PAD_BYTE_ID:
                break
            trimmed.append(t)
        preds.append(trimmed)
    return preds


@torch.no_grad()
def evaluate_greedy(model: Seq2SeqTransformer, loader, device: torch.device, max_decode_len: int = 700, print_samples: int = 0, tokenizers=None) -> dict:
    """Generates autoregressive greedy predictions and computes metrics."""
    model.eval()
    all_preds, all_targets = [], []
    
    total_batches = len(loader)
    print(f"Starting greedy decode for {total_batches} batches (max_len={max_decode_len})...")

    for i, batch in enumerate(loader):
        if (i + 1) % 10 == 0 or i == 0:
            print(f"  Decoding batch {i + 1}/{total_batches}...")
            
        src = batch["src"].to(device)
        tgt = batch["tgt"].to(device)

        if model.use_blt:
            preds = greedy_decode_blt(model, src, max_bytes=max_decode_len)
            targets = []
            from src.models.blt import PAD_BYTE_ID, EOS_BYTE_ID
            for seq in tgt.tolist():
                trimmed = []
                for t in seq:
                    if t == EOS_BYTE_ID:
                        break
                    if t == PAD_BYTE_ID:
                        continue
                    trimmed.append(t)
                targets.append(trimmed)
        else:
            preds = greedy_decode(model, src, max_len=max_decode_len)
            targets = []
            for seq in tgt.tolist():
                tokens = []
                for t in seq[1:]:  # skip BOS
                    if t == EOS_ID or t == PAD_ID:
                        break
                    tokens.append(t)
                targets.append(tokens)

        all_preds.extend(preds)
        all_targets.extend(targets)

    if model.use_blt:
        if print_samples > 0:
            print("\n--- Diagnostic Generation Samples ---")
            for p, t in zip(all_preds, all_targets):
                p_str = decode_to_string(p, True)
                t_str = decode_to_string(t, True)
                print(f"[Target]:    {t_str}")
                print(f"[Predicted]: {p_str}\n")
                print_samples -= 1
                if print_samples == 0:
                    break
        return compute_metrics_blt(all_preds, all_targets)

    tgt_tok = tokenizers[1] if tokenizers else None
    all_preds_str = [decode_to_string(p, False, tgt_tok) for p in all_preds]
    all_targets_str = [decode_to_string(t, False, tgt_tok) for t in all_targets]

    if print_samples > 0:
        print("\n--- Diagnostic Generation Samples ---")
        for p_str, t_str in zip(all_preds_str, all_targets_str):
            print(f"[Target]:    {t_str}")
            print(f"[Predicted]: {p_str}\n")
            print_samples -= 1
            if print_samples == 0:
                break

    return compute_metrics(all_preds_str, all_targets_str, use_blt=False)


# ---------------------------------------------------------------------------
# Training Orchestrator
# ---------------------------------------------------------------------------

def set_seed(seed: int = 42):
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def train(config_name: str = None, hparams: dict = None):
    set_seed(42)
    
    hp = {**HPARAMS, **(hparams or {})}
    if config_name:
        hp["config"] = config_name

    os.makedirs("outputs", exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Config: {hp['config']} | Device: {device}")

    wandb.init(project="anlp-a1", name=hp["config"], config=hp)

    tokenizers = None
    if hp["config"] != "C5":
        cipher_tok, plain_tok = get_or_train_tokenizers(
            cipher_vocab_size=hp["src_vocab_size"],
            plain_vocab_size=hp["tgt_vocab_size"],
        )
        hp["src_vocab_size"] = cipher_tok.vocab_size
        hp["tgt_vocab_size"] = plain_tok.vocab_size
        tokenizers = (cipher_tok, plain_tok)
    else:
        from src.models.blt import PAD_BYTE_ID
        hp["src_pad_idx"] = PAD_BYTE_ID
        hp["tgt_pad_idx"] = PAD_BYTE_ID

    train_loader = get_dataloader("train", hp, tokenizers=tokenizers)
    val_loader   = get_dataloader("val",   hp, tokenizers=tokenizers)

    model = build_model(
        config=hp["config"],
        src_vocab_size=hp["src_vocab_size"],
        tgt_vocab_size=hp["tgt_vocab_size"],
        d_model=hp["d_model"],
        n_heads=hp["n_heads"],
        n_kv_heads=hp["n_kv_heads"],
        n_enc_layers=hp["n_enc_layers"],
        n_dec_layers=hp["n_dec_layers"],
        d_ff=hp["d_ff"],
        dropout=hp["dropout"],
        max_seq_len=hp["max_seq_len"],
        src_pad_idx=hp["src_pad_idx"],
        tgt_pad_idx=hp["tgt_pad_idx"],
        blt_n_layers=hp["blt_n_layers"],
        blt_patch_size=hp["blt_patch_size"],
    ).to(device)

    print(f"Parameters: {model.count_parameters():,}")
    wandb.log({"total_params": model.count_parameters()})

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    import math
    optimizer = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=0.01)
    
    total_steps = len(train_loader) * hp["n_epochs"] // hp["accum_steps"]
    def lr_lambda(current_step: int):
        warmup_steps = max(1, int(total_steps * 0.1))
        if current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    criterion = nn.CrossEntropyLoss(ignore_index=hp["tgt_pad_idx"], label_smoothing=hp["label_smoothing"])

    from src.utils import plot_loss_curves
    import json

    best_val_loss = float("inf")
    patience = 10
    epochs_without_improvement = 0
    history = {"train_loss": [], "val_loss": []}
    training_start_time = time.time()

    for epoch in range(1, hp["n_epochs"] + 1):
        t0 = time.time()
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device, hp["clip_grad"], hp["accum_steps"], scheduler)
        val_loss, val_metrics = evaluate(model, val_loader, criterion, device, tokenizers=tokenizers)
        epoch_time = time.time() - t0

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        is_best = False
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            is_best = True
        else:
            epochs_without_improvement += 1

        log_dict = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "epoch_time_sec": epoch_time,
            "lr": optimizer.param_groups[0]["lr"],
            **val_metrics,
        }
        if device.type == "cuda":
            peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            log_dict["peak_gpu_memory_mb"] = peak_mem_mb

        wandb.log(log_dict)
        print(f"Epoch {epoch:03d} | train={train_loss:.4f} val={val_loss:.4f} | {epoch_time:.1f}s | {val_metrics}")

        if is_best:
            torch.save(model.state_dict(), f"outputs/{hp['config']}_best.pt")
            print(f"  -> Saved best checkpoint")

        if epochs_without_improvement >= patience:
            print(f"\nEarly stopping triggered at epoch {epoch}!")
            break

    total_train_time = time.time() - training_start_time

    # Save loss curve plot to outputs/
    plot_loss_curves(history, hp["config"], save_dir="outputs")

    # Validation evaluation via greedy decoding
    print("\n--- Validation-Set Evaluation (Greedy Decoding) ---")
    if best_val_loss < float("inf"):
        model.load_state_dict(torch.load(f"outputs/{hp['config']}_best.pt", map_location=device))
        print(f"Loaded best checkpoint from epoch with val_loss={best_val_loss:.4f}")
    
    decode_len = hp.get("max_tgt_bytes", 2672) if hp["config"] == "C5" else hp.get("max_tgt_len", 700)
    
    val_greedy_metrics = evaluate_greedy(model, val_loader, device, max_decode_len=decode_len, tokenizers=tokenizers)
    wandb.log({f"val_greedy/{k}": v for k, v in val_greedy_metrics.items()})
    print(f"Val Greedy metrics: {val_greedy_metrics}")

    # Final test evaluation via greedy decoding
    print("\n--- Test-Set Evaluation (Greedy Decoding) ---")
    test_loader = get_dataloader("test", hp, tokenizers=tokenizers)
    test_metrics = evaluate_greedy(model, test_loader, device, max_decode_len=decode_len, print_samples=5, tokenizers=tokenizers)
    wandb.log({f"test/{k}": v for k, v in test_metrics.items()})
    print(f"Test metrics: {test_metrics}")

    peak_mem_mb = 0.0
    if device.type == "cuda":
        peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        wandb.log({"peak_gpu_memory_mb_final": peak_mem_mb})
        print(f"Peak GPU memory: {peak_mem_mb:.1f} MB")

    wandb.log({"total_training_time_sec": total_train_time})
    print(f"Total training time: {total_train_time:.1f}s")

    # Save final results summary JSON
    results_summary = {
        "config": hp["config"],
        "total_params": model.count_parameters(),
        "total_training_time_sec": total_train_time,
        "peak_gpu_memory_mb": peak_mem_mb,
        "best_val_loss": best_val_loss,
        "val_greedy_metrics": val_greedy_metrics,
        "test_metrics": test_metrics,
    }
    with open(f"outputs/{hp['config']}_results.json", "w") as f:
        json.dump(results_summary, f, indent=2)
    print(f"Saved: outputs/{hp['config']}_results.json")

    wandb.finish()
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Sequence-to-Sequence Transformer Configurations (C1-C5)")
    parser.add_argument("--config", type=str, default="C1", choices=["C1", "C2", "C3", "C4", "C5"], help="Configuration name")
    parser.add_argument("--epochs", type=int, default=None, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=None, help="Batch size")
    parser.add_argument("--eval_batch_size", type=int, default=None, help="Evaluation batch size")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate")
    args = parser.parse_args()

    overrides = {}
    if args.epochs is not None:
        overrides["n_epochs"] = args.epochs
    if args.batch_size is not None:
        overrides["batch_size"] = args.batch_size
    if args.eval_batch_size is not None:
        overrides["eval_batch_size"] = args.eval_batch_size
    if args.lr is not None:
        overrides["lr"] = args.lr

    train(config_name=args.config, hparams=overrides)
