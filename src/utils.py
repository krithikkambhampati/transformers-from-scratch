import torch
from collections import Counter
import nltk
from nltk.translate.bleu_score import corpus_bleu as nltk_corpus_bleu, SmoothingFunction
import Levenshtein
from rouge_score import rouge_scorer


def bit_accuracy(preds: list[str], targets: list[str]) -> float:
    """Exact bit match between utf-8 encoded strings."""
    def to_bits(text: str) -> str:
        return "".join(f"{b:08b}" for b in text.encode("utf-8", errors="replace"))

    correct = total = 0
    for pred_seq, tgt_seq in zip(preds, targets):
        p_bits = to_bits(pred_seq)
        t_bits = to_bits(tgt_seq)
        max_len = max(len(p_bits), len(t_bits))
        if max_len == 0:
            continue
        correct += sum(1 for p, t in zip(p_bits, t_bits) if p == t)
        total += max_len
    return correct / total if total > 0 else 0.0


def sequence_accuracy(preds: list[str], targets: list[str]) -> float:
    """Fraction of sequences where the decoded string exactly matches the target string."""
    correct = sum(int(p == t) for p, t in zip(preds, targets))
    return correct / len(preds) if preds else 0.0


def bleu_score(preds: list[str], targets: list[str]) -> float:
    """Corpus-level BLEU using NLTK."""
    if not targets:
        return 0.0
    list_of_references = [[ref.split()] for ref in targets]
    list_of_hypotheses = [hyp.split() for hyp in preds]
    smoothing = SmoothingFunction().method1
    return float(nltk_corpus_bleu(list_of_references, list_of_hypotheses, smoothing_function=smoothing))

def rouge1_f1(preds: list[str], targets: list[str]) -> float:
    """Average ROUGE-1 F1 score using rouge-score library."""
    if not targets:
        return 0.0
    scorer = rouge_scorer.RougeScorer(["rouge1"], use_stemmer=False)
    total_f1 = 0.0
    for hyp, ref in zip(preds, targets):
        scores = scorer.score(ref, hyp)
        total_f1 += scores["rouge1"].fmeasure
    return total_f1 / len(targets)

def avg_edit_distance(preds: list[str], targets: list[str]) -> float:
    """Average Levenshtein distance over the batch using Levenshtein library."""
    if not preds:
        return 0.0
    total = sum(Levenshtein.distance(r, p) for p, r in zip(preds, targets))
    return total / len(preds)


def bit_accuracy_blt(preds: list[list[int]], targets: list[list[int]]) -> float:
    """Exact bit match between raw byte sequences."""
    correct_bits = total_bits = 0
    for p_seq, t_seq in zip(preds, targets):
        max_len = max(len(p_seq), len(t_seq))
        if max_len == 0:
            continue
        for p, t in zip(p_seq, t_seq):
            # Mask to 8 bits in case of special tokens (e.g. 256, 257, 258)
            p_byte = p & 255
            t_byte = t & 255
            correct_bits += 8 - (p_byte ^ t_byte).bit_count()
        total_bits += max_len * 8
    return correct_bits / total_bits if total_bits > 0 else 0.0


def sequence_accuracy_blt(preds: list[list[int]], targets: list[list[int]]) -> float:
    correct = sum(int(p == t) for p, t in zip(preds, targets))
    return correct / len(preds) if preds else 0.0


def avg_edit_distance_blt(preds: list[list[int]], targets: list[list[int]]) -> float:
    if not preds:
        return 0.0
    total = sum(Levenshtein.distance(r, p) for p, r in zip(preds, targets))
    return total / len(preds)


def compute_metrics_blt(preds: list[list[int]], targets: list[list[int]]) -> dict:
    """Computes evaluation metrics directly on raw byte ID sequences."""
    return {
        "bit_acc":   bit_accuracy_blt(preds, targets),
        "seq_acc":    sequence_accuracy_blt(preds, targets),
        "edit_dist":  avg_edit_distance_blt(preds, targets),
    }


def compute_metrics(preds: list[str], targets: list[str], use_blt: bool = False) -> dict:
    """Computes all evaluation metrics for a batch of string predictions."""
    metrics = {
        "bit_acc":          bit_accuracy(preds, targets),
        "seq_acc":          sequence_accuracy(preds, targets),
        "edit_dist":        avg_edit_distance(preds, targets),
    }
    if not use_blt:
        metrics["bleu"] = bleu_score(preds, targets)
        metrics["rouge1"] = rouge1_f1(preds, targets)
    return metrics


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend (safe for servers)
import matplotlib.pyplot as plt


def plot_loss_curves(history: dict, config_name: str, save_dir: str = "outputs"):
    """Plots train and val loss curves for a single config."""
    os.makedirs(save_dir, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(7, 4))
    plt.plot(epochs, history["train_loss"], label="Train", marker="o", markersize=3)
    plt.plot(epochs, history["val_loss"],   label="Val",   marker="s", markersize=3)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"{config_name} — Loss Curves")
    plt.legend()
    plt.tight_layout()

    path = os.path.join(save_dir, f"{config_name}_loss.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


def plot_metric_comparison(results: dict, metric: str = "bleu", save_dir: str = "outputs"):
    """Bar chart comparing a single metric across all configs."""
    os.makedirs(save_dir, exist_ok=True)
    
    if metric in ["bleu", "rouge1"]:
        configs = [c for c in results.keys() if c != "C5"]
    else:
        configs = list(results.keys())
        
    values  = [results[c].get(metric, 0.0) for c in configs]

    plt.figure(figsize=(7, 4))
    all_colors = {"C1": "#4C72B0", "C2": "#DD8452", "C3": "#55A868", "C4": "#C44E52", "C5": "#8172B2"}
    colors = [all_colors.get(c, "#000000") for c in configs]
    
    bars = plt.bar(configs, values, color=colors)
    plt.ylabel(metric.upper())
    plt.title(f"Config Comparison — {metric.upper()}")
    for bar, val in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                 f"{val:.3f}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()

    path = os.path.join(save_dir, f"compare_{metric}.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


def plot_all_comparisons(results: dict, save_dir: str = "outputs"):
    """Saves bar charts for all main metrics across configs."""
    for metric in ["bleu", "rouge1", "seq_acc", "edit_dist"]:
        plot_metric_comparison(results, metric, save_dir)


# ──────────────────────────────────────────────────────────────────────
# Multi-Config Ablation Comparison Plots
# ──────────────────────────────────────────────────────────────────────

def load_ablation_results(output_dir: str = "outputs") -> dict:
    """Loads all C1..C5 results.json files from the output directory."""
    configs = ["C1", "C2", "C3", "C4", "C5"]
    data = {}
    for c in configs:
        json_path = os.path.join(output_dir, f"{c}_results.json")
        if os.path.exists(json_path):
            with open(json_path, "r", encoding="utf-8") as f:
                data[c] = json.load(f)
    return data


def plot_ablation_accuracy(data: dict, save_path: str = "outputs/ablation_accuracy.png"):
    """Bar chart comparing sequence accuracy and bit accuracy across C1..C5."""
    configs = [c for c in ["C1", "C2", "C3", "C4", "C5"] if c in data]
    labels = [
        f"{c}\n({'Base' if c=='C1' else 'RoPE' if c=='C2' else 'GQA' if c=='C3' else 'RMSNorm' if c=='C4' else 'BLT'})"
        for c in configs
    ]

    seq_acc = [data[c]["test_metrics"]["seq_acc"] * 100 for c in configs]
    bit_acc = [data[c]["test_metrics"]["bit_acc"] * 100 for c in configs]

    x = np.arange(len(configs))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    rects1 = ax.bar(x - width/2, seq_acc, width, label="Sequence Accuracy (%)", color="#2b5c8f")
    rects2 = ax.bar(x + width/2, bit_acc, width, label="Bit Accuracy (%)", color="#4ba3e3")

    ax.set_ylabel("Accuracy (%)", fontsize=11, fontweight="bold")
    ax.set_title("Test Set Accuracy Across Architectural Configurations (Greedy Decoding)", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.legend(fontsize=10, loc="lower right")
    ax.set_ylim(0, 110)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    for rect in list(rects1) + list(rects2):
        h = rect.get_height()
        ax.annotate(f"{h:.1f}%",
                    xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8, fontweight="bold")

    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Saved: {save_path}")


def plot_ablation_efficiency(data: dict, save_path: str = "outputs/ablation_efficiency.png"):
    """Dual bar chart of peak GPU VRAM and total training time across C1..C5."""
    configs = [c for c in ["C1", "C2", "C3", "C4", "C5"] if c in data]
    labels = [
        f"{c}\n({'Base' if c=='C1' else 'RoPE' if c=='C2' else 'GQA' if c=='C3' else 'RMSNorm' if c=='C4' else 'BLT'})"
        for c in configs
    ]

    vram = [data[c]["peak_gpu_memory_mb"] for c in configs]
    train_time = [data[c]["total_training_time_sec"] for c in configs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    bars1 = ax1.bar(labels, vram, color=["#4a5568", "#4a5568", "#4a5568", "#3182ce", "#38a169"], width=0.55)
    ax1.set_ylabel("Peak VRAM (MB)", fontsize=11, fontweight="bold")
    ax1.set_title("Peak GPU Memory Usage (VRAM)", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.5)
    ax1.set_ylim(0, max(vram) * 1.15)
    for bar in bars1:
        h = bar.get_height()
        ax1.annotate(f"{h:.0f} MB", xy=(bar.get_x() + bar.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points",
                     ha="center", va="bottom", fontsize=9, fontweight="bold")

    bars2 = ax2.bar(labels, train_time, color=["#4a5568", "#4a5568", "#4a5568", "#3182ce", "#e53e3e"], width=0.55)
    ax2.set_ylabel("Training Time (Seconds)", fontsize=11, fontweight="bold")
    ax2.set_title("Total Training Time (50 Epochs)", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.5)
    ax2.set_ylim(0, max(train_time) * 1.15)
    for bar in bars2:
        h = bar.get_height()
        ax2.annotate(f"{h:.0f}s", xy=(bar.get_x() + bar.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points",
                     ha="center", va="bottom", fontsize=9, fontweight="bold")

    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Saved: {save_path}")


def plot_ablation_edit_distance(data: dict, save_path: str = "outputs/ablation_edit_distance.png"):
    """Bar chart of average Levenshtein edit distance across C1..C5."""
    configs = [c for c in ["C1", "C2", "C3", "C4", "C5"] if c in data]
    labels = [
        f"{c}\n({'Base' if c=='C1' else 'RoPE' if c=='C2' else 'GQA' if c=='C3' else 'RMSNorm' if c=='C4' else 'BLT'})"
        for c in configs
    ]

    edit_dist = [data[c]["test_metrics"]["edit_dist"] for c in configs]

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    bars = ax.bar(labels, edit_dist, color=["#e53e3e", "#3182ce", "#e53e3e", "#e53e3e", "#38a169"], width=0.5)
    ax.set_ylabel("Average Levenshtein Distance (Characters)", fontsize=11, fontweight="bold")
    ax.set_title("Test Levenshtein Edit Distance (Lower is Better)", fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.set_ylim(0, max(edit_dist) * 1.2)

    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{h:.4f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points",
                     ha="center", va="bottom", fontsize=9, fontweight="bold")

    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Saved: {save_path}")


def generate_all_ablation_plots(output_dir: str = "outputs"):
    """Loads results and saves all 3 ablation plots to output_dir."""
    data = load_ablation_results(output_dir)
    if not data:
        print(f"No result JSON files found in {output_dir}/.")
        return
    plot_ablation_accuracy(data, os.path.join(output_dir, "ablation_accuracy.png"))
    plot_ablation_efficiency(data, os.path.join(output_dir, "ablation_efficiency.png"))
    plot_ablation_edit_distance(data, os.path.join(output_dir, "ablation_edit_distance.png"))
    print("All comparative ablation plots successfully generated!")


if __name__ == "__main__":
    generate_all_ablation_plots("outputs")

