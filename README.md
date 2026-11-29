# Transformers from Scratch: Cipher Decryption with Architectural Variants and Byte Latent Transformers

**ANLP Assignment 1 (Monsoon 2026), IIIT Hyderabad**
Krithik Kambhampati (2024101086)

An encoder–decoder Transformer built from scratch in PyTorch (no `nn.Transformer` or `nn.MultiheadAttention`) that learns to decrypt XOR-encrypted binary bitstreams back into English sentences from the Brown corpus. Starting from a baseline (C1), each variant changes exactly one component, so every gain can be traced to one architectural choice. The last variant (C5) is a token-free **Byte Latent Transformer** that works on raw bytes with no tokenizer.

The full write-up is in [`Report.pdf`](Report.pdf).

## Links

- **Checkpoints and tokenizers (Hugging Face):** https://huggingface.co/krithik3001/ANLP_A1
- **Training logs (Weights & Biases):** https://wandb.ai/krithik3001/ANLP_A1

## Configurations

| Config | Change from the previous config |
| :--- | :--- |
| **C1** | Baseline: sinusoidal positions, multi-head attention, Pre-LN LayerNorm, BPE tokens |
| **C2** | Rotary position embeddings (RoPE) |
| **C3** | Grouped-query attention (4 KV heads) |
| **C4** | RMSNorm |
| **C5** | Byte Latent Transformer: local byte encoder/decoder over patches, no tokenizer |

## Results (held-out test set)

| Config | Params | Peak VRAM | Train time | Best val loss | Bit acc. | Seq. acc. | Edit dist. | BLEU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| C1 Baseline | 8.64M | 2,912 MB | 1,536 s | 0.884 | 95.78% | 60.40% | 0.950 | 88.68 |
| C2 + RoPE | 8.64M | 2,912 MB | 1,685 s | 0.783 | 98.21% | 81.32% | 0.354 | **95.21** |
| C3 + GQA | **7.86M** | 2,899 MB | 1,508 s | 0.889 | 95.47% | 58.76% | 1.053 | 88.02 |
| C4 + RMSNorm | 8.64M | 2,578 MB | **1,451 s** | 0.880 | 95.76% | 60.65% | 0.943 | 88.74 |
| C5 BLT (bytes) | 10.26M | **1,732 MB** | 1,787 s | **0.530** | **99.90%** | **87.55%** | **0.189** | n/a* |

\*C5 predicts raw UTF-8 bytes, so it is scored on bit match and character-level Levenshtein distance instead of BLEU.

**Takeaways:** RoPE is the largest single gain among the token-based variants. GQA cuts parameters by about 9% at a small accuracy cost. RMSNorm gives the same accuracy as LayerNorm with less memory and time. The token-free BLT is the most accurate overall and uses the least memory.

<p align="center">
  <img src="outputs/ablation_accuracy.png" width="48%" alt="Accuracy across configurations">
  <img src="outputs/ablation_efficiency.png" width="48%" alt="Efficiency across configurations">
</p>

## Repository structure

```text
.
|-- src/
|   |-- models/
|   |   |-- attention.py      # Multi-head attention and grouped-query attention
|   |   |-- positional.py     # Sinusoidal absolute PE and rotary embeddings (RoPE)
|   |   |-- norm.py           # LayerNorm and RMSNorm
|   |   |-- blt.py            # Local byte encoder and decoder for the BLT (C5)
|   |   `-- transformer.py    # Encoder-decoder Transformer and config factory
|   |-- dataset.py            # Chunked datasets (BPE tokens vs. raw bytes)
|   |-- tokenizer.py          # Byte-level and char-level BPE, written from scratch
|   |-- train.py              # Training loop, greedy decoding, W&B logging
|   |-- utils.py              # Metrics (bit acc., seq. acc., edit distance, BLEU) and plots
|   `-- upload_to_hf.py       # Uploads checkpoints and tokenizers to Hugging Face
|-- outputs/                  # Loss curves, ablation plots, per-config results (JSON), tokenizers
|-- requirements.txt
|-- Report.pdf
`-- README.md
```

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
wandb login
```

The dataset is not included in this repository. Place the two line-aligned files from the course in `dataset/`:

```text
dataset/
|-- brown_cipher.txt   # 5,000 lines of 0/1 bitstrings
`-- brown_plain.txt    # the matching 5,000 English sentences
```

## Running

Run every command from the repository root:

```bash
python3 -m src.train --config C1   # baseline
python3 -m src.train --config C2   # + RoPE
python3 -m src.train --config C3   # + GQA
python3 -m src.train --config C4   # + RMSNorm
python3 -m src.train --config C5   # Byte Latent Transformer
```

Optional overrides: `--epochs`, `--batch_size`, `--eval_batch_size`, `--lr`.

Each run writes `outputs/<config>_best.pt`, `outputs/<config>_loss.png` and `outputs/<config>_results.json`.

## Uploading checkpoints to Hugging Face

```bash
pip install huggingface_hub
huggingface-cli login
python3 -m src.upload_to_hf --repo_id krithik3001/ANLP_A1
```
