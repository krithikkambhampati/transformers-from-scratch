"""
Script to upload trained model checkpoints and tokenizers to Hugging Face Hub.
Usage:
    pip install huggingface_hub
    huggingface-cli login
    python upload_to_hf.py --repo_id <your_username>/anlp-assignment1-transformers
"""

import argparse
import os
from huggingface_hub import HfApi, create_repo


def upload_artifacts(repo_id: str):
    api = HfApi()
    
    print(f"Creating / verifying Hugging Face repository: {repo_id}")
    create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)

    files_to_upload = [
        # Checkpoints
        ("outputs/C1_best.pt", "checkpoints/C1_best.pt"),
        ("outputs/C2_best.pt", "checkpoints/C2_best.pt"),
        ("outputs/C3_best.pt", "checkpoints/C3_best.pt"),
        ("outputs/C4_best.pt", "checkpoints/C4_best.pt"),
        ("outputs/C5_best.pt", "checkpoints/C5_best.pt"),
        # Tokenizers
        ("dataset/tokenizers/cipher_bpe.json", "tokenizers/cipher_bpe.json"),
        ("dataset/tokenizers/plain_bpe.json", "tokenizers/plain_bpe.json"),
    ]

    for local_path, repo_path in files_to_upload:
        if os.path.exists(local_path):
            print(f"Uploading {local_path} -> {repo_path}...")
            api.upload_file(
                path_or_fileobj=local_path,
                path_in_repo=repo_path,
                repo_id=repo_id,
                repo_type="model",
            )
        else:
            print(f"Warning: {local_path} does not exist locally. Skipping.")

    print(f"\nAll artifacts successfully uploaded to: https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_id", type=str, required=True, help="HF Repo ID e.g. username/anlp-a1-models")
    args = parser.parse_args()
    upload_artifacts(args.repo_id)
