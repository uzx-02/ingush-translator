"""Upload a trained LoRA adapter directory and Model Card to the Hugging Face Hub.

Usage:
    python scripts/upload_to_hf.py \
        --adapter_dir path/to/nllb_inh_ru_lora_v2 \
        --repo_id UzeyirX/nllb-inh-ru-lora \
        --model_card docs/HF_MODEL_CARD.md \
        --tag v2 \
        --message "Release v2 Ingush <-> Russian LoRA adapter"
"""

import argparse
from pathlib import Path

from huggingface_hub import HfApi


REQUIRED_CONFIG = "adapter_config.json"
WEIGHT_CANDIDATES = ("adapter_model.safetensors", "adapter_model.bin")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Upload a PEFT LoRA adapter and Model Card to the Hugging Face Hub."
    )
    parser.add_argument(
        "--adapter_dir",
        required=True,
        help="Local folder containing adapter_config.json and adapter_model.safetensors.",
    )
    parser.add_argument(
        "--repo_id",
        required=True,
        help="Target Hugging Face model repo ID (e.g., uzx-02/nllb-inh-ru-lora).",
    )
    parser.add_argument(
        "--model_card",
        default="docs/HF_MODEL_CARD.md",
        help="Path to the Model Card Markdown file to upload as README.md (default: docs/HF_MODEL_CARD.md).",
    )
    parser.add_argument(
        "--tag",
        default=None,
        help="Optional Git version tag to attach after upload (e.g., v2).",
    )
    parser.add_argument(
        "--message",
        default="Upload LoRA adapter weights",
        help="Commit message for the Hugging Face Hub upload.",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create the repository as private (default: public).",
    )
    return parser.parse_args()


def validate_adapter_dir(adapter_dir: Path) -> None:
    if not adapter_dir.is_dir():
        raise FileNotFoundError(f"Adapter directory not found: {adapter_dir}")

    if not (adapter_dir / REQUIRED_CONFIG).is_file():
        raise FileNotFoundError(
            f"Missing '{REQUIRED_CONFIG}' in {adapter_dir}. "
            "Make sure you pointed --adapter_dir to the saved PEFT adapter folder."
        )

    if not any((adapter_dir / fname).is_file() for fname in WEIGHT_CANDIDATES):
        raise FileNotFoundError(
            f"No adapter weights found in {adapter_dir}. "
            f"Expected one of: {', '.join(WEIGHT_CANDIDATES)}"
        )


def main() -> None:
    args = parse_args()
    adapter_dir = Path(args.adapter_dir)
    model_card_path = Path(args.model_card) if args.model_card else None

    validate_adapter_dir(adapter_dir)
    if model_card_path and not model_card_path.is_file():
        raise FileNotFoundError(f"Model card not found: {model_card_path}")

    api = HfApi()
    user = api.whoami()["name"]
    print(f"Authenticated on Hugging Face Hub as: {user}")

    repo_url = api.create_repo(
        repo_id=args.repo_id,
        repo_type="model",
        private=args.private,
        exist_ok=True,
    )
    print(f"Target repository ready: {repo_url}")

    api.upload_folder(
        folder_path=str(adapter_dir),
        repo_id=args.repo_id,
        repo_type="model",
        commit_message=args.message,
        ignore_patterns=["README.md", "*.pyc", "__pycache__/*", ".DS_Store", "*.pt"],
    )
    print(f"Uploaded adapter folder from {adapter_dir}")

    if model_card_path:
        api.upload_file(
            path_or_fileobj=str(model_card_path),
            path_in_repo="README.md",
            repo_id=args.repo_id,
            repo_type="model",
            commit_message=f"Update model card ({args.tag or 'main'})",
        )
        print(f"Uploaded Model Card from {model_card_path} -> README.md")

    if args.tag:
        api.create_tag(
            repo_id=args.repo_id,
            repo_type="model",
            tag=args.tag,
            tag_message=f"Release {args.tag}: {args.message}",
            exist_ok=True,
        )
        print(f"Tagged repository with: {args.tag}")

    print(f"\nDone! View your model at: https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()