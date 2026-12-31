"""Evaluate a Russian <-> Ingush checkpoint on a held-out parquet split.

Computes sacrebleu ChrF++ (word_order=2) and BLEU in both directions
(inh -> ru and ru -> inh) and saves results plus sample translations to JSON.

Usage:
    python scripts/evaluate.py --adapter path/to/nllb_inh_ru_lora_v2 --test_file path/to/test.parquet
    python scripts/evaluate.py --test_file path/to/test.parquet --output results/v0_test_results.json
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

import pandas as pd
import sacrebleu
import torch
import transformers
from packaging.version import Version
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# Ensure local src/ package is importable when run directly from the repo root
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ingush_translator.normalize import normalize_ingush
from ingush_translator.pipeline import (
    DEFAULT_CE_RU_MODEL,
    TRUE_CE_ID,
    TRUE_RUS_ID,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate an Ingush <-> Russian LoRA adapter (or zero-shot base model) on a parquet test set."
    )
    parser.add_argument(
        "--adapter",
        default=None,
        help="Path or Hugging Face repo ID for the LoRA adapter. Omit to evaluate the zero-shot base model.",
    )
    parser.add_argument(
        "--base_model",
        default=DEFAULT_CE_RU_MODEL,
        help=f"Base RU <-> Nakh model (default: {DEFAULT_CE_RU_MODEL}).",
    )
    parser.add_argument(
        "--test_file",
        required=True,
        help="Path to the held-out .parquet file containing parallel sentences.",
    )
    parser.add_argument(
        "--inh_col",
        default="inh",
        help="Column name for Ingush reference sentences (default: inh).",
    )
    parser.add_argument(
        "--ru_col",
        default="ru",
        help="Column name for Russian reference sentences (default: ru).",
    )
    parser.add_argument(
        "--output",
        default="results/eval_results.json",
        help="Output JSON path (default: results/eval_results.json).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Batch size for beam search generation (default: 16).",
    )
    parser.add_argument(
        "--num_beams",
        type=int,
        default=4,
        help="Number of beams for decoding (default: 4).",
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=160,
        help="Maximum input token length including language and EOS tokens (default: 160).",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=160,
        help="Maximum newly generated tokens per sentence (default: 160).",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=20,
        help="Number of sample translation rows to include in the output JSON (use -1 for all, default: 20).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Torch device (e.g., cuda:0 or cpu). Defaults to cuda:0 if available, else cpu.",
    )
    return parser.parse_args()


def load_model_and_tokenizer(
    base_model: str,
    adapter_path: Optional[str],
    device: str,
):
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    dtype_key = (
        "dtype"
        if Version(transformers.__version__) >= Version("4.56")
        else "torch_dtype"
    )

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForSeq2SeqLM.from_pretrained(base_model, **{dtype_key: dtype})

    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)

    model = model.to(device).eval()
    return model, tokenizer


@torch.no_grad()
def translate_batch(
    model,
    tokenizer,
    texts: List[str],
    src_id: int,
    tgt_id: int,
    device: str,
    batch_size: int = 16,
    num_beams: int = 4,
    max_length: int = 160,
    max_new_tokens: int = 160,
    desc: str = "Translating",
) -> List[str]:
    predictions: List[str] = []
    pad_id = tokenizer.pad_token_id
    eos_id = tokenizer.eos_token_id

    for start in tqdm(range(0, len(texts), batch_size), desc=desc):
        batch_texts = texts[start : start + batch_size]
        encoded_batch = [
            [src_id]
            + tokenizer.encode(
                text,
                add_special_tokens=False,
                truncation=True,
                max_length=max_length - 2,
            )
            + [eos_id]
            for text in batch_texts
        ]

        max_batch_len = max(len(seq) for seq in encoded_batch)
        input_ids = torch.full(
            (len(encoded_batch), max_batch_len),
            pad_id,
            dtype=torch.long,
            device=device,
        )
        attention_mask = torch.zeros(
            (len(encoded_batch), max_batch_len),
            dtype=torch.long,
            device=device,
        )

        for i, seq in enumerate(encoded_batch):
            seq_len = len(seq)
            input_ids[i, :seq_len] = torch.tensor(seq, dtype=torch.long, device=device)
            attention_mask[i, :seq_len] = 1

        out = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            forced_bos_token_id=tgt_id,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            no_repeat_ngram_size=3,
            repetition_penalty=1.15,
        )
        decoded = tokenizer.batch_decode(out[:, 2:], skip_special_tokens=True)
        predictions.extend(pred.strip() for pred in decoded)

    return predictions


def compute_metrics(preds: List[str], refs: List[str]) -> dict:
    chrf = sacrebleu.corpus_chrf(preds, [refs], word_order=2).score
    bleu = sacrebleu.corpus_bleu(preds, [refs]).score
    return {
        "chrf++": round(chrf, 2),
        "bleu": round(bleu, 2),
    }


def main() -> None:
    args = parse_args()

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    df = pd.read_parquet(args.test_file)

    for col in (args.inh_col, args.ru_col):
        if col not in df.columns:
            raise ValueError(
                f"Column '{col}' not found in {args.test_file}. "
                f"Available columns: {list(df.columns)}"
            )

    inh_refs = [normalize_ingush(str(x)) for x in df[args.inh_col].tolist()]
    ru_refs = [str(x).strip() for x in df[args.ru_col].tolist()]

    print(f"Loaded {len(df)} test pairs from {args.test_file}")
    print(f"Device: {device} | Base: {args.base_model} | Adapter: {args.adapter or 'None (zero-shot)'}")

    model, tokenizer = load_model_and_tokenizer(args.base_model, args.adapter, device)

    pred_ru = translate_batch(
        model=model,
        tokenizer=tokenizer,
        texts=inh_refs,
        src_id=TRUE_CE_ID,
        tgt_id=TRUE_RUS_ID,
        device=device,
        batch_size=args.batch_size,
        num_beams=args.num_beams,
        max_length=args.max_length,
        max_new_tokens=args.max_new_tokens,
        desc="Evaluating inh -> ru",
    )

    pred_inh = translate_batch(
        model=model,
        tokenizer=tokenizer,
        texts=ru_refs,
        src_id=TRUE_RUS_ID,
        tgt_id=TRUE_CE_ID,
        device=device,
        batch_size=args.batch_size,
        num_beams=args.num_beams,
        max_length=args.max_length,
        max_new_tokens=args.max_new_tokens,
        desc="Evaluating ru -> inh",
    )

    inh_to_ru_scores = compute_metrics(pred_ru, ru_refs)
    ru_to_inh_scores = compute_metrics(pred_inh, inh_refs)
    avg_scores = {
        "chrf++": round((inh_to_ru_scores["chrf++"] + ru_to_inh_scores["chrf++"]) / 2, 2),
        "bleu": round((inh_to_ru_scores["bleu"] + ru_to_inh_scores["bleu"]) / 2, 2),
    }

    sample_limit = len(df) if args.num_samples < 0 else min(args.num_samples, len(df))
    samples = [
        {
            "inh_ref": inh_refs[i],
            "ru_ref": ru_refs[i],
            "pred_ru": pred_ru[i],
            "pred_inh": pred_inh[i],
        }
        for i in range(sample_limit)
    ]

    results = {
        "num_sentences": len(df),
        "inh_to_ru": inh_to_ru_scores,
        "ru_to_inh": ru_to_inh_scores,
        "average": avg_scores,
        "samples": samples,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("\n--- Evaluation Summary ---")
    print(f"inh -> ru | ChrF++: {inh_to_ru_scores['chrf++']:.2f} | BLEU: {inh_to_ru_scores['bleu']:.2f}")
    print(f"ru -> inh | ChrF++: {ru_to_inh_scores['chrf++']:.2f} | BLEU: {ru_to_inh_scores['bleu']:.2f}")
    print(f"Average   | ChrF++: {avg_scores['chrf++']:.2f} | BLEU: {avg_scores['bleu']:.2f}")
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()