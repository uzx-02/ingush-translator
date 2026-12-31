"""Distributed (DDP) LoRA fine-tuning for Russian <-> Ingush NLLB translation.

Implements the v2 training pipeline:
  - Upfront pre-tokenization of bidirectional human pairs (with upsampling)
    and optional one-way filtered Wikipedia back-translations (ru_bt -> inh)
  - Distributed length-bucketed batching to minimize padding overhead
  - Dual-GPU DDP via torchrun with gradient accumulation (model.no_sync())
  - Cross-entropy with label smoothing and cosine LR schedule (6% warmup)
  - Per-epoch validation ChrF++ (inh -> ru and ru -> inh) and best-adapter saving

Usage (2x CUDA GPUs):
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    torchrun --standalone --nproc_per_node=2 scripts/train_lora_ddp.py \
        --config configs/v2_backtrans.yaml \
        --train_file path/to/train.parquet \
        --val_file path/to/val.parquet \
        --wiki_file path/to/wiki_bt_filtered.parquet \
        --output_dir outputs/nllb_inh_ru_lora_v2

Usage (1x CUDA GPU, preserving effective batch size 32):
    torchrun --standalone --nproc_per_node=1 scripts/train_lora_ddp.py \
        --config configs/v2_backtrans.yaml \
        --train_file path/to/train.parquet \
        --val_file path/to/val.parquet \
        --grad_accum 4
"""

import argparse
import contextlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import sacrebleu
import torch
import torch.distributed as dist
import torch.nn.functional as F
import transformers
import yaml
from packaging.version import Version
from peft import LoraConfig, TaskType, get_peft_model
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, Sampler
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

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
        description="Train an Ingush <-> Russian LoRA adapter with PyTorch DDP."
    )
    parser.add_argument(
        "--config",
        default="configs/v2_backtrans.yaml",
        help="Path to YAML training config (default: configs/v2_backtrans.yaml).",
    )
    parser.add_argument(
        "--train_file",
        default="data/train.parquet",
        help="Path to human parallel training split (.parquet).",
    )
    parser.add_argument(
        "--val_file",
        default="data/val.parquet",
        help="Path to validation split (.parquet).",
    )
    parser.add_argument(
        "--wiki_file",
        default=None,
        help="Optional path to filtered Wikipedia back-translation split (.parquet).",
    )
    parser.add_argument(
        "--inh_col",
        default="inh",
        help="Column name for Ingush sentences in parquet files (default: inh).",
    )
    parser.add_argument(
        "--ru_col",
        default="ru",
        help="Column name for Russian sentences in parquet files (default: ru).",
    )
    parser.add_argument(
        "--output_dir",
        default="outputs/nllb_inh_ru_lora_v2",
        help="Directory to save best LoRA adapter and train_history.json.",
    )
    parser.add_argument(
        "--grad_accum",
        type=int,
        default=None,
        help="Override gradient accumulation steps from YAML config.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override number of training epochs from YAML config.",
    )
    parser.add_argument(
        "--val_batch_size",
        type=int,
        default=16,
        help="Batch size for validation beam search (default: 16).",
    )
    parser.add_argument(
        "--val_num_beams",
        type=int,
        default=4,
        help="Number of beams for validation decoding (default: 4).",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=2,
        help="DataLoader worker processes per rank (default: 2).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42).",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_distributed() -> Tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
        return rank, world_size, local_rank, device

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return 0, 1, 0, device


def cleanup_distributed(world_size: int) -> None:
    if world_size > 1 and dist.is_initialized():
        dist.destroy_process_group()


def pretokenize_examples(
    pairs: List[Tuple[str, str, int, int]],
    tokenizer,
    max_len: int,
) -> List[Tuple[List[int], List[int]]]:
    """Tokenize (src_text, tgt_text, src_id, tgt_id) pairs upfront."""
    eos_id = tokenizer.eos_token_id
    max_body = max_len - 2
    encoded: List[Tuple[List[int], List[int]]] = []

    for src_text, tgt_text, src_id, tgt_id in pairs:
        src_ids = (
            [src_id]
            + tokenizer.encode(
                src_text,
                add_special_tokens=False,
                truncation=True,
                max_length=max_body,
            )
            + [eos_id]
        )
        tgt_ids = (
            [tgt_id]
            + tokenizer.encode(
                tgt_text,
                add_special_tokens=False,
                truncation=True,
                max_length=max_body,
            )
            + [eos_id]
        )
        encoded.append((src_ids, tgt_ids))

    return encoded


class PreTokenizedDataset(Dataset):
    def __init__(self, examples: List[Tuple[List[int], List[int]]]):
        self.examples = examples
        self.lengths = [len(src) + len(tgt) for src, tgt in examples]

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Tuple[List[int], List[int]]:
        return self.examples[idx]


class DistributedLengthBucketBatchSampler(Sampler[List[int]]):
    """Shards indices across ranks and buckets by sequence length per epoch."""

    def __init__(
        self,
        lengths: List[int],
        batch_size: int,
        rank: int,
        world_size: int,
        seed: int = 42,
        bucket_mult: int = 32,
        use_bucketing: bool = True,
    ):
        self.lengths = lengths
        self.batch_size = batch_size
        self.rank = rank
        self.world_size = world_size
        self.seed = seed
        self.bucket_mult = bucket_mult
        self.use_bucketing = use_bucketing
        self.epoch = 0

        # Ensure every rank gets the exact same number of batches per epoch
        self.num_samples_per_rank = len(lengths) // world_size
        self.num_batches = self.num_samples_per_rank // batch_size

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        total_used = self.num_samples_per_rank * self.world_size
        indices = list(range(len(self.lengths)))
        rng.shuffle(indices)
        indices = indices[:total_used]

        # Shard to this rank
        rank_indices = indices[self.rank : total_used : self.world_size]

        if self.use_bucketing:
            mega_size = self.batch_size * self.bucket_mult
            batches: List[List[int]] = []
            for start in range(0, len(rank_indices), mega_size):
                chunk = rank_indices[start : start + mega_size]
                chunk.sort(key=lambda i: self.lengths[i])
                for b_start in range(0, len(chunk) - self.batch_size + 1, self.batch_size):
                    batches.append(chunk[b_start : b_start + self.batch_size])
            batches = batches[: self.num_batches]
            rng.shuffle(batches)
        else:
            batches = [
                rank_indices[i : i + self.batch_size]
                for i in range(0, self.num_batches * self.batch_size, self.batch_size)
            ]

        yield from batches


def make_collate_fn(pad_id: int):
    def collate(batch: List[Tuple[List[int], List[int]]]) -> Dict[str, torch.Tensor]:
        max_src = max(len(src) for src, _ in batch)
        max_tgt = max(len(tgt) for _, tgt in batch)

        bsz = len(batch)
        input_ids = torch.full((bsz, max_src), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_src), dtype=torch.long)
        labels = torch.full((bsz, max_tgt), -100, dtype=torch.long)

        for i, (src, tgt) in enumerate(batch):
            input_ids[i, : len(src)] = torch.tensor(src, dtype=torch.long)
            attention_mask[i, : len(src)] = 1
            labels[i, : len(tgt)] = torch.tensor(tgt, dtype=torch.long)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    return collate


def load_training_pairs(
    train_file: str,
    wiki_file: Optional[str],
    inh_col: str,
    ru_col: str,
    human_upsample: int,
) -> List[Tuple[str, str, int, int]]:
    human_df = pd.read_parquet(train_file)
    for col in (inh_col, ru_col):
        if col not in human_df.columns:
            raise ValueError(
                f"Column '{col}' not found in {train_file}. Available: {list(human_df.columns)}"
            )

    pairs: List[Tuple[str, str, int, int]] = []
    human_inh = [normalize_ingush(str(x)) for x in human_df[inh_col].tolist()]
    human_ru = [str(x).strip() for x in human_df[ru_col].tolist()]

    for _ in range(human_upsample):
        for inh_text, ru_text in zip(human_inh, human_ru):
            pairs.append((inh_text, ru_text, TRUE_CE_ID, TRUE_RUS_ID))
            pairs.append((ru_text, inh_text, TRUE_RUS_ID, TRUE_CE_ID))

    if wiki_file:
        wiki_df = pd.read_parquet(wiki_file)
        for col in (inh_col, ru_col):
            if col not in wiki_df.columns:
                raise ValueError(
                    f"Column '{col}' not found in {wiki_file}. Available: {list(wiki_df.columns)}"
                )
        wiki_inh = [normalize_ingush(str(x)) for x in wiki_df[inh_col].tolist()]
        wiki_ru = [str(x).strip() for x in wiki_df[ru_col].tolist()]
        # Train Wikipedia back-translations strictly one-way: ru_bt -> inh
        for inh_text, ru_text in zip(wiki_inh, wiki_ru):
            pairs.append((ru_text, inh_text, TRUE_RUS_ID, TRUE_CE_ID))

    return pairs


@torch.no_grad()
def evaluate_direction(
    model,
    tokenizer,
    sources: List[str],
    refs: List[str],
    src_id: int,
    tgt_id: int,
    device: torch.device,
    batch_size: int = 16,
    num_beams: int = 4,
    max_len: int = 160,
) -> float:
    model.eval()
    preds: List[str] = []
    pad_id = tokenizer.pad_token_id
    eos_id = tokenizer.eos_token_id

    for start in range(0, len(sources), batch_size):
        chunk = sources[start : start + batch_size]
        encoded = [
            [src_id]
            + tokenizer.encode(
                text,
                add_special_tokens=False,
                truncation=True,
                max_length=max_len - 2,
            )
            + [eos_id]
            for text in chunk
        ]
        max_b = max(len(seq) for seq in encoded)
        input_ids = torch.full((len(encoded), max_b), pad_id, dtype=torch.long, device=device)
        attention_mask = torch.zeros((len(encoded), max_b), dtype=torch.long, device=device)
        for i, seq in enumerate(encoded):
            input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            attention_mask[i, : len(seq)] = 1

        out = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            forced_bos_token_id=tgt_id,
            max_new_tokens=max_len,
            num_beams=num_beams,
            no_repeat_ngram_size=3,
            repetition_penalty=1.15,
        )
        decoded = tokenizer.batch_decode(out[:, 2:], skip_special_tokens=True)
        preds.extend(p.strip() for p in decoded)

    score = sacrebleu.corpus_chrf(preds, [refs], word_order=2).score
    return round(score, 2)


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    rank, world_size, local_rank, device = setup_distributed()
    is_main = rank == 0
    set_seed(args.seed + rank)

    base_model_name = cfg.get("base_model", DEFAULT_CE_RU_MODEL)
    data_cfg = cfg.get("data", {})
    lora_cfg = cfg.get("lora", {})
    train_cfg = cfg.get("training", {})

    human_upsample = int(data_cfg.get("human_upsample_factor", 2))
    epochs = int(args.epochs if args.epochs is not None else train_cfg.get("epochs", 4))
    max_len = int(train_cfg.get("max_len", 160))
    batch_size = int(train_cfg.get("per_gpu_batch_size", 8))
    grad_accum = int(
        args.grad_accum if args.grad_accum is not None else train_cfg.get("grad_accum", 2)
    )
    lr = float(train_cfg.get("lr", 3.0e-4))
    label_smoothing = float(train_cfg.get("label_smoothing", 0.1))
    use_bucketing = bool(train_cfg.get("length_bucketing", True))
    use_grad_ckpt = bool(train_cfg.get("gradient_checkpointing", False))

    if is_main:
        print(
            f"Starting DDP training | world_size={world_size} | base={base_model_name} | "
            f"epochs={epochs} | batch_size={batch_size} | grad_accum={grad_accum} | "
            f"effective_bsz={batch_size * grad_accum * world_size}"
        )

    tokenizer = AutoTokenizer.from_pretrained(base_model_name)

    # Load and pre-tokenize training data upfront
    raw_pairs = load_training_pairs(
        train_file=args.train_file,
        wiki_file=args.wiki_file,
        inh_col=args.inh_col,
        ru_col=args.ru_col,
        human_upsample=human_upsample,
    )
    encoded_examples = pretokenize_examples(raw_pairs, tokenizer, max_len=max_len)
    dataset = PreTokenizedDataset(encoded_examples)

    if is_main:
        print(f"Prepared {len(dataset)} pre-tokenized training examples per epoch.")

    val_inh: List[str] = []
    val_ru: List[str] = []
    if is_main:
        val_df = pd.read_parquet(args.val_file)
        val_inh = [normalize_ingush(str(x)) for x in val_df[args.inh_col].tolist()]
        val_ru = [str(x).strip() for x in val_df[args.ru_col].tolist()]
        print(f"Loaded {len(val_df)} validation pairs from {args.val_file}.")

    sampler = DistributedLengthBucketBatchSampler(
        lengths=dataset.lengths,
        batch_size=batch_size,
        rank=rank,
        world_size=world_size,
        seed=args.seed,
        use_bucketing=use_bucketing,
    )
    dataloader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=make_collate_fn(tokenizer.pad_token_id),
    )

    use_fp16 = device.type == "cuda"
    dtype_key = (
        "dtype"
        if Version(transformers.__version__) >= Version("4.56")
        else "torch_dtype"
    )
    base_model = AutoModelForSeq2SeqLM.from_pretrained(
        base_model_name,
        **{dtype_key: torch.float32},
    )

    if use_grad_ckpt:
        base_model.gradient_checkpointing_enable()

    peft_config = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=int(lora_cfg.get("r", 16)),
        lora_alpha=int(lora_cfg.get("alpha", 32)),
        lora_dropout=float(lora_cfg.get("dropout", 0.05)),
        target_modules=list(
            lora_cfg.get(
                "target_modules",
                ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
            )
        ),
    )
    model = get_peft_model(base_model, peft_config).to(device)

    if is_main:
        model.print_trainable_parameters()

    if world_size > 1:
        model = DDP(
            model,
            device_ids=[local_rank] if device.type == "cuda" else None,
            output_device=local_rank if device.type == "cuda" else None,
            find_unused_parameters=False,
        )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(dataloader) / grad_accum)
    total_steps = steps_per_epoch * epochs
    warmup_steps = int(total_steps * 0.06)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=use_fp16)

    out_dir = Path(args.output_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)

    history: List[Dict[str, float]] = []
    best_val_avg = -1.0

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        sampler.set_epoch(epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)

        running_loss = 0.0
        num_micro_steps = 0
        total_micro_steps = len(dataloader)

        for step, batch in enumerate(dataloader, start=1):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            is_sync_step = (step % grad_accum == 0) or (step == total_micro_steps)
            sync_ctx = (
                model.no_sync()
                if (world_size > 1 and not is_sync_step)
                else contextlib.nullcontext()
            )

            with sync_ctx:
                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_fp16):
                    outputs = model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        labels=batch["labels"],
                    )
                    logits = outputs.logits
                    raw_loss = F.cross_entropy(
                        logits.view(-1, logits.size(-1)),
                        batch["labels"].view(-1),
                        ignore_index=-100,
                        label_smoothing=label_smoothing,
                    )
                    scaled_loss = raw_loss / grad_accum

                scaler.scale(scaled_loss).backward()

            running_loss += raw_loss.item()
            num_micro_steps += 1

            if is_sync_step:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        # Average training loss across ranks
        loss_tensor = torch.tensor(
            [running_loss, float(num_micro_steps)], dtype=torch.float64, device=device
        )
        if world_size > 1:
            dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
        mean_loss = round((loss_tensor[0] / max(loss_tensor[1], 1.0)).item(), 4)
        elapsed_min = round((time.time() - epoch_start) / 60.0, 1)

        if world_size > 1:
            dist.barrier()

        if is_main:
            raw_model = model.module if isinstance(model, DDP) else model
            val_inh2ru = evaluate_direction(
                model=raw_model,
                tokenizer=tokenizer,
                sources=val_inh,
                refs=val_ru,
                src_id=TRUE_CE_ID,
                tgt_id=TRUE_RUS_ID,
                device=device,
                batch_size=args.val_batch_size,
                num_beams=args.val_num_beams,
                max_len=max_len,
            )
            val_ru2inh = evaluate_direction(
                model=raw_model,
                tokenizer=tokenizer,
                sources=val_ru,
                refs=val_inh,
                src_id=TRUE_RUS_ID,
                tgt_id=TRUE_CE_ID,
                device=device,
                batch_size=args.val_batch_size,
                num_beams=args.val_num_beams,
                max_len=max_len,
            )
            val_avg = round((val_inh2ru + val_ru2inh) / 2.0, 2)

            record = {
                "epoch": epoch,
                "minutes": elapsed_min,
                "loss": mean_loss,
                "val_inh2ru": val_inh2ru,
                "val_ru2inh": val_ru2inh,
            }
            history.append(record)
            print(
                f"Epoch {epoch}/{epochs} | {elapsed_min:.1f} min | loss={mean_loss:.4f} | "
                f"val_inh2ru={val_inh2ru:.2f} | val_ru2inh={val_ru2inh:.2f} | avg={val_avg:.2f}"
            )

            with (out_dir / "train_history.json").open("w", encoding="utf-8") as f:
                json.dump(history, f, indent=2)

            if val_avg > best_val_avg:
                best_val_avg = val_avg
                raw_model.save_pretrained(out_dir)
                print(f"Saved new best adapter checkpoint to {out_dir} (val avg ChrF++={val_avg:.2f})")

        if world_size > 1:
            dist.barrier()

    cleanup_distributed(world_size)


if __name__ == "__main__":
    main()