# Architecture & Pipeline Notes

This document covers the technical design, normalization logic, data preparation, and training pipeline used in the current `v2` checkpoint of `ingush-translator`. As the project evolves, individual components (such as the pivot strategy, base model, or fine-tuning method) may be replaced or extended.

---

## 1. Inference Pipeline (Two-Hop Translation)

In `v2`, translation between English and Ingush is split into two sequential decoding passes through Russian, implemented in `src/ingush_translator/pipeline.py` (`TwoHopTranslator`):

- **Hop 1 (`EN <-> RU`):** Uses Meta's [`facebook/nllb-200-distilled-600M`](https://huggingface.co/facebook/nllb-200-distilled-600M) (NLLB Team et al., 2022) with standard FLORES-200 language tags (`eng_Latn` and `rus_Cyrl`).
- **Hop 2 (`RU <-> INH`):** Uses [`NM-development/nllb-ce-rus-v0`](https://huggingface.co/NM-development/nllb-ce-rus-v0) (from *The first open machine translation system for the Chechen language*, [arXiv:2507.12672](https://arxiv.org/abs/2507.12672)) combined with a PEFT LoRA adapter trained on Russian-Ingush pairs.

### Decoding & Token Routing

In Hop 2, language routing is handled with explicit token IDs rather than high-level `tokenizer.src_lang` lookups:

- **`256147` (`rus_Cyrl`):** The standard Russian language token ID in the `NLLB-200` SentencePiece vocabulary.
- **`270296` (adapted Nakh language token):** The custom Chechen language token ID appended at the end of the extended SentencePiece vocabulary when `NM-development/nllb-ce-rus-v0` was created on top of `nllb-200-distilled-600M`. Because our LoRA adapter adapts that Chechen-Russian pathway to Ingush, `270296` is reused as the Ingush source/target tag.

Manually constructing `[src_id] + encoded_tokens + [eos_token_id]` and passing `forced_bos_token_id=tgt_id` avoids silent mapping issues across different `transformers` versions (where `AutoTokenizer` or fast NLLB tokenizers can fail to register custom added language codes in `lang_code_to_id` and fall back to `<unk>`).

Default generation settings in `TwoHopTranslator`:
- **Beam search:** `num_beams=4`
- **Maximum output length:** `max_new_tokens=160`
- **Repetition controls:** `no_repeat_ngram_size=3` on both hops, plus `repetition_penalty=1.15` on Hop 2
- **Device placement:** Runs on CPU (`float32`) when CUDA is unavailable, loads both hops onto a single CUDA GPU (`float16`) when one GPU is present, and distributes Hop 1 (`cuda:0`) and Hop 2 (`cuda:1`) across two GPUs on multi-GPU machines

<details>
<summary><b>Alternatives considered and generation parameter tuning guide</b></summary>

### Architectural Alternatives Considered
- **Direct `EN <-> INH` fine-tuning:** Would eliminate the Russian pivot and halve inference latency, but requires either native English-Ingush parallel data (currently unavailable at scale) or double-pivoted synthetic training data that bakes pivot errors permanently into model weights.
- **Larger base models (`nllb-200-3.3B` or `MADLAD-400`):** Offer stronger multilingual priors, but require significantly more VRAM for both fine-tuning and local inference, reducing accessibility on consumer hardware and free-tier GPUs.
- **Single-model multilingual adapter:** Training one adapter on both `EN <-> RU` and `RU <-> INH` is possible, but keeping Hop 1 frozen preserves Meta's high-resource `EN <-> RU` quality with zero risk of catastrophic forgetting.

### Tuning Generation Parameters
Users can adjust decoding behavior in `pipeline.py` (or pass `num_beams` directly to `en_to_inh()` / `inh_to_en()`) depending on whether they prioritize speed, literal fidelity, or fluency:

| Parameter | Default | Why This Default | What Changes When Tweaked |
| :--- | :---: | :--- | :--- |
| `num_beams` | `4` | Balances translation accuracy and decoding speed across two sequential hops. | **Lower (`1`, greedy):** ~2x to 3x faster on CPU, but more prone to awkward word order and dropped clauses. **Higher (`6` to `8`):** Slightly better fluency on complex literary sentences, with diminishing returns and noticeably slower inference. |
| `max_new_tokens` | `160` | Matches the `MAX_LEN=160` training sequence cap used in `v1` and `v2`. | **Lower (`64` to `100`):** Safer for short UI strings or chat messages. **Higher (`256+`):** Allows longer paragraph inputs, though outputs beyond ~160 tokens operate outside the adapter's training length distribution and may lose coherence. |
| `no_repeat_ngram_size` | `3` | Prevents low-resource decoders from entering infinite phrase loops. | **Disabled (`0`):** Can improve naturalness on sentences with intentional repetition (e.g., poetic or emphatic phrasing), at the risk of hallucinated loops. **Lower (`2`):** Too strict; frequently blocks valid repeated grammatical particles in Ingush and Russian. |
| `repetition_penalty` | `1.15` (Hop 2) | Mildly discourages repeated tokens without distorting natural word choice. | **Lower (`1.0`, off):** More faithful to raw model probabilities; useful when debugging model outputs. **Higher (`1.3+`):** Forces the model to avoid common function words and case markers, often producing fragmented or unnatural Ingush. |

</details>

---

## 2. Orthography & Text Normalization

Ingush is written in a modified Cyrillic script that relies on the **palochka (`Ӏ`, Unicode U+04C0)** to represent phonemic distinctions such as ejectives and pharyngeals (for example, `гӀ`, `кӀ`, `тӀ`, `хӀ`, `чӀ`, `пӀ`, `цӀ`, or word-initial `Ӏуйре`). Because the palochka is absent from standard keyboard layouts, user input and web text frequently substitute visually similar characters:

- Latin capital `I` or lowercase `l`
- Digit `1`
- Vertical bar `|`
- Cyrillic small palochka `ӏ` (U+04CF) or Cyrillic dotted `І` (U+0406)

### Inference Normalization (`normalize_ingush()`)

Before Hop 2 encodes any Ingush text, `src/ingush_translator/normalize.py` applies three steps:
1. **Unicode NFC normalization** (`unicodedata.normalize("NFC", text)`) to unify canonically equivalent character sequences (such as decomposed Cyrillic `й` or `ё`).
2. **Context-aware palochka repair** using the regex `(?<=[А-Яа-яЁё])[Il1ӏІ\|]|[Il1ӏІ\|](?=[А-Яа-яЁё])`, which replaces any lookalike character with `Ӏ` (U+04C0) when it appears immediately adjacent to a Cyrillic letter.
3. **Whitespace cleanup** to collapse repeated spaces and strip leading/trailing whitespace.

### Wikipedia Preprocessing (`clean_wiki_text()`)

During `v2` back-translation preparation, monolingual Ingush sentences were extracted from [Ingush Wikipedia](https://inh.wikipedia.org/). Raw Wikipedia text contains encyclopedic formatting artifacts that rarely appear in normal prose and degrade subword tokenization. `clean_wiki_text()` applies targeted cleanup before back-translation:

- **Combining acute stress marks (`\u0301`):** Russian and Ingush Wikipedia articles frequently place combining acute accents over vowels in headwords, biographical entries, and toponyms (for example, `Ингуше́тия`) to indicate lexical stress. Stripping `\u0301` prevents SentencePiece from splitting stressed words into rare or fragmented subword sequences.
- **Empty parenthetical remnants (`\(\s*[,;:\-\s]*\)`):** Removing Wiki markup templates (such as IPA transcriptions, audio links, or foreign-script glosses like `{{lang-ru|...}}`) often leaves behind orphaned punctuation such as `()`, `(, )`, or `( ; )`. Stripping these prevents the model from learning malformed punctuation patterns during back-translation.
- **Whitespace collapse:** Removes double spaces left behind after template or parenthetical removal.

<details>
<summary><b>Normalization design rationale, edge cases, and known limitations</b></summary>

### Why NFC Instead of NFKC?
`NFC` (Canonical Composition) merges decomposed diacritics without altering semantically distinct characters. `NFKC` (Compatibility Composition) is more aggressive and can rewrite mathematical symbols, fractions, or superscripts in ways that are unnecessary for general translation.

### Why Standardize on Uppercase Palochka (`Ӏ`, U+04C0)?
Unicode defines both an uppercase palochka (`Ӏ`, U+04C0) and a lowercase palochka (`ӏ`, U+04CF). In practice, most digital Chechen and Ingush corpora, keyboards, and the `nllb-ce-rus-v0` tokenizer predominantly use U+04C0 regardless of word casing. Mapping `ӏ` (U+04CF) to `Ӏ` (U+04C0) ensures the model sees a single consistent token representation instead of splitting probability mass across two visually identical codepoints.

### Edge Cases & Limitations of Context-Aware Palochka Repair
Restricting replacement to characters adjacent to Cyrillic letters protects standalone numbers (`2026`, `15`) and Latin words (`Python`, `COVID-19`) in mixed-script input, but introduces a few known edge cases:

- **Digits attached to Cyrillic without a space:** Inputs like `1апрель` or `класс1` have a `1` directly touching a Cyrillic character and will be rewritten to `Ӏапрель` or `классӀ`.
- **Mixed-script typos or identifiers:** A Cyrillic letter immediately followed by a Latin `I`/`l` or digit `1` (such as Russian license-plate style codes or typos like `А1`) will trigger replacement.
- **Ukrainian or Belarusian Cyrillic `І`:** If a user passes text containing Ukrainian or Belarusian words with dotted Cyrillic `І` (U+0406), it will be converted to `Ӏ`. For an Ingush-focused pipeline this is an acceptable trade-off, since U+0406 is one of the most common accidental palochka substitutes on Cyrillic mobile keyboards.
- **Isolated palochka:** A standalone `I`, `l`, or `1` surrounded on both sides by spaces or punctuation will not be converted. In valid Ingush orthography, `Ӏ` is always part of a word adjacent to a Cyrillic letter, so this rarely affects real sentences.

### Limitations of Wikipedia Cleaning (`clean_wiki_text()`)
- The current cleaner targets the highest-frequency artifacts observed in the 12,000-sentence `v2` Wikipedia extract (stress marks, empty parentheses, and spacing).
- It does not currently normalize older/non-standard Ingush spelling variants, strip nested reference brackets that survive imperfect dump parsing, or handle rare HTML entities; those cases are currently filtered downstream by length-ratio and word-count thresholds during back-translation filtering.

</details>

---

## 3. Transfer Learning & LoRA Adaptation

Rather than training an Ingush translation model from scratch or extending the vocabulary of vanilla `NLLB-200`, `v1` and `v2` adapt [`NM-development/nllb-ce-rus-v0`](https://huggingface.co/NM-development/nllb-ce-rus-v0), a model already fine-tuned on ~171k Chechen-Russian parallel pairs.

### Why Chechen Transfer Works Here
- **Shared Nakh Grammar:** Chechen and Ingush are closely related sister languages in the Nakh branch. They share ergative alignment, noun-class agreement systems, postpositional syntax, and a large portion of core vocabulary.
- **Native Palochka Representation:** `nllb-ce-rus-v0` already includes extended subword coverage for Cyrillic palochka (`Ӏ`) sequences, removing the need to initialize and train new embedding vectors from scratch on a small corpus.

### Adapter Configuration (`v2`)
To adapt Chechen-Russian weights to Ingush without overwriting the base model's broader Nakh-Russian representations, Hop 2 is fine-tuned with **LoRA (Low-Rank Adaptation)** via Hugging Face `peft`:

- **Rank & Scaling:** `r=16`, `alpha=32` (~1.3% trainable parameters; full target module list and dropout settings are defined in `configs/v1_human.yaml` and `configs/v2_backtrans.yaml`).
- **Objective Regularization (`v2`):** Cross-entropy loss with **label smoothing (`0.1`)** to prevent overconfidence on noisy synthetic Russian inputs generated during back-translation.
- **Checkpoint Footprint:** Only the lightweight LoRA adapter weights are saved and distributed, while the base `nllb-ce-rus-v0` weights are loaded at runtime.

<details>
<summary><b>Adaptation trade-offs and alternatives considered</b></summary>

- **LoRA vs. Full Fine-Tuning:** Full fine-tuning of a 600M-parameter model on ~5.7k human pairs carries a high risk of catastrophic forgetting, particularly for rare vocabulary and Russian fluency inherited from the Chechen base model. Constraining updates to low-rank matrices (`r=16`) acts as an implicit regularizer and keeps per-iteration checkpoints small and fast to compare.
- **LoRA vs. QLoRA (4-bit):** Because `nllb-ce-rus-v0` (~615M parameters) fits comfortably in 16 GB VRAM in standard FP16 mixed precision, 4-bit quantization during training was unnecessary and would add dequantization latency without unlocking a meaningful batch-size advantage.
- **Rank Selection (`r=16` vs. `r=8` or `r=32`):** Lower ranks (`r=8`) can underfit morphological shifts between Chechen and Ingush (such as Chechen `ву`/`ду`/`муха` vs. Ingush `ва`/`да`/`мишта`), while higher ranks (`r=32+`) increase overfitting risk on small literary corpora. `r=16, alpha=32` was chosen as a balanced starting point and remains easy to revisit in future checkpoints as data volume grows.

</details>

---

## 4. Data Pipeline & Back-Translation

Data quality and leakage prevention have a larger impact on low-resource NMT than model size. The `v2` training corpus combines deduplicated human-translated literature with filtered modern-domain synthetic data.

### Human Parallel Corpus Cleaning & Splitting
1. **Source Aggregation:** Combined public Russian-Ingush sentence pairs from [`parchiev/ingush-russian`](https://huggingface.co/datasets/parchiev/ingush-russian) and [`lingtrain/ingush-russian`](https://huggingface.co/datasets/lingtrain/ingush-russian).
2. **Strict Deduplication:** Auditing the combined datasets revealed ~92% exact and near-duplicate overlap across entries. Stripping duplicates reduced the corpus to **5,741 unique human-written pairs**.
3. **Work-Grouped Holdout Split:** Instead of splitting sentences randomly, pairs were grouped by `work_title` prior to partitioning. This produced a **500-sentence unseen holdout set (`test.parquet`)** covering completely unseen literary works (496 sentences from `parchiev`, 4 from `lingtrain`).

### Modern-Domain Back-Translation (`v2`)
Because the human corpus is heavily literary, `v1` struggled with contemporary vocabulary and retained some Chechen morphological bleed-through on everyday sentences. To broaden domain coverage in `v2`:

1. **Monolingual Extraction:** 12,000 modern Ingush sentences were extracted from [Ingush Wikipedia](https://inh.wikipedia.org/) and passed through `normalize_ingush()` and `clean_wiki_text()`.
2. **Synthetic Russian Generation:** The `v1` checkpoint translated these sentences in `inh -> ru` mode to create synthetic Russian source sentences (`ru_bt`).
3. **Heuristic Filtering:** Pairs were filtered to enforce a minimum length of **4 words** and a Russian-to-Ingush length ratio within **`0.45 <= len(ru) / len(inh) <= 2.2`**, removing truncated, hallucinated, or untranslated outputs. This retained **10,738 clean synthetic pairs**.
4. **Epoch Mixing (`29,614` examples/epoch):** Human pairs were upsampled **2x** in both directions (`inh <-> ru`) and combined with the 10,738 Wikipedia pairs trained strictly one-way (`ru_bt -> inh`).

<details>
<summary><b>Data design rationale, filtering limits, and future directions</b></summary>

- **Why Train Wikipedia Pairs One-Way (`ru_bt -> inh`)?** In back-translation, the target side (`inh`) is authentic human-written Ingush while the source side (`ru_bt`) is noisy machine-generated Russian. Training in `ru_bt -> inh` forces the decoder to produce natural modern Ingush even from imperfect inputs. Training the reverse direction (`inh -> ru_bt`) would teach the Russian decoder to imitate `v1`'s translation errors. The known trade-off is that `v2` improved modern `EN -> INH` significantly more than modern `INH -> EN`.
- **Why 2x Human Upsampling?** Without upsampling, synthetic Wikipedia pairs outnumber clean human pairs nearly 2-to-1 per direction, which can skew the model toward encyclopedic phrasing and degrade general literary/conversational accuracy.
- **Limitations of Heuristic Length Filtering:** Word-count and length-ratio filters catch obvious hallucinations and empty outputs cheaply, but they cannot detect fluent-looking mistranslations where `v1` produced a grammatically valid Russian sentence with the wrong meaning. Future iterations (`v3+`) can strengthen filtering with multilingual sentence-embedding similarity (e.g., LaBSE) or add filtered forward-translation (`ru -> inh_ft`) and bilingual dictionary pairs to close the `inh -> ru` modern-domain gap.

</details>

---

## 5. Distributed Training & Reproducibility

### Systems Optimizations (`v2` DDP Pipeline)
On a Kaggle 2x NVIDIA T4 environment (16 GB VRAM per GPU, FP16 mixed precision), an initial single-GPU training baseline over 29,614 examples/epoch ran at roughly **57 minutes per epoch**. Four systems-level adjustments in `scripts/train_lora_ddp.py` reduced observed epoch time to roughly **8.5 minutes** while keeping the training math unchanged (`MAX_LEN=160`, effective batch size `32`, LoRA `r=16, alpha=32`):

| Adjustment | Implementation Detail |
| :--- | :--- |
| **Dual-GPU DDP (`torchrun`)** | Splits batches across 2x CUDA GPUs and wraps gradient accumulation steps in `model.no_sync()` to avoid redundant all-reduce communication before optimizer steps. |
| **Distributed Length-Bucketed Batching** | Sorts and buckets sequences of similar token lengths per rank before batching, reducing wasted quadratic self-attention compute on `<pad>` tokens. |
| **Disabled Gradient Checkpointing** | Removes ~30% activation recomputation overhead since per-GPU `batch_size=8` at `MAX_LEN=160` fits within 16 GB VRAM under LoRA. |
| **Upfront Pre-Tokenization** | Tokenizes the epoch dataset once before training and serves cached tensors with `num_workers=2` and `pin_memory=True`. |

### Reproducing Training & Evaluation

Training (`scripts/train_lora_ddp.py`) requires Linux with NVIDIA CUDA GPUs and prepared `.parquet` splits (matching the schema and paths specified in `configs/v2_backtrans.yaml`).

**1. Launch Dual-GPU DDP Training:**
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
torchrun --standalone --nproc_per_node=2 scripts/train_lora_ddp.py
```

**2. Run Official Unseen Holdout Evaluation:**
Evaluates both `inh -> ru` and `ru -> inh` on `test.parquet` using `sacrebleu` (`ChrF++` with `word_order=2` and `BLEU`) and writes results to JSON:
```bash
python scripts/evaluate.py --adapter path/to/nllb_inh_ru_lora_v2 --test_file path/to/test.parquet
```

<details>
<summary><b>Hardware caveats and scaling trade-offs</b></summary>

- **Environment Sensitivity:** The ~57 min to ~8.5 min reduction reflects a specific Kaggle 2x T4 setup. On newer GPUs (e.g., A100/L40S with BF16 and higher memory bandwidth) or slower CPU dataloaders, absolute runtimes and relative speedups will differ.
- **Single-GPU Training:** If running on a single CUDA GPU, launch with `--nproc_per_node=1` and double `gradient_accumulation_steps` to preserve the effective batch size of `32`.
- **When to Re-Enable Gradient Checkpointing:** If future iterations increase `MAX_LEN` beyond `160`, switch to full fine-tuning, or move to a larger base model, re-enabling gradient checkpointing will be necessary to stay within 16 GB VRAM.
- **Memory Scaling of Pre-Tokenization:** Upfront tokenization is fast and simple for ~30k examples, but if future corpora scale into hundreds of thousands or millions of pairs, switching to memory-mapped datasets (e.g., Hugging Face `datasets` Arrow format) or on-the-fly tokenization will be more RAM-efficient.

</details>