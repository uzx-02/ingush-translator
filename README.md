<div align="center">

# Ingush Translator (`ingush-translator`)

### Open-Source English ↔ Ingush (*ГӀалгӀай мотт*) Neural Machine Translation

An iterative, open-source effort to build practical neural machine translation for a low-resource North Caucasian language.

[![Live Demo](https://img.shields.io/badge/Live_Demo-Hugging_Face_Space-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/spaces/UzeyirX/ingush-translator)
[![HF Model](https://img.shields.io/badge/Weights-v2_LoRA-blue?logo=huggingface&logoColor=white)](https://huggingface.co/UzeyirX/nllb-inh-ru-lora)
[![v2 Test ChrF++](https://img.shields.io/badge/v2_Test_ChrF++-28.40_(+8.93)-2ea44f)](results/v2_test_results.json)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-EE4C2C?logo=pytorch&logoColor=white)](requirements.txt)

[**Live Demo**](https://huggingface.co/spaces/UzeyirX/ingush-translator) · [**Model Weights**](https://huggingface.co/UzeyirX/nllb-inh-ru-lora) · [Benchmarks](#benchmark-results) · [Architecture](#architecture) · [Examples](#translation-examples) · [Quickstart](#quickstart) · [Roadmap](#roadmap)

</div>

---

## Overview

**Ingush** (*ГӀалгӀай мотт*, *Ghalghay mott*) is a Northeast Caucasian language spoken by roughly 350,000 to 400,000 people, primarily in the Republic of Ingushetia and diaspora communities, and is classified as **Vulnerable** by UNESCO. Despite its rich literary and oral tradition, there is almost no public English-Ingush parallel training data online. Standard multilingual models like `NLLB-200` also struggle with the Cyrillic **palochka (`Ӏ`, U+04C0)**, a phonemically critical letter that speakers frequently type using keyboard lookalikes (`I`, `l`, `1`, `|`).

`ingush-translator` is built as an evolving, checkpoint-driven project rather than a single fixed architecture. Each version tests new data sources, modeling strategies, and training optimizations against the same unseen holdout benchmark so improvements remain measurable and reproducible. **As of the current checkpoint (`v2`)**, the system uses a two-hop Russian pivot (`EN ↔ RU ↔ INH`), transfer learning from Chechen via LoRA, and filtered Wikipedia back-translation trained on free/low-cost GPUs.

<details>
<summary><b>More about the Ingush language and why it is challenging for NMT</b></summary>

- **Language Family:** Belongs to the **Nakh** branch of the Northeast Caucasian (Nakh-Daghestanian) family alongside Chechen and Batsbi. It is unrelated to Russian, English, or Arabic.
- **Script History:** Written historically in Arabic script (early 20th century), briefly standardized in Latin (late 1920s), and written in a modified Cyrillic alphabet since 1938.
- **Morphology & Grammar:** Features ergative morphology, eight grammatical cases, multiple noun classes (which trigger agreement changes on verbs), and a vigesimal (base-20) numeral system.
- **Orthographic Noise:** Because the palochka (`Ӏ`) is missing from most standard keyboards, real-world Ingush text online mixes `I`, `l`, `1`, and `|`, which fragments subword tokenizers unless normalized beforehand.

</details>

---

## Benchmark Results

All evaluations are run on a **500-sentence unseen holdout set** (`test.parquet`) built from public Russian-Ingush literary corpora ([`parchiev/ingush-russian`](https://huggingface.co/datasets/parchiev/ingush-russian) and [`lingtrain/ingush-russian`](https://huggingface.co/datasets/lingtrain/ingush-russian)), grouped strictly by source work to prevent author and style leakage across splits.

| Version | Training Data & Approach | `inh → ru` ChrF++ | `ru → inh` ChrF++ | **Avg ChrF++** | **Avg BLEU** | Gain vs. Baseline |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **v0 (Zero-Shot)** | `NM-development/nllb-ce-rus-v0` (~171k Chechen-Russian) | - | - | `19.47` | - | - |
| **v1 (Human LoRA)** | LoRA (`r=16, α=32`) on 5,741 deduplicated human pairs | - | - | `25.75` | - | `+6.28` |
| **v2 (Back-Translated)** | Human (2x) + 10,738 filtered Ingush Wiki BT (`ru→inh`) | **`28.66`** | **`28.14`** | **`28.40`** | **`5.77`** | **`+8.93`** |

<p align="center">
  <img src="docs/assets/benchmark_progression.png" alt="Translation performance across model iterations and v2 directional breakdown" width="95%">
</p>

<details>
<summary><b>Evaluation methodology, metrics, and holdout sources</b></summary>

- **Source Corpora:** Deduplicated literary sentence pairs sourced from [`parchiev/ingush-russian`](https://huggingface.co/datasets/parchiev/ingush-russian) (496 holdout sentences) and [`lingtrain/ingush-russian`](https://huggingface.co/datasets/lingtrain/ingush-russian) (4 holdout sentences).
- **Holdout Works (`test.parquet`, 500 sentences):** Grouped by source title prior to splitting so evaluation measures generalization to unseen texts rather than memorization of an author's style:
  - *The Tale of Igor's Campaign* (215)
  - *Mozart and Salieri* (155)
  - *The Captain's Daughter* (72)
  - *Gulliver among the Lilliputians (children's retelling)* (18)
  - *Rikki-Tikki-Tavi* (17)
  - *Mumu* (13)
  - *The Tales of Belkin: The Squire's Daughter* (6)
  - Unattributed `lingtrain` literary excerpts (4)
- **Primary Metric (`ChrF++`, `word_order=2`):** Computed with `sacrebleu`. Because Ingush and Russian are morphologically rich (noun classes, ergative alignment, and inflected case endings), character n-gram overlap combined with word order captures partial morphological accuracy more reliably than exact word matching.
- **Secondary Metric (`BLEU`):** Reported alongside `ChrF++` for standard cross-benchmark comparison, though strict token-level matching penalizes single-character suffix variations heavily on low-resource Nakh languages.

</details>

---

## Architecture

The `v2` translation pipeline bridges English and Ingush through a two-hop Russian pivot with automatic orthography normalization on the Ingush boundary.

```mermaid
flowchart LR
    EN["English Text"] <-->|"Hop 1: NLLB-200-distilled-600M"| RU["Russian Pivot"]
    RU <-->|"Hop 2: nllb-ce-rus-v0 + Ingush LoRA (1.3% params)"| NORM["Palochka Normalizer<br/>(I / l / 1 / | -> Ӏ)"]
    NORM <--> INH["Ingush Text<br/>(ГӀалгӀай мотт)"]
```

### Key Engineering Decisions

| Challenge | Approach (v2) |
| :--- | :--- |
| **No direct `EN ↔ INH` data** | Two-hop bridge: `NLLB-200` handles `EN ↔ RU`, and a dedicated adapter focuses entirely on `RU ↔ INH`. |
| **Palochka (`Ӏ`) blindness in NLLB** | Transferred from `nllb-ce-rus-v0` (a sister Nakh language with native `Ӏ` tokenizer support) paired with a regex/NFC normalizer. |
| **92% dataset duplication** | Audited public corpora (`parchiev`, `lingtrain`), stripped duplicates down to 5,741 unique pairs, and split by source work. |
| **Literary bias & Chechen bleed-through** | Back-translated 12,000 modern Ingush Wikipedia sentences with v1, filtered by length ratio to 10,738 pairs, and trained one-way (`ru_bt → inh`). |

<details>
<summary><b>Design rationale and alternatives considered</b></summary>

- **Two-Hop Pivot vs. Direct `EN ↔ INH` Training:** Direct training requires either large English-Ingush parallel corpora (which are not publicly available) or synthetic double-translated data that compounds alignment noise during training. Pivoting through Russian leverages `NLLB-200`'s strong `EN ↔ RU` coverage and isolates low-resource adaptation to `RU ↔ INH`. The trade-off is higher inference latency and potential error propagation across two decoding passes.
- **Chechen Transfer + LoRA vs. Vanilla NLLB or Full Fine-Tuning:** Adapting vanilla `NLLB-200` from scratch requires extending the SentencePiece vocabulary and far more parallel data to learn Nakh grammar and the palochka (`Ӏ`). Full fine-tuning of `nllb-ce-rus-v0` on ~5.7k pairs risks catastrophic forgetting of its Chechen-Russian representations. LoRA (`r=16, α=32`, ~1.3% trainable parameters) restricts updates to a low-rank subspace, preserving shared Nakh structure while keeping checkpoints lightweight and easy to iterate on.
- **Strict Deduplication & Work-Grouped Splits vs. Random Splits:** Random sentence-level splits on the raw public datasets leak near-duplicate pairs and author vocabulary across train and test sets, inflating benchmark scores. Grouping by source work reduces raw training volume but keeps evaluation honest.
- **One-Way Wikipedia Back-Translation vs. Bidirectional Synthetic Training:** Training synthetic pairs in both directions would teach the Russian decoder to imitate v1's rough synthetic Russian. Restricting Wikipedia pairs to `ru_bt → inh` (paired with 2x upsampled human pairs and `0.1` label smoothing) improves target-side Ingush fluency and modern vocabulary, with the known trade-off of leaving `inh → ru` modern-domain coverage weaker until future iterations.

</details>

Full implementation details: [Architecture Guide](docs/ARCHITECTURE.md) · [Experiment Log](docs/EXPERIMENTS.md)

---

## Translation Examples

Sample out-of-domain everyday sentences run through the `v2` pipeline (`EN → RU → INH` forward pass and `INH → RU → EN` round-trip check). Unlike the literary holdout benchmark, these test modern conversational phrasing and vocabulary.

| English Input | Ingush Output (v2) | Notes |
| :--- | :--- | :--- |
| Thank you very much for your help. | Дуккха а баркал хьона хьа гӀо дарна. | Exact round-trip match with natural phrasing |
| Please send me the document tomorrow morning. | Кханенна Ӏуйранна документ сога дӀадахьийта. | Modern vocabulary (`документ`) with accurate time and action |
| The weather in the mountains is cold today. | Лаьмнашка хьадувлаш хӀанз шийла да. | Native Ingush `да` (replaces v1's Chechen `ду`) |
| Where is the nearest hospital? | Мичахьа юххера больница? | Modern medical term (`больница`) learned in v2 |

<details>
<summary><b>Full 8-sentence round-trip audit and observed v2 limitation</b></summary>

<br>

| # | English | Russian Pivot | Ingush (v2) | Round-Trip Back to English |
| :-: | :--- | :--- | :--- | :--- |
| 1 | Hello, how are you doing today? | Здравствуйте, как дела сегодня? | Салом, мишта дар хьо тахана? | Hey, how did you feel today? |
| 2 | I am learning the Ingush language. | Я изучаю ингушский язык. | Аз гӀалгӀай мотт лоархӀаш ва. | I speak Dutch. |
| 3 | Where is the nearest hospital? | Где ближайшая больница? | Мичахьа юххера больница? | Where's the last one? |
| 4 | Please send me the document tomorrow morning. | Пожалуйста, отправьте мне документ завтра утром. | Кханенна Ӏуйранна документ сога дӀадахьийта. | He sent me a document yesterday morning. |
| 5 | Thank you very much for your help. | Большое спасибо за вашу помощь. | Дуккха а баркал хьона хьа гӀо дарна. | Thank you so much for your help. |
| 6 | The weather in the mountains is cold today. | Погода в горах холодная сегодня. | Лаьмнашка хьадувлаш хӀанз шийла да. | It's cold in the mountains. |
| 7 | My friend lives in a big city. | Мой друг живет в большом городе. | Са доттагӀа дукхагӀа йолча шахьара вахаш ва. | A friend of mine lives far away in the village. |
| 8 | Can we meet at five o'clock? | Мы можем встретиться в пять? | Вай пхеа сахьате воагӀаш хила мегаргда? | Can we drive for five hours? |

**Observed Limitation (Modern-Domain Asymmetry):** On modern conversational sentences, `EN → INH` performs noticeably better than `INH → EN` (see sentences #2 and #3 above). Because the 10,738 Wikipedia pairs were trained strictly in `ru_bt → inh` to avoid imitating noisy synthetic Russian, the reverse direction (`inh → ru`) still relies primarily on literary human pairs. Addressing this asymmetry with forward-translation and bilingual dictionary data is a primary target for `v3`.

</details>

---

## Quickstart

Requires **Python 3.10+**. Training and evaluation were run in Linux GPU environments (Kaggle/Colab); local inference uses standard PyTorch and runs on CPU by default or CUDA when an NVIDIA GPU is available. Distributed training (`scripts/train_lora_ddp.py`) requires Linux with NVIDIA CUDA GPUs.

### 1. Clone and Set Up a Virtual Environment

```bash
git clone https://github.com/uzx-02/ingush-translator.git
cd ingush-translator
python -m venv .venv
```

Activate the virtual environment before installing dependencies:

- **Linux / macOS:**
  ```bash
  source .venv/bin/activate
  ```
- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
  *(If PowerShell blocks script activation, run `.\.venv\Scripts\activate.bat` in Command Prompt instead.)*

Install the required packages:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

*(Note: `pip install -r requirements.txt` installs the default PyTorch build. For NVIDIA GPU acceleration on Windows or Linux, install the CUDA-matched PyTorch wheel from [pytorch.org](https://pytorch.org/get-started/locally/) if needed. Apple Silicon `mps` acceleration is not auto-selected by default and falls back to CPU unless configured manually.)*

### 2. Translate in Python

`TwoHopTranslator` runs on CPU by default when no GPU is present, uses a single CUDA GPU automatically when available, and can optionally distribute the two translation hops across two GPUs on multi-GPU machines.

```python
from src.ingush_translator import TwoHopTranslator

# Point adapter_path to a local LoRA directory or Hugging Face Hub repo ID
translator = TwoHopTranslator(adapter_path="path/to/nllb_inh_ru_lora_v2")

# English -> Ingush
ingush, ru_pivot = translator.en_to_inh("Thank you very much for your help.")
print(f"Ingush:  {ingush}")
print(f"Pivot:   {ru_pivot}")

# Ingush -> English (palochka lookalikes like 'I' or '1' are normalized automatically)
english, ru_pivot = translator.inh_to_en("Дуккха а баркал хьона хьа г1о дарна.")
print(f"English: {english}")
```

### 3. Launch the Web Demo

```bash
python app/gradio_demo.py --adapter path/to/nllb_inh_ru_lora_v2
```

---

## Systems Optimization

In the `v2` training setup (29,614 examples per epoch, `MAX_LEN=160`, effective batch size `32`, LoRA `r=16, α=32`), an initial single-T4 baseline ran at roughly **57 minutes per epoch**. A set of pipeline and distributed-training adjustments reduced observed epoch time to roughly **8.5 minutes** on a dual-T4 setup while keeping the underlying optimization hyperparameters unchanged.

| Adjustment | Role in the Pipeline |
| :--- | :--- |
| **Dual-GPU `DistributedDataParallel` (`torchrun`)** | Distributes batches across two GPUs and uses `model.no_sync()` during gradient accumulation steps to reduce inter-GPU communication overhead. |
| **Length-Bucketed Batching** | Groups sequences of similar lengths into the same batch to reduce wasted attention compute on `<pad>` tokens. |
| **Disabled Gradient Checkpointing** | Avoids activation recomputation overhead when per-GPU batch size (`8`) already fits comfortably within 16 GB VRAM. |
| **Upfront Pre-Tokenization** | Moves tokenization out of the training loop and feeds cached tensors via `num_workers=2` and `pin_memory=True`. |

<details>
<summary><b>Optimization trade-offs and hardware scope</b></summary>

- **Hardware Scope:** Timings above reflect a Kaggle 2x NVIDIA T4 environment (16 GB VRAM per GPU, FP16 mixed precision). Actual wall-clock speedups will vary depending on GPU architecture, PCIe bandwidth, sequence length distribution, and dataloader CPU availability.
- **Alternative Approaches Considered:**
  - *Single-GPU Larger Batch vs. DDP:* Increasing batch size on one T4 still leaves a second GPU idle and hits memory limits before matching dual-GPU throughput.
  - *Gradient Checkpointing vs. Memory Headroom:* Keeping checkpointing enabled is useful for longer sequence lengths (`>256`) or full fine-tuning, but with LoRA at `MAX_LEN=160` it traded compute speed for VRAM headroom that was not needed.
  - *On-the-Fly Tokenization vs. Pre-Tokenization:* Tokenizing per batch uses less host RAM and scales better to multi-million-sentence corpora, whereas upfront tokenization is simpler and faster at ~30k examples per epoch.

</details>

---

## Repository Structure

```text
ingush-translator/
├── app/
│   └── gradio_demo.py              # Interactive EN <-> INH web UI
├── configs/
│   ├── v1_human.yaml               # v1 hyperparameters (5.7k human pairs)
│   └── v2_backtrans.yaml           # v2 hyperparameters (human + 10.7k wiki BT)
├── docs/
│   ├── ARCHITECTURE.md             # Design rationale and training pipeline notes
│   ├── EXPERIMENTS.md              # Full v0 -> v1 -> v2 progression and error analysis
│   └── assets/
│       └── benchmark_progression.png
├── results/
│   ├── v2_test_results.json        # Official 500-sentence holdout metrics and samples
│   └── v2_train_history.json       # Epoch-by-epoch loss and Val ChrF++ log
├── scripts/
│   ├── train_lora_ddp.py           # Dual-GPU DDP training pipeline
│   ├── evaluate.py                 # Reproducible ChrF++ and BLEU benchmark
│   └── plot_benchmarks.py          # Generates benchmark figures
└── src/
    └── ingush_translator/
        ├── __init__.py
        ├── normalize.py            # Unicode NFC and Cyrillic palochka (Ӏ) repair
        └── pipeline.py             # TwoHopTranslator inference class
```

---

## Roadmap

This project develops iteratively. Future milestones below represent current priorities and may shift based on evaluation findings, new data availability, and community input.

| Phase | Status | Focus & Planned Direction |
| :--- | :---: | :--- |
| **v1: Baseline & Data Hygiene** | `Completed` | Audited public corpora (removing ~92% overlap), established a work-grouped 500-sentence holdout split, built the palochka (`Ӏ`) normalizer, and trained the initial Chechen-to-Ingush LoRA adapter (`25.75 ChrF++`). |
| **v2: Domain Expansion & DDP** | `Completed` | Added 10,738 filtered modern Ingush Wikipedia back-translations (`ru_bt → inh`), introduced label smoothing, and optimized dual-T4 DDP training to ~8.5 min/epoch (`28.40 ChrF++`). |
| **v3: Bidirectional Modern Coverage** | `Next` | Address modern-domain `INH → EN` asymmetry through filtered forward-translation, bilingual dictionary injection, and broader modern text coverage. |
| **Model Hosting & Live Demo** | `Planned` | Publish versioned LoRA weights on Hugging Face Hub for one-line loading and deploy a public web demo for easier testing and evaluation. |
| **Efficiency & Broader Access** | `Exploring` | Evaluate quantized inference (`int8` / `CTranslate2`) for lightweight local CPU usage, investigate expanding Hop 1 across additional NLLB-200 languages, and explore speech-to-text / text-to-speech integration. |

---

## Contributing

Contributions of all kinds are welcome, whether you are a **native Ingush speaker** or a **developer**. You do not need a programming background to help improve translation quality.

### For Native Ingush Speakers (No Coding Required)

Automated metrics like `ChrF++` and `BLEU` can track overall progress, but they cannot reliably catch unnatural phrasing, Chechen dialect bleed-through, or missing modern vocabulary. If you speak Ingush and test the translator, you can help directly by opening a [GitHub Issue](https://github.com/uzx-02/ingush-translator/issues) with any errors you spot.

A simple format like this is more than enough:

```text
Direction: English -> Ingush (or Ingush -> English)
Input:     Where is the nearest hospital?
Model:     Мичахьа юххера больница?
Preferred: [Your natural translation or correction]
Notes:     [Optional: e.g., unnatural word order, Chechen word used, spelling/palochka fix]
```

You can also open an issue to suggest everyday phrases, modern terms, or publicly available Ingush texts that should be considered in future versions.

### For Developers & NLP Practitioners

Pull requests and technical discussions are welcome across a few key areas:
- **Data & Linguistic Resources:** Open-licensed parallel corpora, bilingual dictionaries, or cleaning/normalization improvements for Ingush orthography.
- **Inference & Deployment:** Quantization (`int8` / `CTranslate2`), faster CPU decoding, CLI tooling, or improvements to the Gradio interface.
- **Evaluation & Reproducibility:** Better benchmark scripts, error analysis tools, or multi-domain test sets.

**Standard PR Workflow:**
1. Fork the repository and create a dedicated branch (`git checkout -b feat/short-description`).
2. Keep changes focused and verify that existing scripts and imports still run cleanly.
3. Do not commit raw datasets, `.parquet` files, or model checkpoints directly to Git (these are excluded via `.gitignore`).
4. For any new data sources, include a link to the original source and confirm that its license permits open research or redistribution.
5. Open a pull request describing what changed and why.

---

## Acknowledgments

This project builds on open-source models, datasets, and community-maintained resources:

- **Base Models:** Meta's [`facebook/nllb-200-distilled-600M`](https://huggingface.co/facebook/nllb-200-distilled-600M) for English-Russian translation and [`NM-development/nllb-ce-rus-v0`](https://huggingface.co/NM-development/nllb-ce-rus-v0) for Chechen-Russian transfer learning.
- **Parallel Corpora:** [`parchiev/ingush-russian`](https://huggingface.co/datasets/parchiev/ingush-russian) and [`lingtrain/ingush-russian`](https://huggingface.co/datasets/lingtrain/ingush-russian).
- **Monolingual Text:** Contributors to the [Ingush Wikipedia](https://inh.wikipedia.org/), which enabled modern-domain back-translation in `v2`.

## License

The code and documentation in this repository are released under the **Apache License 2.0** (see [LICENSE](LICENSE)). Upstream pretrained models and third-party datasets remain subject to their respective licenses.
