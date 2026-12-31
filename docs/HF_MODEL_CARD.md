---
base_model: NM-development/nllb-ce-rus-v0
library_name: peft
pipeline_tag: translation
language:
  - inh
  - ru
license: cc-by-nc-4.0
metrics:
  - chrf
  - bleu
tags:
  - nllb
  - lora
  - ingush
  - russian
  - nakh
  - low-resource
  - translation
---

# NLLB Ingush <-> Russian LoRA Adapter (`v2`)

Bidirectional **Russian (`rus_Cyrl`) ↔ Ingush (`inh_Cyrl`)** LoRA adapter fine-tuned on top of [`NM-development/nllb-ce-rus-v0`](https://huggingface.co/NM-development/nllb-ce-rus-v0) (a Chechen-adapted NLLB-200-distilled-600M checkpoint).

This adapter powers **Hop 2** of the open-source two-hop English ↔ Ingush translation pipeline in [uzx-02/ingush-translator](https://github.com/uzx-02/ingush-translator).

## Evaluation Results (`v2`)

Evaluated on a fixed 500-sentence literary holdout benchmark using `sacrebleu` (`ChrF++` with `word_order=2` and `BLEU`, beam size `4`):

| Direction | ChrF++ | BLEU |
| :--- | :---: | :---: |
| **Ingush → Russian (`inh → ru`)** | **28.66** | **6.96** |
| **Russian → Ingush (`ru → inh`)** | **28.14** | **4.58** |
| **Average** | **28.40** | **5.77** |

## Training Summary (`v2`)

- **Base model:** `NM-development/nllb-ce-rus-v0`
- **Adapter:** LoRA (`r=16`, `alpha=32`, `dropout=0.05`) on `q_proj, k_proj, v_proj, out_proj, fc1, fc2`
- **Data:** 5,741 human parallel pairs (bidirectional, 2× upsampled) + 10,738 filtered Wikipedia back-translations (`ru_bt → inh` only) = 29,614 examples/epoch
- **Optimization:** 4 epochs, 2× NVIDIA T4 (DDP), effective batch size 32, AdamW (`lr=3e-4`), cosine schedule with 6% warmup, label smoothing `0.1`
- **Orthography:** All Ingush text normalized to Unicode NFC with canonical Cyrillic palochka (`Ӏ`, U+04C0)

## Usage

### With `ingush-translator` (Recommended)

```bash
git clone https://github.com/uzx-02/ingush-translator.git
cd ingush-translator
pip install -r requirements.txt
python app/gradio_demo.py --adapter UzeyirX/nllb-inh-ru-lora