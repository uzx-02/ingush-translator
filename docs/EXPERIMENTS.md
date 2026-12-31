# Experiment Log

This document records the iterative training runs, evaluation benchmarks, and error analysis for `ingush-translator`. Checkpoints within each benchmark series are evaluated on a shared unseen holdout set so architectural and data changes remain directly comparable; if new or expanded evaluation sets are introduced in future iterations, prior checkpoints will be re-evaluated to preserve fair comparison.

---

## 1. Evaluation Protocol & Benchmark Summary

### Fixed Holdout Benchmark
All reported test scores are measured on a **500-sentence unseen holdout set** (`test.parquet`) constructed from deduplicated public Russian-Ingush literary corpora (`parchiev/ingush-russian`: 496 sentences; `lingtrain/ingush-russian`: 4 sentences). Sentences are grouped strictly by `work_title` prior to splitting so no text from any holdout work appears in training or validation.

### Scoring Configuration
Metrics are computed with `sacrebleu` via `scripts/evaluate.py` using raw detokenized text:
- **Primary metric (`ChrF++`):** `char_order=6`, `word_order=2`, `beta=2.0`, case-sensitive.
- **Secondary metric (`BLEU`):** Standard `sacrebleu` corpus BLEU (`13a` tokenization, case-sensitive).

### Progression Table (Unseen Test Set)

| Version | Training Data & Key Change | Val Avg ChrF++ | Test `inh -> ru` ChrF++ | Test `ru -> inh` ChrF++ | **Test Avg ChrF++** | Test `inh -> ru` BLEU | Test `ru -> inh` BLEU | **Test Avg BLEU** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **v0 (Zero-Shot)** | `NM-development/nllb-ce-rus-v0` (~171k Chechen-Russian) | - | - | - | `19.47` | - | - | - |
| **v1 (Human LoRA)** | LoRA (`r=16, alpha=32`) on 5,741 deduplicated human pairs | - | - | - | `25.75` | - | - | - |
| **v2 (Wiki BT)** | Human (2x) + 10,738 filtered Wiki BT (`ru_bt -> inh`), label smoothing `0.1`, DDP | `30.37` | `28.66` | `28.14` | **`28.40`** | `6.96` | `4.58` | **`5.77`** |

Raw metric outputs and per-epoch training logs for `v2` are archived in [`results/v2_test_results.json`](../results/v2_test_results.json) and [`results/v2_train_history.json`](../results/v2_train_history.json).

<details>
<summary><b>Holdout composition and metric interpretation notes</b></summary>

- **Holdout Works (`test.parquet`, 500 sentences):**
  - *The Tale of Igor's Campaign* (215)
  - *Mozart and Salieri* (155)
  - *The Captain's Daughter* (72)
  - *Gulliver among the Lilliputians (children's retelling)* (18)
  - *Rikki-Tikki-Tavi* (17)
  - *Mumu* (13)
  - *The Tales of Belkin: The Squire's Daughter* (6)
  - Unattributed `lingtrain` literary excerpts (4)
- **Validation vs. Test Gap (`30.37` vs. `28.40` in `v2`):** A ~2.0 ChrF++ drop from validation to the unseen test set is expected under work-grouped splitting, since *The Tale of Igor's Campaign* and *Mozart and Salieri* account for 74% of the holdout set and contain archaic/poetic vocabulary that differs substantially from standard prose.
- **Interpreting `ChrF++` vs. `BLEU`:** Both metrics are tracked together because `ChrF++` captures partial morphological agreement on inflected Nakh and Russian words, while `BLEU` flags exact lexical divergence and severe phrasing drift.

</details>

---

## 2. Checkpoint Breakdown

### v0: Zero-Shot Chechen Transfer Baseline
- **Hypothesis:** Because Chechen and Ingush share Nakh grammar, core vocabulary, and Cyrillic palochka (`Ӏ`) orthography, `NM-development/nllb-ce-rus-v0` should provide a non-trivial zero-shot starting point for Ingush without any Ingush training data.
- **Setup:** Evaluated `nllb-ce-rus-v0` directly on `test.parquet` using explicit language token IDs (`256147` for Russian, `270296` for the Nakh tag) and `normalize_ingush()` preprocessing.
- **Result:** **`19.47` Avg ChrF++**.
- **Takeaway:** Confirmed strong cross-Nakh transferability out of the box, establishing the floor for all subsequent fine-tuning runs. Outputs exhibited heavy Chechen lexical and morphological forms (`ву`/`ду`/`муха`) as expected.

### v1: Human-Only LoRA Adaptation
- **Hypothesis:** Fine-tuning a lightweight LoRA adapter (`r=16, alpha=32`) on strictly deduplicated Russian-Ingush human pairs will shift the model from Chechen to Ingush morphology without overwriting the base model's broader Nakh-Russian alignment.
- **Setup:** Trained bidirectionally (`inh <-> ru`) on 5,741 deduplicated human pairs (full hyperparameters in [`configs/v1_human.yaml`](../configs/v1_human.yaml)).
- **Result:** **`25.75` Avg ChrF++** (`+6.28` over `v0`).
- **Takeaway:** Demonstrated a substantial jump from a small, clean human corpus. However, qualitative spot-checks on everyday modern sentences still revealed literary bias, missing contemporary vocabulary (e.g., *hospital*, *document*), and occasional Chechen bleed-through.

### v2: Filtered Wikipedia Back-Translation + DDP Optimization
- **Hypothesis:** Augmenting 2x upsampled human pairs with filtered modern Ingush Wikipedia back-translations trained one-way (`ru_bt -> inh`) will improve both unseen benchmark generalization and modern-domain Ingush fluency, while label smoothing (`0.1`) regularizes against synthetic source noise.
- **Setup:**
  - 12,000 Ingush Wikipedia sentences back-translated via `v1` (`inh -> ru`), then filtered (`>= 4` words, `0.45 <= len(ru)/len(inh) <= 2.2`) to **10,738 synthetic pairs**.
  - Combined with 2x upsampled bidirectional human pairs (**29,614 examples/epoch**, `MAX_LEN=160`, effective batch size `32`, LoRA `r=16, alpha=32`, label smoothing `0.1`; see [`configs/v2_backtrans.yaml`](../configs/v2_backtrans.yaml)).
  - Trained on 2x NVIDIA T4 GPUs via `scripts/train_lora_ddp.py` (~8.5 min/epoch vs. ~57 min/epoch on the initial single-T4 baseline).
- **Result:** **`28.40` Avg ChrF++** (`+2.65` over `v1`, `+8.93` over `v0`) and **`5.77` Avg BLEU** (`inh -> ru`: `28.66` ChrF++ / `6.96` BLEU; `ru -> inh`: `28.14` ChrF++ / `4.58` BLEU).
- **Takeaway:** Confirmed that one-way modern back-translation improves unseen literary generalization as well as everyday `EN -> INH` output quality. On the literary holdout, both directions remain balanced (`28.66` vs. `28.14`), while qualitative testing on modern sentences exposed a clear directional asymmetry (documented in Section 3).

---

## 3. Qualitative Audit & Error Analysis (`v2`)

Because the 500-sentence holdout benchmark consists entirely of literary works, automated scores alone do not show how the pipeline behaves on everyday modern phrasing. To evaluate out-of-domain generalization, `v2` was tested on an 8-sentence modern conversational suite in full round-trip mode (`EN -> RU -> INH -> RU -> EN`).

### Full Round-Trip Probe (`v2`)

| # | English Input | Russian Pivot (Hop 1) | Ingush Output (`v2`) | Round-Trip Back to English |
| :-: | :--- | :--- | :--- | :--- |
| 1 | Hello, how are you doing today? | Здравствуйте, как дела сегодня? | Салом, мишта дар хьо тахана? | Hey, how did you feel today? |
| 2 | I am learning the Ingush language. | Я изучаю ингушский язык. | Аз гӀалгӀай мотт лоархӀаш ва. | I speak Dutch. |
| 3 | Where is the nearest hospital? | Где ближайшая больница? | Мичахьа юххера больница? | Where's the last one? |
| 4 | Please send me the document tomorrow morning. | Пожалуйста, отправьте мне документ завтра утром. | Кханенна Ӏуйранна документ сога дӀадахьийта. | He sent me a document yesterday morning. |
| 5 | Thank you very much for your help. | Большое спасибо за вашу помощь. | Дуккха а баркал хьона хьа гӀо дарна. | Thank you so much for your help. |
| 6 | The weather in the mountains is cold today. | Погода в горах холодная сегодня. | Лаьмнашка хьадувлаш хӀанз шийла да. | It's cold in the mountains. |
| 7 | My friend lives in a big city. | Мой друг живет в большом городе. | Са доттагӀа дукхагӀа йолча шахьара вахаш ва. | A friend of mine lives far away in the village. |
| 8 | Can we meet at five o'clock? | Мы можем встретиться в пять? | Вай пхеа сахьате воагӀаш хила мегаргда? | Can we drive for five hours? |

### Key Findings from the Audit

1. **Reduced Chechen Morphological Bleed-Through (`EN -> INH`):** Compared to `v0` and `v1`, `v2` shifted consistently from Chechen auxiliary and interrogative forms (`ву`, `ду`, `муха`) to native Ingush equivalents (`ва`, `да`, `мишта`).
2. **Unlocked Modern Vocabulary (`EN -> INH`):** Contemporary nouns absent or rare in the literary corpus (such as `документ`, `больница`, and `гӀалгӀай мотт`) appeared accurately in forward translations.
3. **Modern-Domain Directional Asymmetry (`INH -> EN`):** While `inh -> ru` (`28.66`) and `ru -> inh` (`28.14`) are balanced on the literary holdout, modern-domain reverse translation lags noticeably behind forward translation. Sentences #2 (`гӀалгӀай мотт` -> *"Dutch"*) and #3 (`больница` dropped -> *"Where's the last one?"*) show the reverse decoder failing to map modern Ingush phrases back to accurate Russian.

<details>
<summary><b>Error taxonomy and root-cause breakdown</b></summary>

- **Asymmetric Training Signal (Primary Cause of `INH -> EN` Drift):** The 10,738 Wikipedia pairs were trained strictly in `ru_bt -> inh` to protect the Russian decoder from imitating noisy synthetic Russian. Consequently, the `inh -> ru` direction only saw ~5.7k literary pairs (upsampled 2x), leaving its Russian lexical mapping under-trained on modern entities and everyday phrasing.
- **Temporal & Imperative Drift on Reverse Pass:** In sentence #4 (*"Please send me... tomorrow morning"* -> *"He sent me... yesterday morning"*), the Ingush forward output preserved the intended future time (`кханенна Ӏуйранна`) and request structure, while the reverse pass confused tense and imperative mood.
- **Idiomatic & Temporal Expressions:** Sentence #8 (*"meet at five o'clock"* -> *"drive for five hours"*) shows lexical confusion on time expressions (`пхеа сахьате`) combined with a motion verb stem (`воагӀаш`), highlighting the gap between literary narrative prose and conversational scheduling phrases.
- **Two-Hop Compounding:** Minor phrasing shifts in Hop 1 (`EN -> RU`) are generally small (all 8 Russian pivots above were faithful), confirming that current semantic errors originate overwhelmingly in Hop 2 (`RU <-> INH`) rather than Hop 1.

</details>

---

## 4. Future Experimental Directions (`v3+`)

Upcoming experiments will continue to track progress on the current 500-sentence literary holdout (`test.parquet`) for longitudinal continuity, while remaining open to expanding or versioning the evaluation suite (such as adding a dedicated modern-domain or multi-domain holdout) as more data becomes available. Whenever a benchmark split is updated or added, relevant prior checkpoints will be re-scored on the new set. Directions below represent testable hypotheses rather than fixed commitments:

| Hypothesis / Direction | Target Bottleneck | Planned Evaluation Signal |
| :--- | :--- | :--- |
| **Filtered Forward-Translation (`ru -> inh_ft`)** | Modern-domain `inh -> ru` asymmetry observed in `v2` | Reverse-direction (`inh -> ru`) ChrF++ on holdout plus modern round-trip accuracy |
| **Bilingual Dictionary & Phrase Injection** | Lexical gaps on modern nouns, verbs, and everyday expressions (e.g., `больница`, time expressions) | Reduced lexical drop/substitution errors on conversational probes without hurting literary `ChrF++` |
| **Semantic Filtering for Synthetic Pairs** | Fluent mistranslations missed by length-ratio heuristics | Compare length-ratio filtering vs. embedding-similarity filtering (e.g., LaBSE) on downstream `ChrF++` |
| **Adapter Rank & Capacity Sweeps** | Potential underfitting as combined human + synthetic data scales | Compare `r=16` vs. `r=32` and expanded target modules on validation/test curves |
| **Quantized Inference (`int8` / `CTranslate2`)** | Local CPU latency across two 600M-parameter hops | Tokens/second and RAM footprint vs. `ChrF++` delta against FP32/FP16 baselines |