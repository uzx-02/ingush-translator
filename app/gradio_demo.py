try:
    import spaces  # Must be imported before torch on Hugging Face ZeroGPU Spaces

    IS_ZEROGPU = True
    gpu_decorator = spaces.GPU(duration=20)
except ImportError:
    IS_ZEROGPU = False

    def gpu_decorator(fn):
        return fn


import argparse
import os
import re
import threading
import time
import unicodedata
from collections import OrderedDict

import gradio as gr
import torch
from peft import PeftModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

EN_RU_MODEL = "facebook/nllb-200-distilled-600M"
CE_RU_MODEL = "NM-development/nllb-ce-rus-v0"
CE_RU_REVISION = "bf4029c9eef29d7bfa2a79abeb9e35c2d62f253b"
DEFAULT_ADAPTER_ID = "UzeyirX/nllb-inh-ru-lora"
DEFAULT_ADAPTER_REVISION = "v2"

TRUE_CE_ID = 270296
TRUE_RUS_ID = 256147

# Security & resource limits
MAX_CHARS = 1000         # Safely within NLLB-200's 512-token window
MAX_TOKENS = 256         # Hard encoder token cap for both hops
MAX_REQUESTS = 20        # Max requests per IP per window
WINDOW_SECONDS = 60      # Rolling rate-limit window
MAX_TRACKED_IPS = 5000   # Prevents memory exhaustion via IP rotation

VALID_DIRECTIONS = (
    "English → Ingush",
    "Ingush → English",
    "Russian → Ingush",
    "Ingush → Russian",
)

PALOCHKA_RE = re.compile(r"(?<=[А-Яа-яЁё])[Il1ӏІ\|]|[Il1ӏІ\|](?=[А-Яа-яЁё])")
CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

_ip_hits: OrderedDict[str, list[float]] = OrderedDict()
_rate_lock = threading.Lock()


def sanitize_text(text: str) -> str:
    if not isinstance(text, str):
        raise gr.Error("Invalid input type.")
    return CONTROL_CHARS_RE.sub("", text).strip()


def normalize_ingush(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = PALOCHKA_RE.sub("Ӏ", text)
    return re.sub(r"\s+", " ", text).strip()


def check_rate_limit(request: gr.Request | None) -> None:
    forwarded = request.headers.get("x-forwarded-for", "") if request else ""
    ip = forwarded.split(",")[0].strip() or (
        request.client.host if request and request.client else "unknown"
    )
    now = time.monotonic()
    with _rate_lock:
        recent = [t for t in _ip_hits.get(ip, []) if now - t < WINDOW_SECONDS]
        if len(recent) >= MAX_REQUESTS:
            raise gr.Error(
                f"Rate limit reached ({MAX_REQUESTS} requests/min). Please wait a moment."
            )
        recent.append(now)
        _ip_hits[ip] = recent
        _ip_hits.move_to_end(ip)
        while len(_ip_hits) > MAX_TRACKED_IPS:
            _ip_hits.popitem(last=False)


def load_models(adapter_path: str, adapter_revision: str | None):
    if IS_ZEROGPU:
        # Keep everything on CPU at startup; ZeroGPU attaches CUDA inside @spaces.GPU
        startup_device = "cpu"
        runtime_device = "cuda"
        dtype = torch.float16
    elif torch.cuda.is_available():
        startup_device = "cuda"
        runtime_device = "cuda"
        dtype = torch.float16
    else:
        startup_device = "cpu"
        runtime_device = "cpu"
        dtype = torch.float32

    en_tok_en = AutoTokenizer.from_pretrained(
        EN_RU_MODEL, src_lang="eng_Latn", trust_remote_code=False
    )
    en_tok_ru = AutoTokenizer.from_pretrained(
        EN_RU_MODEL, src_lang="rus_Cyrl", trust_remote_code=False
    )
    en_model = (
        AutoModelForSeq2SeqLM.from_pretrained(
            EN_RU_MODEL,
            torch_dtype=dtype,
            use_safetensors=True,
            trust_remote_code=False,
        )
        .to(startup_device)
        .eval()
    )

    ce_tok = AutoTokenizer.from_pretrained(
        CE_RU_MODEL, revision=CE_RU_REVISION, trust_remote_code=False
    )
    base_ce = AutoModelForSeq2SeqLM.from_pretrained(
        CE_RU_MODEL,
        revision=CE_RU_REVISION,
        use_safetensors=True,
        trust_remote_code=False,
    )

    peft_kwargs = {"torch_device": "cpu"}
    # Only pass revision when loading from Hugging Face Hub, not a local folder
    if adapter_revision and not os.path.isdir(adapter_path):
        peft_kwargs["revision"] = adapter_revision

    inh_model = (
        PeftModel.from_pretrained(base_ce, adapter_path, **peft_kwargs)
        .merge_and_unload()
        .to(device=startup_device, dtype=dtype)
        .eval()
    )

    return en_tok_en, en_tok_ru, en_model, ce_tok, inh_model, runtime_device


def build_demo(adapter_path: str, adapter_revision: str | None) -> gr.Blocks:
    en_tok_en, en_tok_ru, en_model, ce_tok, inh_model, runtime_device = load_models(
        adapter_path, adapter_revision
    )

    def hop1_translate(text: str, direction: str) -> str:
        if direction == "en_to_ru":
            tok, tgt_lang = en_tok_en, "rus_Cyrl"
        else:
            tok, tgt_lang = en_tok_ru, "eng_Latn"

        inputs = tok(
            text, return_tensors="pt", truncation=True, max_length=MAX_TOKENS
        ).to(runtime_device)
        forced_bos = tok.convert_tokens_to_ids(tgt_lang)
        with torch.no_grad():
            out = en_model.generate(
                **inputs,
                forced_bos_token_id=forced_bos,
                max_length=None,
                max_new_tokens=200,
                num_beams=4,
            )
        return tok.batch_decode(out, skip_special_tokens=True)[0]

    def hop2_translate(text: str, src_id: int, tgt_id: int) -> str:
        token_ids = ce_tok.encode(text, add_special_tokens=False)[: MAX_TOKENS - 2]
        ids = [src_id] + token_ids + [ce_tok.eos_token_id]
        inp = torch.tensor([ids], device=runtime_device)
        with torch.no_grad():
            out = inh_model.generate(
                input_ids=inp,
                forced_bos_token_id=tgt_id,
                max_length=None,
                max_new_tokens=160,
                num_beams=4,
                no_repeat_ngram_size=3,
                repetition_penalty=1.15,
            )
        return ce_tok.batch_decode(out[:, 2:], skip_special_tokens=True)[0]

    @gpu_decorator
    def run_translation(text: str, direction: str):
        if IS_ZEROGPU:
            if en_model.device.type != "cuda":
                en_model.to("cuda")
            if inh_model.device.type != "cuda":
                inh_model.to("cuda")

        if direction == "English → Ingush":
            pivot = hop1_translate(text, "en_to_ru")
            result = hop2_translate(pivot, TRUE_RUS_ID, TRUE_CE_ID)
            return result, pivot

        if direction == "Ingush → English":
            clean = normalize_ingush(text)
            pivot = hop2_translate(clean, TRUE_CE_ID, TRUE_RUS_ID)
            result = hop1_translate(pivot, "ru_to_en")
            return result, pivot

        if direction == "Russian → Ingush":
            result = hop2_translate(text, TRUE_RUS_ID, TRUE_CE_ID)
            return result, "— (direct Hop 2)"

        clean = normalize_ingush(text)
        result = hop2_translate(clean, TRUE_CE_ID, TRUE_RUS_ID)
        return result, "— (direct Hop 2)"

    def translate(text: str, direction: str, request: gr.Request):
        if direction not in VALID_DIRECTIONS:
            raise gr.Error("Invalid translation direction.")

        clean_input = sanitize_text(text)
        if not clean_input:
            return "", ""

        if len(clean_input) > MAX_CHARS:
            raise gr.Error(
                f"Input is too long ({len(clean_input)} chars). Maximum is {MAX_CHARS} characters."
            )

        check_rate_limit(request)
        return run_translation(clean_input, direction)

    with gr.Blocks(title="Ingush Translator (v2)") as demo:
        gr.Markdown(
            "# 🌐 Ingush Translator (`v2`)\n"
            "Two-hop **English ↔ Ingush** (and direct **Russian ↔ Ingush**) neural translation "
            "powered by NLLB-200 and [`UzeyirX/nllb-inh-ru-lora`](https://huggingface.co/UzeyirX/nllb-inh-ru-lora).\n\n"
            f"*Limit: up to {MAX_CHARS} characters per request, {MAX_REQUESTS} requests/minute.*"
        )

        direction = gr.Dropdown(
            choices=list(VALID_DIRECTIONS),
            value="English → Ingush",
            label="Direction",
        )

        with gr.Row():
            input_box = gr.Textbox(
                lines=4,
                label=f"Input Text (max {MAX_CHARS} chars)",
                placeholder="Type text to translate...",
            )
            output_box = gr.Textbox(lines=4, label="Translation", interactive=False)

        pivot_box = gr.Textbox(
            lines=2, label="Russian Pivot (Intermediate)", interactive=False
        )
        btn = gr.Button("Translate", variant="primary")

        btn.click(
            fn=translate,
            inputs=[input_box, direction],
            outputs=[output_box, pivot_box],
            api_name=False,
        )

    demo.queue(max_size=20, default_concurrency_limit=2)
    return demo


def parse_args():
    parser = argparse.ArgumentParser(description="Launch the Ingush Translator Gradio demo.")
    parser.add_argument(
        "--adapter",
        default=os.getenv("ADAPTER_PATH", DEFAULT_ADAPTER_ID),
        help="Hugging Face Hub repo ID or local path to the LoRA adapter.",
    )
    parser.add_argument(
        "--revision",
        default=os.getenv("ADAPTER_REVISION", DEFAULT_ADAPTER_REVISION),
        help="Git tag/commit revision when loading the adapter from Hugging Face Hub.",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="Create a public Gradio share link (useful on Kaggle/Colab).",
    )
    parser.add_argument(
        "--host",
        default="0.0.0.0" if IS_ZEROGPU else "127.0.0.1",
        help="Server bind address.",
    )
    parser.add_argument("--port", type=int, default=7860, help="Server port.")
    return parser.parse_args()


def main():
    args = parse_args()
    demo = build_demo(args.adapter, args.revision)
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()