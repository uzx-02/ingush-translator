"""Interactive Gradio web demo for English <-> Ingush translation.

Usage:
    python app/gradio_demo.py --adapter path/to/nllb_inh_ru_lora_v2
    python app/gradio_demo.py --adapter path/to/nllb_inh_ru_lora_v2 --share
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Tuple

import gradio as gr

# Ensure local src/ package is importable when run directly from the repo root
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ingush_translator.pipeline import (
    DEFAULT_CE_RU_MODEL,
    DEFAULT_EN_RU_MODEL,
    TwoHopTranslator,
)

DIR_EN_TO_INH = "English -> Ingush"
DIR_INH_TO_EN = "Ingush -> English"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch the Gradio web UI for ingush-translator."
    )
    parser.add_argument(
        "--adapter",
        default=os.environ.get("INGUSH_ADAPTER_PATH"),
        required=os.environ.get("INGUSH_ADAPTER_PATH") is None,
        help="Path or Hugging Face repo ID for the Ingush LoRA adapter.",
    )
    parser.add_argument(
        "--en_ru_model",
        default=DEFAULT_EN_RU_MODEL,
        help=f"Hop 1 EN<->RU model (default: {DEFAULT_EN_RU_MODEL}).",
    )
    parser.add_argument(
        "--ce_ru_model",
        default=DEFAULT_CE_RU_MODEL,
        help=f"Hop 2 base RU<->Nakh model (default: {DEFAULT_CE_RU_MODEL}).",
    )
    parser.add_argument(
        "--server_name",
        default="127.0.0.1",
        help="Host interface to bind (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--server_port",
        type=int,
        default=7860,
        help="Port to serve on (default: 7860).",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="Create a public Gradio share link.",
    )
    return parser.parse_args()


def build_demo(translator: TwoHopTranslator) -> gr.Blocks:
    def translate(text: str, direction: str, num_beams: int) -> Tuple[str, str]:
        cleaned = (text or "").strip()
        if not cleaned:
            return "", ""

        beams = int(num_beams)
        if direction == DIR_EN_TO_INH:
            output, pivot = translator.en_to_inh(cleaned, num_beams=beams)
        else:
            output, pivot = translator.inh_to_en(cleaned, num_beams=beams)
        return output, pivot

    def swap_direction(
        direction: str, current_input: str, current_output: str
    ) -> Tuple[str, str, str, str]:
        new_direction = DIR_INH_TO_EN if direction == DIR_EN_TO_INH else DIR_EN_TO_INH
        new_input = current_output if current_output.strip() else current_input
        return new_direction, new_input, "", ""

    with gr.Blocks(title="Ingush Translator (EN <-> INH)") as demo:
        gr.Markdown(
            "# Ingush Translator (`EN <-> INH`)\n"
            "Two-hop neural machine translation (`EN <-> RU <-> INH`) powered by "
            "`NLLB-200` and a Chechen-to-Ingush LoRA adapter. "
            "Common palochka (`Ӏ`) keyboard substitutes (`I`, `l`, `1`, `|`) are "
            "normalized automatically on Ingush input."
        )

        with gr.Row():
            direction = gr.Radio(
                choices=[DIR_EN_TO_INH, DIR_INH_TO_EN],
                value=DIR_EN_TO_INH,
                label="Direction",
            )
            num_beams = gr.Slider(
                minimum=1,
                maximum=8,
                step=1,
                value=4,
                label="Beam Size (num_beams)",
                info="Higher values can improve fluency but run slower on CPU.",
            )

        with gr.Row():
            input_box = gr.Textbox(
                lines=4,
                label="Input Text",
                placeholder="Enter English or Ingush text...",
            )
            output_box = gr.Textbox(
                lines=4,
                label="Translation",
                interactive=False,
            )

        pivot_box = gr.Textbox(
            lines=2,
            label="Intermediate Russian Pivot (Hop 1 / Hop 2)",
            interactive=False,
        )

        with gr.Row():
            translate_btn = gr.Button("Translate", variant="primary")
            swap_btn = gr.Button("Swap Direction")
            clear_btn = gr.Button("Clear")

        gr.Examples(
            examples=[
                ["Hello, how are you doing today?", DIR_EN_TO_INH, 4],
                ["Thank you very much for your help.", DIR_EN_TO_INH, 4],
                ["The weather in the mountains is cold today.", DIR_EN_TO_INH, 4],
                ["Дуккха а баркал хьона хьа гӀо дарна.", DIR_INH_TO_EN, 4],
                ["Лаьмнашка хьадувлаш хӀанз шийла да.", DIR_INH_TO_EN, 4],
            ],
            inputs=[input_box, direction, num_beams],
            label="Sample Sentences",
        )

        translate_btn.click(
            fn=translate,
            inputs=[input_box, direction, num_beams],
            outputs=[output_box, pivot_box],
        )
        input_box.submit(
            fn=translate,
            inputs=[input_box, direction, num_beams],
            outputs=[output_box, pivot_box],
        )
        swap_btn.click(
            fn=swap_direction,
            inputs=[direction, input_box, output_box],
            outputs=[direction, input_box, output_box, pivot_box],
        )
        clear_btn.click(
            fn=lambda: ("", "", ""),
            inputs=None,
            outputs=[input_box, output_box, pivot_box],
        )

    return demo


def main() -> None:
    args = parse_args()
    print(f"Loading TwoHopTranslator with adapter: {args.adapter}")
    translator = TwoHopTranslator(
        adapter_path=args.adapter,
        en_ru_model=args.en_ru_model,
        ce_ru_model=args.ce_ru_model,
    )
    demo = build_demo(translator)
    demo.launch(
        server_name=args.server_name,
        server_port=args.server_port,
        share=args.share,
    )


if __name__ == "__main__":
    main()