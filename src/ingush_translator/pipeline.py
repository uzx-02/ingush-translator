from typing import Optional, Tuple
import torch
import transformers
from packaging.version import Version
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from peft import PeftModel

from .normalize import normalize_ingush

DEFAULT_EN_RU_MODEL = "facebook/nllb-200-distilled-600M"
DEFAULT_CE_RU_MODEL = "NM-development/nllb-ce-rus-v0"
TRUE_CE_ID = 270296
TRUE_RUS_ID = 256147


class TwoHopTranslator:
    """English <-> Ingush translator using NLLB-200 (EN<->RU) + LoRA-adapted NLLB (RU<->INH)."""

    def __init__(
        self,
        adapter_path: str,
        en_ru_model: str = DEFAULT_EN_RU_MODEL,
        ce_ru_model: str = DEFAULT_CE_RU_MODEL,
        device_hop1: Optional[str] = None,
        device_hop2: Optional[str] = None,
    ):
        if device_hop1 is None:
            device_hop1 = "cuda:0" if torch.cuda.is_available() else "cpu"
        if device_hop2 is None:
            if torch.cuda.device_count() > 1:
                device_hop2 = "cuda:1"
            else:
                device_hop2 = device_hop1

        self.dev1 = device_hop1
        self.dev2 = device_hop2

        dtype1 = torch.float16 if self.dev1.startswith("cuda") else torch.float32
        dtype2 = torch.float16 if self.dev2.startswith("cuda") else torch.float32
        dtype_key = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"

        # Hop 1: English <-> Russian
        self.en_tok = AutoTokenizer.from_pretrained(en_ru_model)
        self.en_model = (
            AutoModelForSeq2SeqLM.from_pretrained(en_ru_model, **{dtype_key: dtype1})
            .to(self.dev1)
            .eval()
        )

        # Hop 2: Russian <-> Ingush (Chechen base + Ingush LoRA)
        self.ce_tok = AutoTokenizer.from_pretrained(ce_ru_model)
        base_ce = AutoModelForSeq2SeqLM.from_pretrained(ce_ru_model, **{dtype_key: dtype2}).to(self.dev2)
        self.inh_model = PeftModel.from_pretrained(base_ce, adapter_path).to(self.dev2).eval()

    @torch.no_grad()
    def _hop1(self, text: str, src_lang: str, tgt_lang: str, num_beams: int = 4) -> str:
        self.en_tok.src_lang = src_lang
        inputs = self.en_tok(text, return_tensors="pt", truncation=True, max_length=256).to(self.dev1)
        tgt_id = self.en_tok.convert_tokens_to_ids(tgt_lang)
        out = self.en_model.generate(
            **inputs,
            forced_bos_token_id=tgt_id,
            max_new_tokens=160,
            num_beams=num_beams,
            no_repeat_ngram_size=3,
        )
        return self.en_tok.batch_decode(out, skip_special_tokens=True)[0].strip()

    @torch.no_grad()
    def _hop2(self, text: str, src_id: int, tgt_id: int, num_beams: int = 4) -> str:
        ids = (
            [src_id]
            + self.ce_tok.encode(text, add_special_tokens=False, truncation=True, max_length=158)
            + [self.ce_tok.eos_token_id]
        )
        inp = torch.tensor([ids], dtype=torch.long, device=self.dev2)
        mask = torch.ones_like(inp)
        out = self.inh_model.generate(
            input_ids=inp,
            attention_mask=mask,
            forced_bos_token_id=tgt_id,
            max_new_tokens=160,
            num_beams=num_beams,
            no_repeat_ngram_size=3,
            repetition_penalty=1.15,
        )
        return self.ce_tok.batch_decode(out[:, 2:], skip_special_tokens=True)[0].strip()

    def en_to_inh(self, text: str, num_beams: int = 4) -> Tuple[str, str]:
        """Translate English -> Ingush. Returns (ingush_text, russian_pivot)."""
        ru = self._hop1(text, "eng_Latn", "rus_Cyrl", num_beams=num_beams)
        inh = self._hop2(ru, TRUE_RUS_ID, TRUE_CE_ID, num_beams=num_beams)
        return inh, ru

    def inh_to_en(self, text: str, num_beams: int = 4) -> Tuple[str, str]:
        """Translate Ingush -> English. Returns (english_text, russian_pivot)."""
        ru = self._hop2(normalize_ingush(text), TRUE_CE_ID, TRUE_RUS_ID, num_beams=num_beams)
        en = self._hop1(ru, "rus_Cyrl", "eng_Latn", num_beams=num_beams)
        return en, ru