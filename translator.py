"""한국어 → 영어 번역 (Helsinki-NLP/opus-mt-ko-en, Apache-2.0).

transformers v5에서는 translation pipeline이 지원되지 않으므로
pipeline 대신 MarianMTModel / MarianTokenizer를 직접 사용한다.
"""
import re

import torch
from transformers import MarianMTModel, MarianTokenizer

MODEL_ID = "Helsinki-NLP/opus-mt-ko-en"


def split_sentences(text: str) -> list[str]:
    """일기 본문을 문장 단위로 나눈다 (마침표/물음표/느낌표/줄바꿈 기준)."""
    parts = re.split(r"(?<=[.!?。！？])\s+|\n+", text.strip())
    return [p.strip() for p in parts if p and p.strip()]


class Translator:
    def __init__(self, device: str = "cpu"):
        self.device = device
        self.tokenizer = MarianTokenizer.from_pretrained(MODEL_ID)
        self.model = MarianMTModel.from_pretrained(MODEL_ID).to(device).eval()

    def count_tokens(self, sentences: list[str]) -> int:
        return sum(len(self.tokenizer(s).input_ids) for s in sentences)

    @torch.inference_mode()
    def translate(self, sentences: list[str]) -> list[str]:
        if not sentences:
            return []
        batch = self.tokenizer(
            sentences, return_tensors="pt", padding=True, truncation=True, max_length=256
        ).to(self.device)
        out = self.model.generate(**batch, num_beams=4, max_new_tokens=256)
        return self.tokenizer.batch_decode(out, skip_special_tokens=True)
