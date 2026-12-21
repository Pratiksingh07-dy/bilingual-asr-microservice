from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from transformers import AutoModel
import onnx_asr
from app.config import settings


class DualConformerASR:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.hi_model = AutoModel.from_pretrained(
            "ai4bharat/indic-conformer-600m-multilingual",
            trust_remote_code=True,
        ).to(self.device)
        self.hi_model.eval()

        self.en_model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v2")

    def _decode_hindi(self, chunk: np.ndarray) -> str:
        wav = torch.from_numpy(chunk).float().unsqueeze(0).to(self.device)
        with torch.no_grad():
            text = self.hi_model(wav, "hi", "ctc")
        return str(text).strip()

    def _decode_english(self, chunk: np.ndarray) -> str:
        text = self.en_model.recognize(chunk, sample_rate=settings.sample_rate)
        return str(text).strip()

    def transcribe_chunks(self, chunks: list[np.ndarray]) -> dict[str, str]:
        hi_parts: list[str] = []
        en_parts: list[str] = []

        with ThreadPoolExecutor(max_workers=2) as pool:
            for chunk in chunks:
                fut_hi = pool.submit(self._decode_hindi, chunk)
                fut_en = pool.submit(self._decode_english, chunk)

                hi_text = fut_hi.result()
                en_text = fut_en.result()

                if hi_text:
                    hi_parts.append(hi_text)
                if en_text:
                    en_parts.append(en_text)

        return {
            "hi": " ".join(hi_parts),
            "en": " ".join(en_parts),
        }