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
        chunk = np.ascontiguousarray(chunk, dtype=np.float32)
        wav = torch.from_numpy(chunk).float().unsqueeze(0).to(self.device)
        with torch.no_grad():
            text = self.hi_model(wav, "hi", "ctc")
        return str(text).strip()

    def _decode_english(self, chunk: np.ndarray) -> str:
        chunk = np.ascontiguousarray(chunk, dtype=np.float32)
        try:
            text = self.en_model.recognize(chunk, sample_rate=settings.sample_rate)
        except TypeError:
            text = self.en_model.recognize(chunk)
        return str(text).strip()

    def transcribe_chunks(self, chunks: list[np.ndarray]) -> dict[str, str]:
        hi_parts: list[str] = []
        en_parts: list[str] = []

        with ThreadPoolExecutor(max_workers=2) as pool:
            for idx, chunk in enumerate(chunks):
                fut_hi = pool.submit(self._decode_hindi, chunk)
                fut_en = pool.submit(self._decode_english, chunk)

                try:
                    hi_text = fut_hi.result()
                except Exception as e:
                    print(f"[ASR][HI] Error on chunk {idx}: {e}")
                    raise

                try:
                    en_text = fut_en.result()
                except Exception as e:
                    print(f"[ASR][EN] Error on chunk {idx}: {e}")
                    raise

                print(f"[ASR] Chunk {idx} | HI: {hi_text!r} | EN: {en_text!r}")

                if hi_text:
                    hi_parts.append(hi_text)
                if en_text:
                    en_parts.append(en_text)

        return {
            "hi": " ".join(hi_parts),
            "en": " ".join(en_parts),
        }