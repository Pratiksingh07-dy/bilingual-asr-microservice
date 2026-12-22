import httpx
from app.config import settings

SYSTEM_PROMPT = (
    "You are a bilingual English-Hindi (code-mixed) ASR post-processor. "
    "You receive two raw transcripts of the same audio: one from a Hindi ASR model (HI) "
    "and one from an English ASR model (EN). Merge them accurately into ONE clean transcript: "
    "keep English words in English, keep Hindi words cleanly written without translating, "
    "restore punctuation, and apply Inverse Text Normalization (e.g., 'five hundred rupees' -> '₹500', "
    "'twenty twenty six' -> '2026'). Return ONLY the final merged transcript."
)


class SLMRefiner:
    def __init__(self):
        self.backend = settings.slm_backend.lower()
        self.llm = None
        print(f"[SLM] Initialized with backend={self.backend!r}")

        if self.backend == "gguf":
            from llama_cpp import Llama

            self.llm = Llama(
                model_path=settings.gguf_model_path,
                n_ctx=2048,
                n_threads=4,
                verbose=False,
            )

    def _build_user_prompt(self, hi_text: str, en_text: str) -> str:
        return f"HI: {hi_text}\nEN: {en_text}\n\nMerged transcript:"

    async def refine(self, hi_text: str, en_text: str) -> str:
        if not hi_text and not en_text:
            return ""

        if self.backend == "passthrough":
            return en_text or hi_text

        user_msg = self._build_user_prompt(hi_text, en_text)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]

        if self.backend == "vllm":
            try:
                async with httpx.AsyncClient(timeout=30.0) as client:
                    resp = await client.post(
                        f"{settings.vllm_base_url}/chat/completions",
                        json={
                            "model": settings.vllm_model_name,
                            "messages": messages,
                            "temperature": 0.0,
                            "max_tokens": 256,
                        },
                    )
                    resp.raise_for_status()
                    return resp.json()["choices"][0]["message"]["content"].strip()
            except Exception as e:
                print(f"[SLM][vLLM] Error ({settings.vllm_base_url}): {e}")
                print("[SLM] Falling back to raw ASR transcript.")
                return en_text or hi_text

        if self.backend == "gguf" and self.llm is not None:
            try:
                out = self.llm.create_chat_completion(
                    messages=messages,
                    temperature=0.0,
                    max_tokens=256,
                )
                return out["choices"][0]["message"]["content"].strip()
            except Exception as e:
                print(f"[SLM][GGUF] Error: {e}")
                print("[SLM] Falling back to raw ASR transcript.")
                return en_text or hi_text

        return en_text or hi_text