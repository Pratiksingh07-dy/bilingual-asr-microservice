import httpx
from langdetect import DetectorFactory, LangDetectException, detect_langs
from app.config import settings

# Make langdetect deterministic across requests
DetectorFactory.seed = 0

ROUTER_PROMPT = (
    "You are a strict language classifier for speech-to-text transcripts.\n"
    "You receive two transcripts of the same spoken audio:\n"
    "- HI: output from a Hindi ASR model (Devanagari script).\n"
    "- EN: output from an English ASR model (Latin script).\n\n"
    "Decision rules:\n"
    "- If HI is natural, grammatical Hindi and EN is broken/phonetic/unrelated English, reply ONLY: HI\n"
    "- If EN is natural, grammatical English and HI is just English written phonetically in Devanagari, reply ONLY: EN\n"
    "- If the speaker genuinely mixed both Hindi and English phrases, reply ONLY: MIX\n\n"
    "Reply with exactly one word: HI, EN, or MIX."
)

MERGE_PROMPT = (
    "You are a speech-to-text merger for English and Hinglish.\n"
    "Combine the real Hindi words from HI and the real English words from EN into one clean transcript.\n"
    "CRITICAL RULES:\n"
    "- Output EVERYTHING in Latin/Roman script (natural Hinglish).\n"
    "- Transliterate any Devanagari Hindi words into Roman letters (e.g., 'मैं ऑफिस जा रहा हूँ' -> 'Main office ja raha hoon').\n"
    "- Do NOT translate Hindi words into English meanings.\n"
    "- Keep English words exactly as they are.\n"
    "- Output ONLY the final transcript."
)

PUNCTUATE_ITN_PROMPT = (
    "You are a strict speech-to-text post-processor for English and Hinglish transcripts.\n"
    "Your ONLY jobs are:\n"
    "1. If the input contains ANY Devanagari (Hindi) script, transliterate it into natural Romanized Hinglish "
    "(e.g., 'मैं आज ऑफिस जा रहा हूँ' -> 'Main aaj office ja raha hoon'). Do NOT translate Hindi to English.\n"
    "2. Keep all English words in English exactly as spoken.\n"
    "3. Add proper punctuation ('.', ',', '?').\n"
    "4. Apply proper capitalization to sentences and acronyms.\n"
    "5. Apply Inverse Text Normalization (ITN): convert spoken numbers, times, dates, and percentages to standard written form "
    "(e.g., 'ten a m' -> '10 AM', 'five percent' -> '5%', 'five hundred rupees' -> '₹500').\n\n"
    "CRITICAL RULES:\n"
    "- Output ONLY in Latin/Roman script. Never output Devanagari.\n"
    "- Do NOT translate Hindi to English or English to Hindi.\n"
    "- Do NOT add, remove, summarize, or explain anything.\n"
    "- Output ONLY the formatted transcript."
)


class SLMRefiner:
    def __init__(self):
        self.backend = settings.slm_backend.lower()
        self.llm = None
        print(f"[SLM] Initialized with backend={self.backend!r}")

        if self.backend == "gguf":
            from llama_cpp import Llama

            print(f"[SLM] Loading GGUF model from {settings.gguf_model_path}...")
            self.llm = Llama(
                model_path=settings.gguf_model_path,
                n_ctx=2048,
                n_threads=4,
                verbose=False,
            )
            print("[SLM] GGUF model loaded successfully.")

    def _call_llm(self, system_prompt: str, user_prompt: str, max_tokens: int = 512) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        if self.backend == "gguf" and self.llm is not None:
            out = self.llm.create_chat_completion(
                messages=messages,
                temperature=0.0,
                max_tokens=max_tokens,
            )
            return out["choices"][0]["message"]["content"].strip()
        return ""

    async def _call_vllm(self, system_prompt: str, user_prompt: str, max_tokens: int = 512) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                f"{settings.vllm_base_url}/chat/completions",
                json={
                    "model": settings.vllm_model_name,
                    "messages": messages,
                    "temperature": 0.0,
                    "max_tokens": max_tokens,
                },
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"].strip()

    async def _generate(self, system_prompt: str, user_prompt: str, max_tokens: int = 512) -> str:
        if self.backend == "gguf" and self.llm is not None:
            return self._call_llm(system_prompt, user_prompt, max_tokens=max_tokens)
        if self.backend == "vllm":
            return await self._call_vllm(system_prompt, user_prompt, max_tokens=max_tokens)
        return ""

    def _has_devanagari(self, text: str) -> bool:
        return any("\u0900" <= ch <= "\u097f" for ch in text)

    def _en_confidence(self, text: str) -> float:
        """Return statistical probability that text is English using langdetect."""
        if not text or not text.strip():
            return 0.0
        try:
            langs = detect_langs(text)
            for item in langs:
                if item.lang == "en":
                    return float(item.prob)
            return 0.0
        except LangDetectException:
            return 0.0

    async def format_transcript(self, text: str) -> str:
        """Stage 4: Transliterate any Hindi (Devanagari) to Hinglish + add punctuation, capitalization, and ITN."""
        if not text or not text.strip() or self.backend == "passthrough":
            return text

        try:
            # Give a little extra token headroom when transliterating Devanagari -> Roman letters
            multiplier = 2.5 if self._has_devanagari(text) else 1.5
            max_tokens = min(1024, max(128, int(len(text) * multiplier)))
            formatted = await self._generate(PUNCTUATE_ITN_PROMPT, text, max_tokens=max_tokens)
            if not formatted:
                return text
            print(f"[SLM][STAGE4] Formatted (EN/Hinglish): {formatted!r}")
            return formatted
        except Exception as e:
            print(f"[SLM][STAGE4] Error: {e} — returning unformatted text.")
            return text

    async def refine(self, hi_text: str, en_text: str) -> str:
        if not hi_text and not en_text:
            return ""
        if hi_text and not en_text:
            return hi_text
        if en_text and not hi_text:
            return en_text

        if self.backend == "passthrough":
            return hi_text or en_text

        en_prob = self._en_confidence(en_text)
        print(f"[SLM] langdetect(EN) en_prob={en_prob:.2f}")

        if en_prob >= 0.85:
            print(f"[SLM] Selected EN (langdetect high confidence): {en_text!r}")
            return en_text

        if en_prob < 0.50:
            print(f"[SLM] Selected HI (EN text is low-confidence English): {hi_text!r}")
            return hi_text

        user_msg = f"HI: {hi_text}\nEN: {en_text}"
        try:
            route = (await self._generate(ROUTER_PROMPT, user_msg, max_tokens=8)).upper()
            print(f"[SLM] Router decision: {route!r}")

            if "HI" in route and "MIX" not in route:
                print(f"[SLM] Selected HI (will transliterate to Hinglish in Stage 4): {hi_text!r}")
                return hi_text

            if "EN" in route and "MIX" not in route:
                print(f"[SLM] Selected EN: {en_text!r}")
                return en_text

            merged = await self._generate(MERGE_PROMPT, user_msg, max_tokens=512)
            print(f"[SLM] Merged (Hinglish): {merged!r}")
            return merged or hi_text

        except Exception as e:
            print(f"[SLM] Error: {e}")
            print("[SLM] Falling back to raw ASR transcript.")
            return hi_text or en_text