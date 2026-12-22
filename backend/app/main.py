
import os
import re
import tempfile
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.pipeline.asr import DualConformerASR
from app.pipeline.slm import SLMRefiner
from app.pipeline.vad import SileroVAD
from app.schemas import TranscriptionResponse

pipeline: dict = {}


def detect_languages(text: str) -> list[str]:
    langs: list[str] = []
    if re.search(r"[\u0900-\u097F]", text):
        langs.append("hi")
    if re.search(r"[A-Za-z]", text):
        langs.append("en")
    return langs or ["en"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    pipeline["vad"] = SileroVAD()
    pipeline["asr"] = DualConformerASR()
    pipeline["slm"] = SLMRefiner()
    yield
    pipeline.clear()


app = FastAPI(title="Bilingual ASR Microservice", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/v1/transcribe", response_model=TranscriptionResponse)
async def transcribe(file: UploadFile = File(...)):
    t0 = time.perf_counter()
    suffix = os.path.splitext(file.filename or "audio.wav")[1] or ".wav"

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        vad: SileroVAD = pipeline["vad"]
        asr: DualConformerASR = pipeline["asr"]
        slm: SLMRefiner = pipeline["slm"]

        audio = vad.load_audio_16k(tmp_path)
        audio_duration = round(len(audio) / vad.sr, 3)

        chunks = vad.extract_speech_chunks(audio)
        if not chunks:
            return TranscriptionResponse(
                status="success",
                detected_languages=[],
                raw_transcript="",
                transcript="",
                audio_duration_sec=audio_duration,
                processing_time_sec=round(time.perf_counter() - t0, 3),
                rtf=0.0,
            )

        raw = asr.transcribe_chunks(chunks)
        raw_combined = f"HI: {raw['hi']} | EN: {raw['en']}"
        refined = await slm.refine(raw["hi"], raw["en"])

        proc_time = round(time.perf_counter() - t0, 3)
        rtf = round(proc_time / max(audio_duration, 0.001), 3)

        return TranscriptionResponse(
            status="success",
            detected_languages=detect_languages(refined),
            raw_transcript=raw_combined,
            transcript=refined,
            audio_duration_sec=audio_duration,
            processing_time_sec=proc_time,
            rtf=rtf,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


            