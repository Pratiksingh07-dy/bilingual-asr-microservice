import asyncio
import io
import time
from contextlib import asynccontextmanager

import librosa
import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.pipeline.asr import DualConformerASR
from app.pipeline.slm import SLMRefiner
from app.pipeline.vad import SileroVAD

vad: SileroVAD | None = None
asr: DualConformerASR | None = None
slm: SLMRefiner | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global vad, asr, slm
    vad = SileroVAD()
    asr = DualConformerASR()
    slm = SLMRefiner()
    yield


app = FastAPI(title="Bilingual ASR Microservice", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _detect_lang_label(text: str) -> str:
    if not text:
        return "unknown"
    hi_chars = sum(1 for ch in text if "\u0900" <= ch <= "\u097f")
    en_chars = sum(1 for ch in text if ("a" <= ch.lower() <= "z"))
    if hi_chars > 0 and en_chars > 0:
        return "mix"
    if hi_chars > 0:
        return "hi"
    return "en"


def _fast_select_transcript(hi_text: str, en_text: str) -> str:
    """Fast non-LLM selection for live streaming chunks using langdetect."""
    if not hi_text and not en_text:
        return ""
    if hi_text and not en_text:
        return hi_text if len(hi_text.strip()) > 2 else ""
    if en_text and not hi_text:
        return en_text if len(en_text.strip()) > 2 else ""
    if slm is not None:
        en_prob = slm._en_confidence(en_text)
        if en_prob >= 0.70:
            return en_text if len(en_text.strip()) > 2 else ""
        return hi_text if len(hi_text.strip()) > 2 else ""
    selected = en_text or hi_text
    return selected if len(selected.strip()) > 2 else ""


def _run_asr_on_audio(audio: np.ndarray, apply_energy_gate: bool = False) -> tuple[str, str]:
    assert vad is not None and asr is not None

    if len(audio) == 0:
        return "", ""

    # Energy gate: drop dead silence / distant background hum
    if apply_energy_gate:
        rms = float(np.sqrt(np.mean(audio ** 2)))
        if rms < 0.003:
            return "", ""

    # Peak normalization: boost quiet mic audio (0.03-0.08) cleanly to 0.90
    peak = float(np.max(np.abs(audio)))
    if peak > 0.01:
        audio = np.ascontiguousarray(audio * (0.90 / peak), dtype=np.float32)

    chunks = vad.extract_speech_chunks(audio)
    if not chunks:
        return "", ""

    result = asr.transcribe_chunks(chunks)
    hi_text = (result.get("hi") or result.get("hi_text") or "").strip()
    en_text = (result.get("en") or result.get("en_text") or "").strip()
    return hi_text, en_text


@app.get("/health")
async def health():
    return {"status": "ok", "slm_backend": settings.slm_backend}


@app.post("/v1/transcribe")
async def transcribe(file: UploadFile = File(...)):
    if not vad or not asr or not slm:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")

    t0 = time.perf_counter()
    raw = await file.read()

    try:
        audio, sr = sf.read(io.BytesIO(raw), dtype="float32")
    except Exception:
        audio, sr = librosa.load(io.BytesIO(raw), sr=settings.sample_rate, mono=True)
        sr = settings.sample_rate

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if sr != settings.sample_rate:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=settings.sample_rate)
    audio = np.ascontiguousarray(audio, dtype=np.float32)

    duration = len(audio) / settings.sample_rate
    hi_text, en_text = await asyncio.to_thread(_run_asr_on_audio, audio, False)
    final_text = await slm.refine(hi_text, en_text)
    if final_text:
        final_text = await slm.format_transcript(final_text)

    elapsed = time.perf_counter() - t0
    rtf = round(elapsed / duration, 2) if duration > 0 else 0.0

    return {
        "transcript": final_text,
        "language": _detect_lang_label(final_text),
        "audio_duration": round(duration, 3),
        "processing_time": round(elapsed, 3),
        "rtf": rtf,
    }


@app.websocket("/v1/stream")
async def stream_transcribe(websocket: WebSocket):
    await websocket.accept()
    print("[STREAM] Client connected")

    if not vad or not asr or not slm:
        await websocket.send_json({"type": "error", "message": "Pipeline not initialized"})
        await websocket.close()
        return

    sr = settings.sample_rate
    min_chunk_bytes = int(sr * 3.0) * 2

    live_buffer = bytearray()
    committed_parts: list[str] = []
    total_samples = 0
    total_proc_time = 0.0
    stop_event = asyncio.Event()

    async def process_chunk(raw_bytes: bytes, is_final: bool = False):
        nonlocal total_proc_time
        if len(raw_bytes) < int(sr * 0.4) * 2:  # skip tiny <0.4s trailing noise
            return

        pcm_int16 = np.frombuffer(raw_bytes, dtype=np.int16)
        audio = np.ascontiguousarray(pcm_int16.astype(np.float32) / 32768.0)

        t0 = time.perf_counter()
        hi_text, en_text = await asyncio.to_thread(_run_asr_on_audio, audio, True)
        if hi_text or en_text:
            piece = _fast_select_transcript(hi_text, en_text)
            if piece:
                # Convert Devanagari chunks to Romanized Hinglish live while recording
                if slm._has_devanagari(piece):
                    piece = await slm.format_transcript(piece)
                committed_parts.append(piece.strip())
                print(f"[STREAM][LIVE] + {piece!r}")
        total_proc_time += time.perf_counter() - t0

        live_text = " ".join(committed_parts).strip()
        duration = total_samples / sr
        rtf = round(total_proc_time / duration, 2) if duration > 0 else 0.0

        await websocket.send_json({
            "type": "final" if is_final else "partial",
            "transcript": live_text,
            "language": _detect_lang_label(live_text),
            "audio_duration": round(duration, 3),
            "rtf": rtf,
        })

    async def live_worker():
        while not stop_event.is_set():
            if len(live_buffer) >= min_chunk_bytes:
                raw_bytes = bytes(live_buffer)
                live_buffer.clear()
                await process_chunk(raw_bytes, is_final=False)
            else:
                await asyncio.sleep(0.15)

        # Flush any remaining audio once after END is received
        if len(live_buffer) > 0:
            raw_bytes = bytes(live_buffer)
            live_buffer.clear()
            await process_chunk(raw_bytes, is_final=True)

        final_text = " ".join(committed_parts).strip()
        if final_text:    
            final_text = await slm.format_transcript(final_text)

        duration = total_samples / sr
        rtf = round(total_proc_time / duration, 2) if duration > 0 else 0.0
        await websocket.send_json({
            "type": "final",
            "transcript": final_text,
            "language": _detect_lang_label(final_text),
            "audio_duration": round(duration, 3),
            "rtf": rtf,
        })
        await websocket.send_json({"type": "done"})

    worker_task = asyncio.create_task(live_worker())

    try:
        while True:
            message = await websocket.receive()

            if "bytes" in message and message["bytes"] is not None:
                chunk_bytes = message["bytes"]
                live_buffer.extend(chunk_bytes)
                total_samples += len(chunk_bytes) // 2

            elif "text" in message and message["text"] == "END":
                print(f"[STREAM] END received | total={total_samples / sr:.2f}s")
                stop_event.set()
                await worker_task
                break

    except WebSocketDisconnect:
        print("[STREAM] Client disconnected")
        stop_event.set()
        worker_task.cancel()
    except Exception as e:
        print(f"[STREAM] Error: {e}")
        stop_event.set()
        worker_task.cancel()
        try:
            await websocket.send_json({"type": "error", "message": str(e)})
        except Exception:
            pass
    finally:
        print("[STREAM] Session closed")