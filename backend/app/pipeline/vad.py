import numpy as np
import soundfile as sf
import librosa
import onnxruntime as ort
from app.config import settings


class SileroVAD:
    def __init__(self, model_path: str = settings.silero_vad_onnx_path):
        self.sr = settings.sample_rate
        self.chunk = settings.vad_chunk_samples  # 512 samples for 16 kHz (32 ms)
        self.threshold = settings.vad_threshold
        self.context_size = 64 if self.sr == 16000 else 32
        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])

    def load_audio_16k(self, file_path: str) -> np.ndarray:
        """Load audio file and resample to 16 kHz mono float32."""
        audio, orig_sr = sf.read(file_path, dtype="float32")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)  # stereo -> mono
        if orig_sr != self.sr:
            audio = librosa.resample(audio, orig_sr=orig_sr, target_sr=self.sr)
        return np.ascontiguousarray(audio, dtype=np.float32)

    def extract_speech_chunks(self, audio: np.ndarray, min_silence_chunks: int = 12) -> list[np.ndarray]:
        """Run Silero VAD v5 on 32 ms chunks with required 64-sample context."""
        state = np.zeros((2, 1, 128), dtype=np.float32)
        sr_tensor = np.array(self.sr, dtype=np.int64)
        context = np.zeros((1, self.context_size), dtype=np.float32)

        segments = []
        current_segment = []
        silence_count = 0
        max_prob = 0.0

        for i in range(0, len(audio) - self.chunk + 1, self.chunk):
            raw_chunk = audio[i : i + self.chunk].reshape(1, -1).astype(np.float32)
            # Silero VAD v5 expects [context (64) + chunk (512)] = 576 samples
            x = np.concatenate([context, raw_chunk], axis=1)
            context = raw_chunk[:, -self.context_size :]

            out, state = self.session.run(
                None, {"input": x, "state": state, "sr": sr_tensor}
            )
            prob = float(out[0][0])
            if prob > max_prob:
                max_prob = prob

            if prob >= self.threshold:
                current_segment.append(raw_chunk.squeeze())
                silence_count = 0
            elif current_segment:
                silence_count += 1
                current_segment.append(raw_chunk.squeeze())
                if silence_count >= min_silence_chunks:
                    segments.append(np.concatenate(current_segment))
                    current_segment = []
                    silence_count = 0

        if current_segment:
            segments.append(np.concatenate(current_segment))

        print(
            f"[VAD] samples={len(audio)}, peak_amp={np.max(np.abs(audio)) if len(audio) else 0:.4f}, "
            f"max_prob={max_prob:.4f}, threshold={self.threshold}, segments={len(segments)}"
        )

        # Fallback: if audio has real energy but VAD returned 0 segments, pass the whole clip
        if not segments and len(audio) > 0 and float(np.max(np.abs(audio))) > 0.01:
            print("[VAD] No segments above threshold; falling back to full audio.")
            segments.append(audio)

        return segments