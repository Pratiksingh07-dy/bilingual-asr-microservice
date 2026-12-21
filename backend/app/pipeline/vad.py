import numpy as np
import soundfile as sf
import librosa
import onnxruntime as ort
from app.config import settings


class SileroVAD:
    def __init__(self, model_path: str = settings.silero_vad_onnx_path):
        self.sr = settings.sample_rate
        self.chunk = settings.vad_chunk_samples
        self.threshold = settings.vad_threshold
        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])

    def load_audio_16k(self, file_path: str) -> np.ndarray:
        """Load audio file and resample to 16 kHz mono float32."""
        audio, orig_sr = sf.read(file_path, dtype="float32")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)  # stereo -> mono
        if orig_sr != self.sr:
            audio = librosa.resample(audio, orig_sr=orig_sr, target_sr=self.sr)
        return audio

    def extract_speech_chunks(self, audio: np.ndarray, min_silence_chunks: int = 12) -> list[np.ndarray]:
        """Run Silero VAD on 32 ms chunks and group continuous speech segments."""
        state = np.zeros((2, 1, 128), dtype=np.float32)
        sr_tensor = np.array(self.sr, dtype=np.int64)

        segments = []
        current_segment = []
        silence_count = 0

        for i in range(0, len(audio) - self.chunk, self.chunk):
            frame = audio[i : i + self.chunk].reshape(1, -1).astype(np.float32)
            out, state = self.session.run(
                None, {"input": frame, "state": state, "sr": sr_tensor}
            )
            prob = float(out[0][0])

            if prob >= self.threshold:
                current_segment.append(frame.squeeze())
                silence_count = 0
            elif current_segment:
                silence_count += 1
                current_segment.append(frame.squeeze())
                if silence_count >= min_silence_chunks:
                    segments.append(np.concatenate(current_segment))
                    current_segment = []
                    silence_count = 0

        if current_segment:
            segments.append(np.concatenate(current_segment))

        return segments