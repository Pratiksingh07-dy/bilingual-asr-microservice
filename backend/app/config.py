from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    sample_rate: int = 16000
    vad_chunk_samples: int = 512
    vad_threshold: float = 0.50  # Raised from 0.35 to reduce fragmented chunks and background hallucinations
    silero_vad_onnx_path: str = "models/silero_vad.onnx"

    # SLM configuration: "gguf" (self-contained CPU/container), "vllm" (GPU server), or "passthrough"
    slm_backend: str = "gguf"
    gguf_model_path: str = "models/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"

    # Used only if slm_backend == "vllm"
    vllm_base_url: str = "http://localhost:8001/v1"
    vllm_model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"

    class Config:
        env_file = ".env"


settings = Settings()