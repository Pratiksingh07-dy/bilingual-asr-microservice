from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    sample_rate: int = 16000
    vad_chunk_samples: int = 512
    vad_threshold: float = 0.2
    silero_vad_onnx_path: str = "models/silero_vad.onnx"

    slm_backend: str = "vllm"  # "vllm" | "gguf" | "passthrough"
    vllm_base_url: str = "http://localhost:8001/v1"
    vllm_model_name: str = "Qwen/Qwen2.5-1.5B-Instruct-AWQ"
    gguf_model_path: str = "models/qwen2.5-1.5b-instruct-q4_k_m.gguf"

    class Config:
        env_file = ".env"


settings = Settings()