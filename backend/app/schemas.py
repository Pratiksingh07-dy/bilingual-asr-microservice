from typing import List
from pydantic import BaseModel


class TranscriptionResponse(BaseModel):
    status: str = "success"
    detected_languages: List[str]
    raw_transcript: str
    transcript: str
    audio_duration_sec: float
    processing_time_sec: float
    rtf: float