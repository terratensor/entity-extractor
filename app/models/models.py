from pydantic import BaseModel, Field
from typing import List, Optional

class HealthResponse(BaseModel):
    status: str
    model: str
    device: str
    gpu_name: Optional[str] = None
    vram_gb: Optional[float] = None

class ErrorResponse(BaseModel):
    error: dict

class ExtractRequest(BaseModel):
    text: str = Field(..., max_length=3500)
    min_score: Optional[float] = Field(0.5, ge=0.0, le=1.0)

class Toponym(BaseModel):
    word: str
    score: float

class ExtractResponse(BaseModel):
    toponyms: List[Toponym]
    count: int
    time_ms: float