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
    """Запрос на извлечение топонимов"""
    text: str = Field(..., description="Текст для анализа")  # убрали max_length
    min_score: Optional[float] = Field(0.5, description="Минимальный порог уверенности", ge=0.0, le=1.0)
    
class Toponym(BaseModel):
    word: str
    score: float

class ExtractResponse(BaseModel):
    toponyms: List[Toponym]
    count: int
    time_ms: float