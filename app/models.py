from pydantic import BaseModel, Field
from typing import List, Optional

class HealthResponse(BaseModel):
    """Ответ на запрос здоровья"""
    status: str
    model: str
    device: str
    gpu_name: Optional[str] = None
    vram_gb: Optional[float] = None

class ErrorResponse(BaseModel):
    """Стандартный ответ с ошибкой"""
    error: dict

    class Config:
        json_schema_extra = {
            "example": {
                "error": {
                    "type": "internal_error",
                    "message": "Failed to process request"
                }
            }
        }

class ExtractRequest(BaseModel):
    """Запрос на извлечение топонимов"""
    text: str = Field(..., description="Текст для анализа", max_length=3500)
    min_score: Optional[float] = Field(0.5, description="Минимальный порог уверенности", ge=0.0, le=1.0)

class Toponym(BaseModel):
    """Топоним"""
    word: str
    score: float

class ExtractResponse(BaseModel):
    """Ответ с топонимами"""
    toponyms: List[Toponym]
    count: int
    time_ms: float