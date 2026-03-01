from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any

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

class ExtractRequest(BaseModel):
    """Запрос на извлечение сущностей"""
    text: str = Field(..., description="Текст для анализа")
    min_score: Optional[float] = Field(0.5, description="Минимальный порог уверенности", ge=0.0, le=1.0)
    include_positions: Optional[bool] = Field(False, description="Добавлять позиции в ответ")

class Entity(BaseModel):
    """Компактная сущность"""
    text: str  # полное слово (уже склеенное)
    type: str  # LOC, PER, ORG, MISC
    confidence: float  # уверенность
    positions: Optional[List[Dict[str, int]]] = None  # опционально: позиции в тексте

class ExtractResponse(BaseModel):
    """Компактный ответ с сущностями"""
    # Сущности, сгруппированные по типу
    entities: Dict[str, List[Entity]] = {
        'LOC': [],  # топонимы
        'PER': [],  # люди
        'ORG': [],  # организации
        'MISC': []  # прочее
    }
    # Статистика
    total: int
    time_ms: float