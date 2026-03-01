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

class Entity(BaseModel):
    """Сущность от модели (потокенная)"""
    word: str
    score: float
    entity: str  # 'B-LOC', 'I-LOC', 'B-PER', etc.
    entity_group: Optional[str] = None  # 'LOC', 'PER', 'ORG', 'MISC' (для совместимости)
    start: int
    end: int
    index: Optional[int] = None

class GroupedEntity(BaseModel):
    """Сгруппированная сущность (целое слово)"""
    word: str
    score: float
    entity_group: str  # 'LOC', 'PER', 'ORG', 'MISC'
    start: int
    end: int
    tokens: List[Dict[str, Any]] = []  # исходные токены для отладки

class ExtractResponse(BaseModel):
    """Ответ со всеми сущностями"""
    # Полный список всех сущностей (потокенно)
    entities: List[Entity]
    
    # Сгруппированные по типу для удобства
    grouped: Dict[str, List[GroupedEntity]] = {
        'LOC': [],  # топонимы
        'PER': [],  # люди
        'ORG': [],  # организации
        'MISC': []  # прочее
    }
    
    # Для обратной совместимости (только топонимы)
    toponyms: List[str] = []
    
    # Статистика
    count: int
    time_ms: float