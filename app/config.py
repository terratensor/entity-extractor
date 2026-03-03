from pydantic_settings import BaseSettings
from functools import lru_cache

class Settings(BaseSettings):
    """Настройки приложения"""
    
    # Модель
    model_name: str = "Davlan/xlm-roberta-large-ner-hrl"
    
    # Параметры обработки
    batch_size: int = 8  # размер батча для pipeline (optimized)
    document_batch_size: int = 32  # сколько документов обрабатывать за раз
    max_tokens: int = 512
    overlap_ratio: float = 0.0  # без перекрытия для NER
    
    # Сервер
    host: str = "0.0.0.0"
    port: int = 8080
    reload: bool = False
    
    # Логирование
    log_level: str = "info"
    
    # Таймауты
    request_timeout: int = 30
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"

@lru_cache
def get_settings():
    return Settings()