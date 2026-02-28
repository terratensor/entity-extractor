from pydantic_settings import BaseSettings
from functools import lru_cache

class Settings(BaseSettings):
    """Настройки приложения"""
    
    # Модель
    model_name: str = "Davlan/xlm-roberta-large-ner-hrl"
    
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