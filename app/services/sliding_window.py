"""
Вспомогательные функции для работы со скользящим окном
"""

from app.services.ner import ner_model
from app.config import get_settings

settings = get_settings()
MAX_TOKENS = settings.max_tokens
OVERLAP_RATIO = settings.overlap_ratio

def count_tokens(text: str) -> int:
    """Подсчитывает количество токенов в тексте"""
    return len(ner_model.pipeline.tokenizer.encode(text, add_special_tokens=False))

def create_sliding_windows(text: str):
    """Создает перекрывающиеся окна для длинного текста"""
    tokenizer = ner_model.pipeline.tokenizer
    tokens = tokenizer.encode(text, add_special_tokens=False)
    total_tokens = len(tokens)
    
    if total_tokens <= MAX_TOKENS:
        return [text]
    
    step = int(MAX_TOKENS * (1 - OVERLAP_RATIO))
    windows = []
    
    for start in range(0, total_tokens, step):
        end = min(start + MAX_TOKENS, total_tokens)
        window_tokens = tokens[start:end]
        window_text = tokenizer.decode(window_tokens, skip_special_tokens=True)
        windows.append(window_text)
        
        if end == total_tokens:
            break
    
    return windows