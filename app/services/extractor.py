import logging
from typing import List, Dict
from app.services.ner import ner_model
from app.models import Toponym
from app.services.sliding_window import create_sliding_windows
from app.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

def extract_toponyms_from_windows_batch(windows_texts: List[str], min_score: float = 0.5) -> List[Dict]:
    """
    Извлекает топонимы из нескольких окон одним батчем
    """
    try:
        # Отправляем все окна одним батчем в модель
        batch_results = ner_model.pipeline(windows_texts, batch_size=min(len(windows_texts), settings.batch_size))
        
        all_toponyms = []
        for window_entities in batch_results:
            for entity in window_entities:
                if entity['entity_group'] not in ['LOC', 'LOCATION', 'GPE']:
                    continue
                
                if entity['word'].lower() in ['heaven', 'heavens', 'hell', 'paradise']:
                    continue
                
                word = entity['word'].strip()
                if len(word) <= 1 and word in '.,!?:;-—':
                    continue
                
                if entity['score'] < min_score:
                    continue
                
                all_toponyms.append({
                    'word': entity['word'],
                    'score': float(entity['score'])
                })
        
        return all_toponyms
        
    except Exception as e:
        logger.error(f"Ошибка в батчевой обработке: {e}")
        return []

def merge_toponyms(all_toponyms: List[Dict]) -> List[Toponym]:
    """Объединяет топонимы из разных окон, убирая дубликаты"""
    seen = {}
    for t in all_toponyms:
        word = t['word']
        if word not in seen or t['score'] > seen[word]['score']:
            seen[word] = t
    
    result = [Toponym(word=t['word'], score=t['score']) for t in seen.values()]
    return result

def extract_toponyms(text: str, min_score: float = 0.5) -> List[Toponym]:
    """
    Извлекает топонимы из текста с разбиением на окна и батчевой обработкой
    """
    if not text or not text.strip():
        return []
    
    # Создаем окна
    windows = create_sliding_windows(text)
    
    # Обрабатываем все окна одним батчем
    if windows:
        all_toponyms = extract_toponyms_from_windows_batch(windows, min_score)
    else:
        all_toponyms = []
    
    # Объединяем и убираем дубликаты
    merged = merge_toponyms(all_toponyms)
    
    return merged