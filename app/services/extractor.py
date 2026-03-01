import logging
import time
from typing import List, Dict, Any
from app.services.ner import ner_model
from app.models import Toponym
from app.services.sliding_window import count_tokens, create_sliding_windows 

logger = logging.getLogger(__name__)

def extract_toponyms_from_window(window_text: str, min_score: float = 0.5) -> List[Dict]:
    """Извлекает топонимы из одного окна"""
    try:
        entities = ner_model.pipeline(window_text)
        
        toponyms = []
        for entity in entities:
            # Только локации
            if entity['entity_group'] not in ['LOC', 'LOCATION', 'GPE']:
                continue
            
            # Фильтр религиозных терминов
            if entity['word'].lower() in ['heaven', 'heavens', 'hell', 'paradise']:
                continue
            
            # Фильтр мусора
            word = entity['word'].strip()
            if len(word) <= 1 and word in '.,!?:;-—':
                continue
            
            if entity['score'] < min_score:
                continue
            
            # Берём текст из оригинала по координатам
            original_text = window_text[entity['start']:entity['end']]
            
            toponyms.append({
                'word': original_text,
                'score': float(entity['score']),
                'start': entity['start'],
                'end': entity['end']
            })
        
        return toponyms
        
    except Exception as e:
        logger.error(f"Ошибка в окне: {e}")
        return []

def merge_toponyms(all_toponyms: List[Dict]) -> List[Toponym]:
    """Объединяет топонимы из разных окон, убирая дубликаты"""
    seen = {}
    for t in all_toponyms:
        word = t['word']
        if word not in seen or t['score'] > seen[word]['score']:
            seen[word] = t
    
    # Сортируем по позиции в тексте (приблизительно)
    result = [Toponym(word=t['word'], score=t['score']) for t in seen.values()]
    return result

def extract_toponyms(text: str, min_score: float = 0.5) -> List[Toponym]:
    """
    Извлекает топонимы из текста с разбиением на окна если нужно
    """
    if not text or not text.strip():
        return []
    
    start_time = time.time()
    
    # Проверяем длину в токенах
    token_count = count_tokens(text)
    logger.debug(f"Текст: {len(text)} символов, {token_count} токенов")
    
    # Создаем окна (одно или несколько)
    windows = create_sliding_windows(text)
    
    # Обрабатываем каждое окно
    all_toponyms = []
    for window_text in windows:
        window_toponyms = extract_toponyms_from_window(window_text, min_score)
        all_toponyms.extend(window_toponyms)
    
    # Объединяем и убираем дубликаты
    merged = merge_toponyms(all_toponyms)
    
    proc_time = (time.time() - start_time) * 1000
    logger.info(f"Извлечено {len(merged)} топонимов из {len(windows)} окон за {proc_time:.2f}ms")
    
    return merged