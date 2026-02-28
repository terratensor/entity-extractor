import logging
import time
from typing import List, Dict
from app.services.ner import ner_model
from app.models import Toponym

logger = logging.getLogger(__name__)

def extract_toponyms(text: str, min_score: float = 0.5) -> List[Toponym]:
    """
    Извлекает топонимы из текста
    
    Args:
        text: исходный текст
        min_score: минимальный порог уверенности
    
    Returns:
        список топонимов
    """
    if not text or not text.strip():
        return []
    
    start_time = time.time()
    
    try:
        # Получаем сущности от модели
        entities = ner_model.pipeline(text)
        
        toponyms = []
        for entity in entities:
            # Только локации
            if entity['entity_group'] not in ['LOC', 'LOCATION', 'GPE']:
                continue
            
            # Проверяем порог
            if entity['score'] < min_score:
                continue
            
            # Берём текст из оригинала по координатам (важно!)
            original_text = text[entity['start']:entity['end']]
            
            toponyms.append(Toponym(
                word=original_text,
                score=float(entity['score'])
            ))
        
        proc_time = (time.time() - start_time) * 1000  # в миллисекундах
        logger.debug(f"Извлечено {len(toponyms)} топонимов за {proc_time:.2f}ms")
        
        return toponyms
        
    except Exception as e:
        logger.error(f"Ошибка при извлечении топонимов: {e}")
        return []