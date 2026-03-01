import logging
from typing import List, Dict, Any, Optional
from app.services.ner import ner_model
from app.models import Entity, ExtractResponse
from app.services.sliding_window import create_sliding_windows
from app.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

ENTITY_GROUP_MAP = {
    'B-LOC': 'LOC', 'I-LOC': 'LOC',
    'B-PER': 'PER', 'I-PER': 'PER',
    'B-ORG': 'ORG', 'I-ORG': 'ORG',
    'B-MISC': 'MISC', 'I-MISC': 'MISC'
}

def merge_token_entities(token_entities: List[Dict], include_positions: bool = False) -> Dict[str, Any]:
    """
    Объединяет токены одной сущности в целое слово с правильными пробелами
    """
    if not token_entities:
        return None
    
    # Сортируем токены по позиции
    sorted_tokens = sorted(token_entities, key=lambda x: x['start'])
    
    # Собираем текст с пробелами
    text_parts = []
    last_end = None
    
    for token in sorted_tokens:
        # Убираем символ подчёркивания в начале токена
        word = token['word'].replace('▁', '')
        
        # Добавляем пробел, если это не первый токен и есть разрыв
        if last_end is not None and token['start'] > last_end:
            # Проверяем размер разрыва (если больше 1 символа - это слово)
            if token['start'] - last_end >= 1:
                text_parts.append(' ')
        
        text_parts.append(word)
        last_end = token['end']
    
    full_text = ''.join(text_parts)
    
    # Берём минимальный score
    confidence = min(t['score'] for t in sorted_tokens)
    
    # Определяем тип
    entity_type = ENTITY_GROUP_MAP.get(sorted_tokens[0]['entity'], 'OTHER')
    
    result = {
        'text': full_text,
        'type': entity_type,
        'confidence': confidence
    }
    
    # Опционально добавляем позиции
    if include_positions:
        result['positions'] = [{'start': t['start'], 'end': t['end']} for t in sorted_tokens]
    
    return result

def extract_entities_compact(text: str, min_score: float = 0.5, include_positions: bool = False) -> ExtractResponse:
    """
    Извлекает сущности и возвращает компактный ответ
    include_positions: добавлять ли детальные позиции в ответ
    """
    import time
    start_time = time.time()
    
    if not text or not text.strip():
        return ExtractResponse(
            entities={'LOC': [], 'PER': [], 'ORG': [], 'MISC': []},
            total=0,
            time_ms=0
        )
    
    # Создаем окна
    windows = create_sliding_windows(text)
    
    # Получаем потокенные сущности
    all_token_entities = []
    if windows:
        try:
            batch_results = ner_model.pipeline(
                windows, 
                batch_size=min(len(windows), settings.batch_size)
            )
            
            for window_entities in batch_results:
                for entity in window_entities:
                    # print(f"Token: '{entity['word']}', Entity: {entity['entity']}, Score: {entity['score']:.3f}, Pos: {entity['start']}-{entity['end']}")
                    if entity['score'] >= min_score:
                        all_token_entities.append(entity)
        except Exception as e:
            logger.error(f"Ошибка в батчевой обработке: {e}")
    
    # Группируем токены в целые сущности
    grouped_entities = {
        'LOC': [],
        'PER': [],
        'ORG': [],
        'MISC': []
    }
    
    # Проходим по токенам и собираем сущности
    i = 0
    while i < len(all_token_entities):
        current = all_token_entities[i]
        
        # Пропускаем не-сущности
        if current['entity'] == 'O':
            i += 1
            continue
        
        # Начало новой сущности (B- или первая)
        if current['entity'].startswith('B-') or i == 0:
            # Собираем все токены этой сущности
            entity_tokens = [current]
            j = i + 1
            
            while j < len(all_token_entities):
                next_token = all_token_entities[j]
                # Продолжение сущности (I- того же типа)
                if next_token['entity'].startswith('I-') and \
                   ENTITY_GROUP_MAP.get(next_token['entity']) == ENTITY_GROUP_MAP.get(current['entity']):
                    entity_tokens.append(next_token)
                    j += 1
                else:
                    break
            
            # Объединяем токены в сущность
            merged = merge_token_entities(entity_tokens, include_positions)
            if merged and merged['type'] in grouped_entities:
                grouped_entities[merged['type']].append(Entity(**merged))
            
            i = j
        else:
            i += 1
    
    # Подсчитываем общее количество
    total = sum(len(v) for v in grouped_entities.values())
    
    proc_time = (time.time() - start_time) * 1000
    
    logger.info(f"✅ Найдено сущностей: LOC={len(grouped_entities['LOC'])}, "
                f"PER={len(grouped_entities['PER'])}, ORG={len(grouped_entities['ORG'])}, "
                f"MISC={len(grouped_entities['MISC'])}")
    
    return ExtractResponse(
        entities=grouped_entities,
        total=total,
        time_ms=round(proc_time, 2)
    )