import logging
from typing import List, Dict, Any, Optional
from app.services.ner import ner_model
from app.models import Entity, GroupedEntity, ExtractResponse
from app.services.sliding_window import create_sliding_windows
from app.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

# Маппинг для группировки
ENTITY_GROUP_MAP = {
    'B-LOC': 'LOC', 'I-LOC': 'LOC',
    'B-PER': 'PER', 'I-PER': 'PER',
    'B-ORG': 'ORG', 'I-ORG': 'ORG',
    'B-MISC': 'MISC', 'I-MISC': 'MISC'
}

def extract_entities_from_windows_batch(windows_texts: List[str], min_score: float = 0.5) -> List[Entity]:
    """
    Извлекает все сущности из нескольких окон одним батчем
    Возвращает потокенные сущности (каждый токен отдельно)
    """
    try:
        # Отправляем все окна одним батчем в модель
        batch_results = ner_model.pipeline(
            windows_texts, 
            batch_size=min(len(windows_texts), settings.batch_size)
        )
        
        all_entities = []
        for window_idx, window_entities in enumerate(batch_results):
            for entity in window_entities:
                if entity['score'] < min_score:
                    continue
                
                # Определяем группу сущности
                entity_group = ENTITY_GROUP_MAP.get(entity['entity'], 'OTHER')
                
                # Создаём объект Entity
                all_entities.append(Entity(
                    word=entity['word'],
                    score=float(entity['score']),
                    entity=entity['entity'],
                    entity_group=entity_group,
                    start=entity['start'],
                    end=entity['end'],
                    index=entity['index']
                ))
        
        return all_entities
        
    except Exception as e:
        logger.error(f"Ошибка в батчевой обработке: {e}")
        return []

def group_entities_by_type(entities: List[Entity]) -> Dict[str, List[GroupedEntity]]:
    """
    Группирует сущности по типу и объединяет токены в слова
    """
    # Сортируем по позиции
    sorted_entities = sorted(entities, key=lambda x: (x.start, x.end))
    
    grouped = {
        'LOC': [],
        'PER': [],
        'ORG': [],
        'MISC': []
    }
    
    current_group = None
    current_tokens = []
    
    for entity in sorted_entities:
        entity_type = entity.entity_group
        if entity_type not in grouped:
            continue
        
        # Начало новой сущности (B-префикс или первая)
        if entity.entity.startswith('B-') or not current_group:
            # Сохраняем предыдущую, если есть
            if current_group and current_tokens:
                grouped[current_group].append(merge_tokens_to_entity(current_tokens))
            
            # Начинаем новую
            current_group = entity_type
            current_tokens = [entity]
        
        # Продолжение текущей сущности (I-префикс)
        elif entity.entity.startswith('I-') and entity_type == current_group:
            current_tokens.append(entity)
        
        # Другая сущность - сохраняем и начинаем новую
        else:
            if current_group and current_tokens:
                grouped[current_group].append(merge_tokens_to_entity(current_tokens))
            
            current_group = entity_type
            current_tokens = [entity]
    
    # Добавляем последнюю сущность
    if current_group and current_tokens:
        grouped[current_group].append(merge_tokens_to_entity(current_tokens))
    
    return grouped

def merge_tokens_to_entity(tokens: List[Entity]) -> GroupedEntity:
    """Объединяет токены в одну сущность"""
    if not tokens:
        return None
    
    # Склеиваем слова
    full_word = ''.join([t.word for t in tokens])
    
    # Берём минимальный score (или можно среднее)
    min_score = min(t.score for t in tokens)
    
    return GroupedEntity(
        word=full_word,
        score=min_score,
        entity_group=tokens[0].entity_group,
        start=tokens[0].start,
        end=tokens[-1].end,
        tokens=[t.dict() for t in tokens]
    )

def extract_all_entities(text: str, min_score: float = 0.5) -> ExtractResponse:
    """
    Извлекает все сущности из текста с разбиением на окна
    """
    import time
    start_time = time.time()
    
    if not text or not text.strip():
        return ExtractResponse(
            entities=[],
            grouped={'LOC': [], 'PER': [], 'ORG': [], 'MISC': []},
            toponyms=[],
            count=0,
            time_ms=0
        )
    
    # Создаем окна
    windows = create_sliding_windows(text)
    
    # Обрабатываем все окна одним батчем
    if windows:
        all_entities = extract_entities_from_windows_batch(windows, min_score)
    else:
        all_entities = []
    
    # Группируем по типу
    grouped = group_entities_by_type(all_entities)
    
    # Для обратной совместимости - только топонимы
    toponyms = [e.word for e in grouped.get('LOC', [])]
    
    proc_time = (time.time() - start_time) * 1000
    
    logger.info(f"Извлечено всего сущностей: {len(all_entities)} токенов, {len(toponyms)} топонимов")
    logger.info(f"  LOC: {len(grouped['LOC'])}, PER: {len(grouped['PER'])}, ORG: {len(grouped['ORG'])}, MISC: {len(grouped['MISC'])}")
    
    return ExtractResponse(
        entities=all_entities,
        grouped=grouped,
        toponyms=toponyms,
        count=len(all_entities),
        time_ms=round(proc_time, 2)
    )