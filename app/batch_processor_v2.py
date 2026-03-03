#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Версия 2.0 - ОПТИМИЗИРОВАННАЯ пакетная обработка всех документов из Manticore
С батчевым вызовом модели (до 30x быстрее)

Запуск: python -m app.batch_processor_v2 [--resume] [--limit N] [--doc-batch N]
"""

import os
import sys
import json
import time
import logging
import argparse
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional
import gc

import pymysql
import pymysql.cursors
import pandas as pd
import numpy as np
from tqdm import tqdm

from app.config import get_settings
from app.services.ner import ner_model
from app.services.sliding_window import count_tokens

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('batch_processor_v2.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)
settings = get_settings()

# Константы
BATCH_SIZE = 1000  # документов за раз из Manticore
DOC_BATCH_SIZE = settings.document_batch_size  # сколько документов отправляем в модель за раз
MAX_MATCHES = 100000  # опция max_matches для Manticore
CHECKPOINT_FILE = "batch_checkpoint_v2.json"  # отдельный чекпоинт для v2
RESULTS_DIR = Path("batch_results_v2")  # отдельная папка для результатов v2
RESULTS_DIR.mkdir(exist_ok=True)


class ManticoreReader:
    """Чтение документов из Manticore по ID (без OFFSET)"""
    
    def __init__(self, host='localhost', port=9306, table='library2026'):
        self.conn = pymysql.connect(
            host=host,
            port=port,
            user='root',
            charset='utf8mb4',
            cursorclass=pymysql.cursors.DictCursor
        )
        self.table = table
        logger.info(f"Подключение к Manticore: {host}:{port}, таблица: {table}")
    
    def get_total_count(self) -> int:
        """Общее количество документов в таблице"""
        with self.conn.cursor() as cursor:
            cursor.execute(f"SELECT COUNT(*) as cnt FROM {self.table}")
            result = cursor.fetchone()
            return result['cnt'] if result else 0
    
    def scan_by_id(self, start_id=0, batch_size=BATCH_SIZE):
        """
        Генератор, читающий документы пачками по ID (правильный способ для Manticore)
        """
        last_id = start_id
        total_read = 0
        
        while True:
            with self.conn.cursor() as cursor:
                query = f"""
                    SELECT id, content 
                    FROM {self.table} 
                    WHERE id > %s 
                    ORDER BY id ASC 
                    LIMIT %s
                    OPTION max_matches=%s
                """
                cursor.execute(query, (last_id, batch_size, MAX_MATCHES))
                rows = cursor.fetchall()
                
                if not rows:
                    logger.info(f"Завершено. Прочитано всего: {total_read}")
                    break
                
                yield rows
                total_read += len(rows)
                last_id = rows[-1]['id']
                logger.debug(f"Прочитано {total_read} документов, последний ID: {last_id}")
    
    def close(self):
        self.conn.close()


# ======================================================================
# ОПТИМИЗИРОВАННЫЙ ПРОЦЕССОР
# Использует батчевый вызов модели для нескольких документов сразу
# ======================================================================

class OptimizedBatchProcessor:
    """
    Оптимизированная версия для пакетной обработки нескольких документов сразу.
    
    Ключевое отличие от BatchProcessor: документы отправляются в модель
    пачками (batch), что даёт ускорение до 30 раз.
    
    Как это работает:
    1. Собираем до DOC_BATCH_SIZE документов
    2. Отправляем ВСЕ тексты одним вызовом model.pipeline(batch_size=len(texts))
    3. Пост-обрабатываем результаты для каждого документа отдельно
    """
    
    # Маппинг BIO-тегов в группы сущностей
    ENTITY_GROUP_MAP = {
        'B-LOC': 'LOC', 'I-LOC': 'LOC',
        'B-PER': 'PER', 'I-PER': 'PER',
        'B-ORG': 'ORG', 'I-ORG': 'ORG',
        'B-MISC': 'MISC', 'I-MISC': 'MISC'
    }
    
    def __init__(self, min_score=0.5, include_positions=False):
        self.min_score = min_score
        self.include_positions = include_positions
        self.stats = {
            'processed': 0,
            'total_tokens': 0,
            'entities_found': 0,
            'entities_by_type': {'LOC': 0, 'PER': 0, 'ORG': 0, 'MISC': 0},
            'processing_time': 0,
            'start_time': time.time()
        }
        logger.info(f"OptimizedBatchProcessor инициализирован: "
                   f"min_score={min_score}, include_positions={include_positions}")
    
    def _merge_token_entities(self, token_entities: List[Dict], original_text: str) -> Optional[Dict[str, Any]]:
        """
        Объединяет токены одной сущности в целое слово.
        
        Аргументы:
            token_entities: список токенов, составляющих одну сущность
            original_text: оригинальный текст для извлечения полного слова
        
        Возвращает:
            словарь с полями text, type, confidence (и positions если нужно)
        """
        if not token_entities:
            return None
        
        # Сортируем токены по позиции в тексте
        sorted_tokens = sorted(token_entities, key=lambda x: x['start'])
        
        # Собираем текст с учётом пробелов между токенами
        text_parts = []
        last_end = None
        
        for token in sorted_tokens:
            # Убираем символ подчёркивания (маркер начала слова в BPE)
            word = token['word'].replace('▁', '')
            
            # Добавляем пробел, если это не первый токен и есть разрыв
            if last_end is not None and token['start'] > last_end:
                if token['start'] - last_end >= 1:
                    text_parts.append(' ')
            
            text_parts.append(word)
            last_end = token['end']
        
        full_text = ''.join(text_parts)
        
        # Берём минимальный score (консервативная оценка)
        confidence = min(t['score'] for t in sorted_tokens)
        
        # Определяем тип сущности по первому токену
        entity_type = self.ENTITY_GROUP_MAP.get(sorted_tokens[0]['entity'], 'OTHER')
        
        result = {
            'text': full_text,
            'type': entity_type,
            'confidence': round(confidence, 4)
        }
        
        # Опционально добавляем позиции (для подсветки в UI)
        if self.include_positions:
            result['positions'] = [{'start': t['start'], 'end': t['end']} for t in sorted_tokens]
        
        return result
    
    def process_documents_batch(self, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Обрабатывает несколько документов одним батчем.
        
        Аргументы:
            documents: список словарей с полями 'id' и 'text'
        
        Возвращает:
            список результатов для каждого документа в том же порядке
        """
        if not documents:
            return []
        
        # Собираем все тексты и ID
        texts = [doc['text'] for doc in documents]
        doc_ids = [doc['id'] for doc in documents]
        
        batch_start = time.time()
        
        # =================================================================
        # КЛЮЧЕВАЯ ОПТИМИЗАЦИЯ: один вызов модели для всех документов
        # =================================================================
        try:
            batch_results = ner_model.pipeline(
                texts, 
                batch_size=len(texts)  # отправляем все сразу!
            )
            logger.debug(f"Батч из {len(texts)} документов обработан за {time.time()-batch_start:.2f} сек")
        except Exception as e:
            logger.error(f"Ошибка батчевой обработки: {e}")
            # Возвращаем пустые результаты для всех документов
            return [{'doc_id': doc_ids[i], 
                     'entities': {'LOC': [], 'PER': [], 'ORG': [], 'MISC': []}, 
                     'total': 0} for i in range(len(documents))]
        
        # Пост-обработка результатов для каждого документа
        results = []
        
        for doc_idx, (doc_id, doc_text, doc_entities) in enumerate(zip(doc_ids, texts, batch_results)):
            doc_start = time.time()
            
            # Группируем токены в сущности
            grouped = {'LOC': [], 'PER': [], 'ORG': [], 'MISC': []}
            
            i = 0
            while i < len(doc_entities):
                current = doc_entities[i]
                
                # Пропускаем не-сущности и токены с низкой уверенностью
                if current['entity'] == 'O' or current['score'] < self.min_score:
                    i += 1
                    continue
                
                # Начало новой сущности (B-префикс или первый токен)
                if current['entity'].startswith('B-') or i == 0:
                    entity_tokens = [current]
                    j = i + 1
                    
                    # Собираем все продолжения (I-префикс)
                    while j < len(doc_entities):
                        next_token = doc_entities[j]
                        if (next_token['entity'].startswith('I-') and 
                            self.ENTITY_GROUP_MAP.get(next_token['entity']) == self.ENTITY_GROUP_MAP.get(current['entity']) and
                            next_token['score'] >= self.min_score):
                            entity_tokens.append(next_token)
                            j += 1
                        else:
                            break
                    
                    # Объединяем токены в сущность
                    merged = self._merge_token_entities(entity_tokens, doc_text)
                    if merged and merged['type'] in grouped:
                        grouped[merged['type']].append(merged)
                    
                    i = j
                else:
                    i += 1
            
            # Подсчитываем статистику
            total = sum(len(v) for v in grouped.values())
            token_count = count_tokens(doc_text)
            
            self.stats['processed'] += 1
            self.stats['total_tokens'] += token_count
            self.stats['entities_found'] += total
            for etype, entities in grouped.items():
                self.stats['entities_by_type'][etype] += len(entities)
            
            proc_time = (time.time() - doc_start) * 1000
            self.stats['processing_time'] += proc_time / 1000  # в секунды
            
            results.append({
                'doc_id': doc_id,
                'entities': grouped,
                'total': total,
                'tokens': token_count,
                'time_ms': round(proc_time, 2)
            })
        
        return results
    
    def get_stats(self):
        """Возвращает текущую статистику"""
        elapsed = time.time() - self.stats['start_time']
        stats = self.stats.copy()
        stats['elapsed_time'] = round(elapsed, 2)
        if self.stats['processed'] > 0:
            stats['avg_time_per_doc'] = round(
                self.stats['processing_time'] / self.stats['processed'] * 1000, 2
            )
            stats['docs_per_second'] = round(self.stats['processed'] / elapsed, 2)
        return stats


class CheckpointManager:
    """Управление чекпоинтами для возобновления обработки"""
    
    def __init__(self, checkpoint_file=CHECKPOINT_FILE):
        self.checkpoint_file = checkpoint_file
    
    def save(self, last_id: int, processed: int, stats: Dict):
        """Сохраняет чекпоинт"""
        checkpoint = {
            'last_id': last_id,
            'processed': processed,
            'stats': stats,
            'timestamp': datetime.now().isoformat()
        }
        with open(self.checkpoint_file, 'w', encoding='utf-8') as f:
            json.dump(checkpoint, f, ensure_ascii=False, indent=2)
        logger.info(f"Чекпоинт сохранён: ID > {last_id}, обработано {processed}")
    
    def load(self) -> Optional[Dict]:
        """Загружает последний чекпоинт"""
        if not os.path.exists(self.checkpoint_file):
            return None
        try:
            with open(self.checkpoint_file, 'r', encoding='utf-8') as f:
                checkpoint = json.load(f)
            logger.info(f"Загружен чекпоинт: ID > {checkpoint['last_id']}, "
                       f"обработано {checkpoint['processed']} от {checkpoint['timestamp']}")
            return checkpoint
        except Exception as e:
            logger.error(f"Ошибка загрузки чекпоинта: {e}")
            return None
    
    def clear(self):
        """Удаляет чекпоинт после успешного завершения"""
        if os.path.exists(self.checkpoint_file):
            os.remove(self.checkpoint_file)
            logger.info("Чекпоинт удалён")


def save_results_batch(results: List[Dict], batch_num: int, format='parquet'):
    """Сохраняет результаты батча в файл"""
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    if format == 'json':
        filename = RESULTS_DIR / f'batch_{batch_num:06d}_{timestamp}.json'
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
    
    elif format == 'parquet':
        # Конвертируем в плоскую структуру для Parquet
        flat_results = []
        for r in results:
            base = {'doc_id': r['doc_id'], 'total': r['total'], 
                    'tokens': r['tokens'], 'time_ms': r['time_ms']}
            for etype, entities in r['entities'].items():
                for e in entities:
                    flat_results.append({
                        **base,
                        'entity_type': etype,
                        'entity_text': e['text'],
                        'confidence': e['confidence']
                    })
        
        if flat_results:
            df = pd.DataFrame(flat_results)
            filename = RESULTS_DIR / f'batch_{batch_num:06d}_{timestamp}.parquet'
            df.to_parquet(filename, index=False)
        else:
            filename = None
    
    logger.debug(f"Батч {batch_num} сохранён: {filename}")
    return filename


def save_final_stats(stats: Dict, total_docs: int):
    """Сохраняет итоговую статистику"""
    stats['total_docs_in_db'] = total_docs
    stats['completion_percent'] = round(stats['processed'] / total_docs * 100, 2) if total_docs else 0
    stats['timestamp'] = datetime.now().isoformat()
    
    filename = RESULTS_DIR / f'final_stats_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    
    return filename


def main():
    parser = argparse.ArgumentParser(description='Пакетная обработка документов из Manticore (v2)')
    parser.add_argument('--resume', action='store_true', help='Возобновить с последнего чекпоинта')
    parser.add_argument('--limit', type=int, help='Ограничить количество обрабатываемых документов (для теста)')
    parser.add_argument('--format', choices=['json', 'parquet'], default='parquet', 
                       help='Формат сохранения результатов (по умолчанию parquet)')
    parser.add_argument('--min-score', type=float, default=0.5, help='Минимальный порог уверенности')
    parser.add_argument('--include-positions', action='store_true', help='Сохранять позиции в тексте')
    parser.add_argument('--doc-batch', type=int, default=DOC_BATCH_SIZE,
                       help=f'Сколько документов обрабатывать за раз (по умолчанию {DOC_BATCH_SIZE})')
    args = parser.parse_args()
    
    logger.info("=" * 60)
    logger.info("🚀 ЗАПУСК ОПТИМИЗИРОВАННОЙ ПАКЕТНОЙ ОБРАБОТКИ v2")
    logger.info("=" * 60)
    logger.info(f"Параметры: resume={args.resume}, limit={args.limit}, format={args.format}")
    logger.info(f"min_score={args.min_score}, include_positions={args.include_positions}")
    logger.info(f"doc_batch={args.doc_batch} (документов за вызов модели)")
    
    # Инициализация
    reader = ManticoreReader()
    processor = OptimizedBatchProcessor(
        min_score=args.min_score, 
        include_positions=args.include_positions
    )
    checkpoint = CheckpointManager()
    
    # Общее количество документов
    total_docs = reader.get_total_count()
    logger.info(f"📊 Всего документов в БД: {total_docs:,}")
    
    if args.limit:
        logger.info(f"⚠️  Режим ограничения: будет обработано {args.limit} документов")
    
    # Определяем начальную позицию
    start_id = 0
    if args.resume:
        cp = checkpoint.load()
        if cp:
            start_id = cp['last_id']
            if 'stats' in cp:
                processor.stats = cp['stats']
                processor.stats['start_time'] = time.time()  # сбрасываем время
            logger.info(f"🔄 Возобновление с ID > {start_id} (обработано ранее: {processor.stats['processed']})")
    
    # Основной цикл
    batch_counter = 0
    all_results = []
    
    try:
        with tqdm(total=args.limit or total_docs, 
                  initial=processor.stats['processed'],
                  desc="Обработка документов", 
                  unit="doc") as pbar:
            
            for manticore_batch in reader.scan_by_id(start_id=start_id):
                # Разбиваем большой батч из Manticore на более мелкие для модели
                for i in range(0, len(manticore_batch), args.doc_batch):
                    sub_batch = manticore_batch[i:i+args.doc_batch]
                    
                    # Преобразуем в формат для процессора
                    docs = [{'id': row['id'], 'text': row['content']} for row in sub_batch]
                    
                    # Отправляем батч в модель
                    batch_results = processor.process_documents_batch(docs)
                    all_results.extend(batch_results)
                    
                    # Обновляем прогресс
                    pbar.update(len(sub_batch))
                    pbar.set_postfix({
                        'batch': batch_counter,
                        'entities': processor.stats['entities_found'],
                        'speed': f"{processor.stats['processed']/(time.time()-processor.stats['start_time']):.1f}doc/s"
                    })
                    
                    # Периодическое сохранение
                    if len(all_results) >= BATCH_SIZE:
                        save_results_batch(all_results, batch_counter, format=args.format)
                        all_results = []
                        batch_counter += 1
                        
                        # Сохраняем чекпоинт
                        last_id = sub_batch[-1]['id']
                        checkpoint.save(last_id, processor.stats['processed'], processor.stats)
                        
                        # Принудительная сборка мусора
                        gc.collect()
                
                # Проверка лимита
                if args.limit and processor.stats['processed'] >= args.limit:
                    logger.info(f"✅ Достигнут лимит {args.limit}, остановка")
                    break
    
    except KeyboardInterrupt:
        logger.warning("⚠️  Обработка прервана пользователем")
        logger.info("Чекпоинт сохранён, можно возобновить с --resume")
    
    except Exception as e:
        logger.error(f"❌ Критическая ошибка: {e}", exc_info=True)
        logger.info("Чекпоинт сохранён, можно возобновить с --resume")
    
    finally:
        reader.close()
        
        # Сохраняем последний батч
        if all_results:
            save_results_batch(all_results, batch_counter, format=args.format)
        
        # Финальная статистика
        stats = processor.get_stats()
        stats_file = save_final_stats(stats, total_docs)
        
        logger.info("=" * 60)
        logger.info("📊 ИТОГОВАЯ СТАТИСТИКА v2")
        logger.info("=" * 60)
        logger.info(f"Обработано документов: {stats['processed']:,}")
        logger.info(f"Всего токенов: {stats['total_tokens']:,}")
        logger.info(f"Всего сущностей найдено: {stats['entities_found']:,}")
        logger.info(f"  LOC: {stats['entities_by_type']['LOC']:,}")
        logger.info(f"  PER: {stats['entities_by_type']['PER']:,}")
        logger.info(f"  ORG: {stats['entities_by_type']['ORG']:,}")
        logger.info(f"  MISC: {stats['entities_by_type']['MISC']:,}")
        logger.info(f"Среднее время на документ: {stats['avg_time_per_doc']:.2f} ms")
        logger.info(f"Скорость: {stats['docs_per_second']:.2f} док/сек")
        logger.info(f"Общее время: {stats['elapsed_time']:.2f} сек")
        logger.info(f"📁 Результаты сохранены в {RESULTS_DIR}/")
        logger.info(f"📊 Статистика: {stats_file}")
        
        # Если обработаны все документы, удаляем чекпоинт
        if stats['processed'] >= (args.limit or total_docs):
            checkpoint.clear()
            logger.info("✅ Пакетная обработка v2 полностью завершена")


if __name__ == "__main__":
    main()