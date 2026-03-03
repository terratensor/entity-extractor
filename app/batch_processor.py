#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Пакетная обработка всех документов из Manticore
Запуск: python -m app.batch_processor [--resume] [--limit N]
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
from app.services.extractor import extract_entities_compact
from app.services.sliding_window import count_tokens

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('batch_processor.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)
settings = get_settings()

# Константы
BATCH_SIZE = 1000  # документов за раз из Manticore
MAX_MATCHES = 100000  # опция max_matches для Manticore
CHECKPOINT_FILE = "batch_checkpoint.json"
RESULTS_DIR = Path("batch_results")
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


class BatchProcessor:
    """Пакетная обработка документов с сохранением результатов"""
    
    def __init__(self, min_score=0.5, include_positions=False):
        self.min_score = min_score
        self.include_positions = include_positions
        self.stats = {
            'processed': 0,
            'total_tokens': 0,
            'total_windows': 0,
            'docs_split': 0,
            'entities_found': 0,
            'entities_by_type': {
                'LOC': 0, 'PER': 0, 'ORG': 0, 'MISC': 0
            },
            'processing_time': 0,
            'start_time': time.time()
        }
        logger.info(f"BatchProcessor инициализирован: min_score={min_score}, include_positions={include_positions}")
    
    def process_document(self, doc_id: int, text: str) -> Dict[str, Any]:
        """Обрабатывает один документ и возвращает результат"""
        if not text or not text.strip():
            return {
                'doc_id': doc_id,
                'entities': {'LOC': [], 'PER': [], 'ORG': [], 'MISC': []},
                'total': 0,
                'tokens': 0,
                'windows': 0,
                'split': False,
                'time_ms': 0
            }
        
        start_time = time.time()
        
        # Используем существующую функцию из extractor.py
        result = extract_entities_compact(
            text, 
            min_score=self.min_score,
            include_positions=self.include_positions
        )
        
        # Дополнительная статистика
        token_count = count_tokens(text)
        
        proc_time = (time.time() - start_time) * 1000
        
        # Обновляем статистику
        self.stats['processed'] += 1
        self.stats['total_tokens'] += token_count
        self.stats['entities_found'] += result.total
        self.stats['processing_time'] += proc_time / 1000  # в секунды
        
        for etype, entities in result.entities.items():
            self.stats['entities_by_type'][etype] += len(entities)
        
        return {
            'doc_id': doc_id,
            'entities': {
                etype: [{'text': e.text, 'confidence': e.confidence} for e in entities]
                for etype, entities in result.entities.items()
            },
            'total': result.total,
            'tokens': token_count,
            'time_ms': round(proc_time, 2)
        }
    
    def process_batch(self, rows: List[Dict]) -> List[Dict]:
        """Обрабатывает батч документов"""
        results = []
        for row in rows:
            result = self.process_document(row['id'], row['content'])
            results.append(result)
        return results
    
    def get_stats(self):
        """Возвращает текущую статистику"""
        elapsed = time.time() - self.stats['start_time']
        stats = self.stats.copy()
        stats['elapsed_time'] = round(elapsed, 2)
        if self.stats['processed'] > 0:
            stats['avg_time_per_doc'] = round(
                self.stats['processing_time'] / self.stats['processed'] * 1000, 2
            )  # в миллисекундах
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


def save_results_batch(results: List[Dict], batch_num: int, format='json'):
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
        df = pd.DataFrame(flat_results)
        filename = RESULTS_DIR / f'batch_{batch_num:06d}_{timestamp}.parquet'
        df.to_parquet(filename, index=False)
    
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
    parser = argparse.ArgumentParser(description='Пакетная обработка документов из Manticore')
    parser.add_argument('--resume', action='store_true', help='Возобновить с последнего чекпоинта')
    parser.add_argument('--limit', type=int, help='Ограничить количество обрабатываемых документов (для теста)')
    parser.add_argument('--format', choices=['json', 'parquet'], default='parquet', 
                       help='Формат сохранения результатов (по умолчанию parquet)')
    parser.add_argument('--min-score', type=float, default=0.5, help='Минимальный порог уверенности')
    parser.add_argument('--include-positions', action='store_true', help='Сохранять позиции в тексте')
    args = parser.parse_args()
    
    logger.info("=" * 60)
    logger.info("🚀 ЗАПУСК ПАКЕТНОЙ ОБРАБОТКИ")
    logger.info("=" * 60)
    logger.info(f"Параметры: resume={args.resume}, limit={args.limit}, format={args.format}")
    logger.info(f"min_score={args.min_score}, include_positions={args.include_positions}")
    
    # Инициализация
    reader = ManticoreReader()
    processor = BatchProcessor(min_score=args.min_score, include_positions=args.include_positions)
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
            # Восстанавливаем статистику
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
            
            for batch in reader.scan_by_id(start_id=start_id):
                # Обрабатываем батч
                results = processor.process_batch(batch)
                all_results.extend(results)
                
                # Сохраняем батч
                filename = save_results_batch(results, batch_counter, format=args.format)
                
                # Обновляем прогресс
                pbar.update(len(batch))
                pbar.set_postfix({
                    'batch': batch_counter,
                    'entities': processor.stats['entities_found'],
                    'time/doc': f"{processor.stats['processing_time']/processor.stats['processed']*1000:.1f}ms"
                })
                
                # Сохраняем чекпоинт после каждого батча
                last_id = batch[-1]['id']
                checkpoint.save(last_id, processor.stats['processed'], processor.stats)
                
                # Принудительная сборка мусора
                if batch_counter % 10 == 0:
                    gc.collect()
                
                batch_counter += 1
                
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
        
        # Финальная статистика
        stats = processor.get_stats()
        stats_file = save_final_stats(stats, total_docs)
        
        logger.info("=" * 60)
        logger.info("📊 ИТОГОВАЯ СТАТИСТИКА")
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
            logger.info("✅ Пакетная обработка полностью завершена")


if __name__ == "__main__":
    main()