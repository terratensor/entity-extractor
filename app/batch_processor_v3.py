#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Версия 3.0 - МУЛЬТИ-GPU пакетная обработка всех документов из Manticore
Использует оба GPU (RTX 5060 Ti + RTX 3060) для параллельной обработки

Запуск: python -m app.batch_processor_v3 [--resume] [--limit N] [--gpu-ids 0,1]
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
import threading
from queue import Queue
from concurrent.futures import ThreadPoolExecutor

import pymysql
import pymysql.cursors
import pandas as pd
import numpy as np
from tqdm import tqdm

from app.config import get_settings
from app.services.ner_multi_gpu import ner_model_multi
from app.services.sliding_window import count_tokens

from app.v3.readers import ManticoreReader
from app.v3.checkpoint import CheckpointManager
from app.v3.shutdown import GracefulShutdown
from app.v3.processors import MultiGPUProcessor

import signal
import sys

# Константы
from app.v3.constants import BATCH_SIZE, DOC_BATCH_SIZE, CHECKPOINT_FILE, RESULTS_DIR
RESULTS_DIR.mkdir(exist_ok=True)

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('batch_processor_v3.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)
settings = get_settings()


def save_results_batch(results: List[Dict], batch_num: int, format='json'):
    """Сохраняет результаты батча в файл"""
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    if format == 'json':
        filename = RESULTS_DIR / f'batch_{batch_num:06d}_{timestamp}.json'
        
        # Упрощаем для JSON (убираем несериализуемые типы)
        simple_results = []
        for r in results:
            simple_results.append({
                'doc_id': r['doc_id'],
                'total': r['total'],
                'entities': {
                    etype: [
                        {
                            'text': e['text'],
                            'confidence': round(e.get('confidence', 0.5), 4),
                            'type': e['type']
                        } for e in entities
                    ]
                    for etype, entities in r['entities'].items()
                }
            })
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(simple_results, f, ensure_ascii=False, indent=2)
        
        logger.debug(f"Батч {batch_num} сохранён: {filename}")
        return filename
    
    elif format == 'parquet':
        # Конвертируем в плоскую структуру для Parquet
        flat_results = []
        for r in results:
            for etype, entities in r['entities'].items():
                for e in entities:
                    flat_results.append({
                        'doc_id': r['doc_id'],
                        'entity_type': etype,
                        'entity_text': e['text'],
                        'confidence': round(e.get('confidence', 0.5), 4),
                        'doc_total': r['total']
                    })
        
        if flat_results:
            df = pd.DataFrame(flat_results)
            filename = RESULTS_DIR / f'batch_{batch_num:06d}_{timestamp}.parquet'
            df.to_parquet(filename, index=False)
            logger.debug(f"Батч {batch_num} сохранён: {filename}")
            return filename
    
    return None


def save_final_stats(stats: Dict, total_docs: int):
    """Сохраняет итоговую статистику"""
    stats['total_docs_in_db'] = total_docs
    stats['completion_percent'] = round(stats['processed'] / total_docs * 100, 2) if total_docs else 0
    stats['timestamp'] = datetime.now().isoformat()
    
    filename = RESULTS_DIR / f'final_stats_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    
    return filename


class GracefulShutdown:
    """Обработчик сигналов для корректного завершения"""
    
    def __init__(self):
        self.shutdown_flag = False
        self.processor = None
        self.reader = None
        
        # Регистрируем обработчики сигналов
        # signal.signal(signal.SIGINT, self.signal_handler)
        signal.signal(signal.SIGTERM, self.signal_handler)
    
    def signal_handler(self, signum, frame):
        """Обработчик сигналов - только устанавливает флаг"""
        signal_name = 'SIGINT' if signum == signal.SIGINT else 'SIGTERM'
        logger.warning(f"\n⚠️  Получен сигнал {signal_name}, завершаем текущий батч...")
        self.shutdown_flag = True
    
    def set_components(self, processor, reader):
        """Устанавливаем компоненты для очистки"""
        self.processor = processor
        self.reader = reader
    
    def cleanup(self):
        """Очистка при выходе - вызывается явно"""
        if self.processor:
            logger.info("🛑 Останавливаем процессор...")
            self.processor.stop()
        if self.reader:
            logger.info("🔌 Закрываем соединение с Manticore...")
            try:
                self.reader.close()
            except Exception as e:
                logger.debug(f"Соединение уже закрыто: {e}")


# Упрощённая версия для быстрого старта
def main():
    parser = argparse.ArgumentParser(description='Мульти-GPU пакетная обработка v3')
    parser.add_argument('--limit', type=int, help='Ограничить количество документов (если не указан - все)')
    parser.add_argument('--gpu-ids', type=str, default='0,1', help='ID GPU через запятую')
    parser.add_argument('--format', choices=['json', 'parquet'], default='parquet', 
                       help='Формат сохранения результатов')
    parser.add_argument('--resume', action='store_true', help='Возобновить с последнего чекпоинта')
    parser.add_argument('--min-score', type=float, default=0.5, help='Минимальный порог уверенности')
    parser.add_argument('--include-positions', action='store_true', help='Сохранять позиции в тексте')
    args = parser.parse_args()
    
    gpu_ids = [int(x) for x in args.gpu_ids.split(',')]
    
    logger.info("=" * 60)
    logger.info("🚀 ЗАПУСК МУЛЬТИ-GPU ОБРАБОТКИ v3")
    logger.info("=" * 60)
    logger.info(f"GPU IDs: {gpu_ids}")
    logger.info(f"Лимит: {args.limit if args.limit else 'ВСЕ ДОКУМЕНТЫ'}")
    logger.info(f"Формат: {args.format}")
    logger.info(f"Resume: {args.resume}")
    logger.info(f"Min score: {args.min_score}")
    logger.info(f"Include positions: {args.include_positions}")
    
    # Инициализация компонентов
    reader = ManticoreReader()
    processor = MultiGPUProcessor(
        gpu_ids=gpu_ids,
        min_score=args.min_score,
        include_positions=args.include_positions
    )
    
    # Инициализация graceful shutdown
    shutdown = GracefulShutdown()
    shutdown.set_components(processor, reader)
    
    checkpoint = CheckpointManager(CHECKPOINT_FILE)
    
    # Общее количество документов
    total_docs = reader.get_total_count()
    logger.info(f"📊 Всего документов в БД: {total_docs:,}")
    
    # Определяем начальную позицию
    start_id = 0
    initial_processed = 0
    
    if args.resume:
        cp = checkpoint.load()
        if cp:
            start_id = cp['last_id']
            initial_processed = cp['processed']
            # Восстанавливаем статистику
            if 'stats' in cp:
                processor.stats = cp['stats']
                processor.stats['start_time'] = time.time()
            logger.info(f"🔄 Возобновление с ID > {start_id} (обработано ранее: {initial_processed})")
    
    # Определяем целевое количество документов
    if args.limit:
        target = args.limit
        logger.info(f"🎯 Режим ограничения: будет обработано {target} документов")
    else:
        target = total_docs
        logger.info(f"🎯 Режим полной обработки: будет обработано {target:,} документов")
    
    # Обработка
    processed = initial_processed
    start_time = time.time()
    batch_counter = 0
    all_results = []
    
    try:
        with tqdm(total=target, initial=processed, desc="Обработка") as pbar:
            for batch in reader.scan_by_id(start_id=start_id):
                # Проверяем флаг завершения
                if shutdown.shutdown_flag:
                    logger.info("⏸️  Получен сигнал завершения, останавливаемся...")
                    break
                
                if processed >= target:
                    break
                
                # Берём только до лимита
                need = target - processed
                batch = batch[:need]
                
                # Преобразуем в формат для процессора
                docs = [{'id': row['id'], 'text': row['content']} for row in batch]
                
                # Обрабатываем параллельно на всех GPU
                results = processor.process_batch_parallel(docs)
                all_results.extend(results)
                
                # Сохраняем каждые 100 документов
                if len(all_results) >= 100:
                    save_results_batch(all_results, batch_counter, format=args.format)
                    all_results = []
                    batch_counter += 1
                    
                    # Сохраняем чекпоинт
                    last_id = batch[-1]['id']
                    checkpoint.save(last_id, processor.stats['processed'], processor.stats)
                
                processed += len(batch)
                pbar.update(len(batch))
                pbar.set_postfix({
                    'entities': processor.stats['entities_found'],
                    'speed': f"{processed/(time.time()-start_time):.1f}doc/s"
                })
    
    except KeyboardInterrupt:
        logger.warning("\n⚠️  Получен Ctrl+C, сохраняем чекпоинт...")
        # Чекпоинт сохранится ниже
    
    finally:
        # Сохраняем остаток
        if all_results:
            save_results_batch(all_results, batch_counter, format=args.format)
            # Сохраняем финальный чекпоинт
            if 'last_id' in locals() and batch:
                checkpoint.save(last_id, processor.stats['processed'], processor.stats)
        
        # Финальная статистика
        stats = processor.get_stats()
        stats_file = save_final_stats(stats, total_docs)
        
        logger.info("=" * 60)
        logger.info("📊 ИТОГОВАЯ СТАТИСТИКА v3")
        logger.info("=" * 60)
        logger.info(f"Обработано документов: {stats['processed']:,}")
        logger.info(f"Всего токенов: {stats['total_tokens']:,}")
        logger.info(f"Всего сущностей: {stats['entities_found']:,}")
        logger.info(f"  LOC: {stats['entities_by_type']['LOC']:,}")
        logger.info(f"  PER: {stats['entities_by_type']['PER']:,}")
        logger.info(f"  ORG: {stats['entities_by_type']['ORG']:,}")
        logger.info(f"  MISC: {stats['entities_by_type']['MISC']:,}")
        logger.info(f"Скорость: {stats['docs_per_second']:.2f} док/сек")
        logger.info(f"Общее время: {stats['elapsed_time']:.2f} сек")
        logger.info(f"📁 Результаты сохранены в {RESULTS_DIR}/")
        logger.info(f"📊 Статистика: {stats_file}")
        
        # Очищаем чекпоинт если обработаны все документы
        if stats['processed'] >= target:
            checkpoint.clear()
            logger.info("✅ Пакетная обработка v3 полностью завершена")
        
        # Корректное завершение
        processor.stop()
        reader.close()
        logger.info("👋 Сервис завершён")

# В самом конце main(), после всего
if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("\n👋 Программа завершена пользователем")
    except Exception as e:
        logger.error(f"❌ Необработанная ошибка: {e}", exc_info=True)
    finally:
        logger.info("✅ Выход")