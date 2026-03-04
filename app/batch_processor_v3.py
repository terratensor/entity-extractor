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

import signal
import sys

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

# Константы
BATCH_SIZE = 1000  # документов за раз из Manticore
DOC_BATCH_SIZE = settings.document_batch_size  # сколько документов отправляем в модель за раз
MAX_MATCHES = 100000  # опция max_matches для Manticore
CHECKPOINT_FILE = "batch_checkpoint_v3.json"
RESULTS_DIR = Path("batch_results_v3")
RESULTS_DIR.mkdir(exist_ok=True)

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


class ManticoreReader:
    """Чтение документов из Manticore по ID"""
    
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
        with self.conn.cursor() as cursor:
            cursor.execute(f"SELECT COUNT(*) as cnt FROM {self.table}")
            result = cursor.fetchone()
            return result['cnt'] if result else 0
    
    def scan_by_id(self, start_id=0, batch_size=BATCH_SIZE):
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
                    break
                
                yield rows
                total_read += len(rows)
                last_id = rows[-1]['id']
    
    def close(self):
        self.conn.close()


# ======================================================================
# МУЛЬТИ-GPU ПРОЦЕССОР
# Использует ThreadPoolExecutor для параллельной обработки на разных GPU
# ======================================================================

class MultiGPUProcessor:
    """
    Процессор, использующий несколько GPU параллельно.
    
    Как это работает:
    1. Создаём пул потоков (по одному на GPU)
    2. Каждый поток работает со своей копией модели на своём GPU
    3. Документы распределяются между потоками
    """
    
    ENTITY_GROUP_MAP = {
        'B-LOC': 'LOC', 'I-LOC': 'LOC',
        'B-PER': 'PER', 'I-PER': 'PER',
        'B-ORG': 'ORG', 'I-ORG': 'ORG',
        'B-MISC': 'MISC', 'I-MISC': 'MISC'
    }
    
    def __init__(self, min_score=0.5, include_positions=False, gpu_ids=None):
        self.min_score = min_score
        self.include_positions = include_positions
        
        if gpu_ids is None:
            self.gpu_ids = [0]  # по умолчанию только GPU 0
        else:
            self.gpu_ids = gpu_ids
        
        self.num_workers = len(self.gpu_ids)
        logger.info(f"🚀 MultiGPUProcessor инициализирован с {self.num_workers} GPU: {self.gpu_ids}")
        
        # Очереди для распределения работы
        self.task_queue = Queue()
        self.result_queue = Queue()
        
        # Запускаем рабочие потоки
        self.workers = []
        for gpu_id in self.gpu_ids:
            worker = threading.Thread(
                target=self._worker_thread,
                args=(gpu_id,),
                daemon=True
            )
            worker.start()
            self.workers.append(worker)
        
        self.stats = {
            'processed': 0,
            'total_tokens': 0,
            'entities_found': 0,
            'entities_by_type': {'LOC': 0, 'PER': 0, 'ORG': 0, 'MISC': 0},
            'processing_time': 0,
            'start_time': time.time()
        }
        self.stats_lock = threading.Lock()
    
    def _worker_thread(self, gpu_id):
        """Рабочий поток для конкретного GPU"""
        logger.info(f"  Запуск рабочего потока для GPU {gpu_id}")
        
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer
        
        device = f'cuda:{gpu_id}'
        
        # Загружаем модель на этот GPU
        tokenizer = AutoTokenizer.from_pretrained(settings.model_name)
        model = AutoModelForTokenClassification.from_pretrained(
            settings.model_name,
            torch_dtype=torch.float16
        ).to(device)
        model.eval()
        
        # Сохраняем модель для использования в _process_document_tokens
        self.model = model
        self.tokenizer = tokenizer
        
        while True:
            task = self.task_queue.get()
            if task is None:
                break
            
            doc_ids, texts = task
            worker_stats = {'LOC': 0, 'PER': 0, 'ORG': 0, 'MISC': 0}
            
            try:
                inputs = tokenizer(
                    texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=settings.max_tokens
                ).to(device)
                
                with torch.no_grad():
                    outputs = model(**inputs)
                
                predictions = torch.argmax(outputs.logits, dim=-1)
                
                results = []
                for batch_idx, (doc_id, text) in enumerate(zip(doc_ids, texts)):
                    doc_tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'][batch_idx])
                    doc_preds = predictions[batch_idx]
                    
                    entities = self._process_document_tokens(
                        doc_tokens, doc_preds, text, tokenizer
                    )
                    
                    # Подсчитываем статистику для этого документа
                    total = 0
                    for etype, e_list in entities.items():
                        count = len(e_list)
                        total += count
                        worker_stats[etype] += count
                    
                    results.append({
                        'doc_id': doc_id,
                        'entities': entities,
                        'total': total
                    })
                
                # Отправляем результаты и статистику
                self.result_queue.put((results, worker_stats))
                
            except Exception as e:
                logger.error(f"Ошибка в рабочем потоке GPU {gpu_id}: {e}")
                self.result_queue.put(([], worker_stats))

    def _process_document_tokens(self, tokens, predictions, original_text, tokenizer):
        """
        Полная версия извлечения сущностей из токенов с правильными пробелами
        """
        # Получаем метки из модели
        id2label = self.model.config.id2label if hasattr(self, 'model') else {}
        
        # Получаем offset mapping для определения позиций в тексте
        inputs = tokenizer(original_text, return_offsets_mapping=True, max_length=settings.max_tokens, truncation=True)
        offsets = inputs['offset_mapping']
        
        entities = {'LOC': [], 'PER': [], 'ORG': [], 'MISC': []}
        
        i = 0
        while i < len(tokens):
            token = tokens[i]
            
            # Пропускаем спецтокены
            if token in ['<s>', '</s>', '<pad>'] or i >= len(offsets):
                i += 1
                continue
            
            pred_id = predictions[i].item() if hasattr(predictions[i], 'item') else predictions[i]
            label = id2label.get(pred_id, 'O')
            
            if label == 'O' or label.startswith('I-'):
                i += 1
                continue
            
            if label.startswith('B-'):
                # Начало сущности
                start_idx = i
                entity_tokens = [token]
                j = i + 1
                
                # Собираем все I-токены той же сущности
                while j < len(tokens) and j < len(offsets):
                    next_token = tokens[j]
                    if next_token in ['<s>', '</s>', '<pad>']:
                        j += 1
                        continue
                    
                    next_pred = predictions[j].item() if hasattr(predictions[j], 'item') else predictions[j]
                    next_label = id2label.get(next_pred, 'O')
                    
                    if next_label.startswith('I-') and next_label[2:] == label[2:]:
                        entity_tokens.append(next_token)
                        j += 1
                    else:
                        break
                
                # Определяем границы в оригинальном тексте
                if offsets and start_idx < len(offsets) and j-1 < len(offsets):
                    start_pos = offsets[start_idx][0]
                    end_pos = offsets[j-1][1]
                    
                    # Извлекаем текст из оригинала
                    full_text = original_text[start_pos:end_pos]
                    
                    # Если текст пустой или слишком короткий, используем склейку токенов
                    if not full_text or len(full_text) < 2:
                        # Склеиваем токены с пробелами как запасной вариант
                        text_parts = []
                        for t in entity_tokens:
                            word = t.replace('▁', '')
                            if text_parts and not word.startswith(("'", "-", ".")):
                                text_parts.append(' ')
                            text_parts.append(word)
                        full_text = ''.join(text_parts)
                else:
                    # Запасной вариант: склейка токенов
                    text_parts = []
                    for t in entity_tokens:
                        word = t.replace('▁', '')
                        if text_parts and not word.startswith(("'", "-", ".")):
                            text_parts.append(' ')
                        text_parts.append(word)
                    full_text = ''.join(text_parts)
                
                # Очищаем от лишних пробелов
                full_text = ' '.join(full_text.split())
                
                # Определяем тип
                entity_type = label[2:] if label.startswith(('B-', 'I-')) else label
                if entity_type not in entities:
                    entity_type = 'MISC'
                
                # Вычисляем confidence (среднее или минимальное)
                # Для простоты пока 0.9, можно доработать
                
                entities[entity_type].append({
                    'text': full_text,
                    'confidence': 0.9,
                    'type': entity_type
                })
                
                i = j
            else:
                i += 1
        
        return entities
    
    def process_batch_parallel(self, documents: List[Dict[str, Any]]):
        """
        Распределяет документы по GPU и собирает результаты
        """
        if not documents:
            return []
        
        # В начале функции, перед разбиением на чанки
        total_tokens = sum(count_tokens(doc['text']) for doc in documents)

        # Разбиваем документы на чанки по числу GPU
        chunk_size = max(1, len(documents) // self.num_workers)
        chunks = []
        
        for i in range(0, len(documents), chunk_size):
            chunk = documents[i:i+chunk_size]
            doc_ids = [d['id'] for d in chunk]
            texts = [d['text'] for d in chunk]
            chunks.append((doc_ids, texts))
        
        # Отправляем задачи в очередь
        for chunk in chunks:
            self.task_queue.put(chunk)
        
        # Собираем результаты и статистику
        all_results = []
        batch_stats = {'LOC': 0, 'PER': 0, 'ORG': 0, 'MISC': 0}
        
        for _ in range(len(chunks)):
            results, worker_stats = self.result_queue.get()
            all_results.extend(results)
            
            # Собираем статистику со всех воркеров
            for etype in batch_stats:
                batch_stats[etype] += worker_stats.get(etype, 0)
        
        # Обновляем общую статистику
        with self.stats_lock:
            self.stats['total_tokens'] += total_tokens
            self.stats['processed'] += len(documents)
            total_entities = sum(len(r['entities'][etype]) for r in all_results for etype in r['entities'])
            self.stats['entities_found'] += total_entities
            
            # Обновляем статистику по типам
            for etype, count in batch_stats.items():
                self.stats['entities_by_type'][etype] += count
        
        return all_results
    
    def stop(self):
        """Останавливает рабочие потоки"""
        for _ in self.workers:
            self.task_queue.put(None)
        for worker in self.workers:
            worker.join()
    
    def get_stats(self):
        """Возвращает текущую статистику"""
        elapsed = time.time() - self.stats['start_time']
        stats = self.stats.copy()
        stats['elapsed_time'] = round(elapsed, 2)
        if self.stats['processed'] > 0:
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
        logger.info(f"💾 Чекпоинт сохранён: ID > {last_id}, обработано {processed}")
    
    def load(self) -> Optional[Dict]:
        """Загружает последний чекпоинт"""
        if not os.path.exists(self.checkpoint_file):
            return None
        try:
            with open(self.checkpoint_file, 'r', encoding='utf-8') as f:
                checkpoint = json.load(f)
            logger.info(f"📂 Загружен чекпоинт: ID > {checkpoint['last_id']}, "
                       f"обработано {checkpoint['processed']} от {checkpoint['timestamp']}")
            return checkpoint
        except Exception as e:
            logger.error(f"❌ Ошибка загрузки чекпоинта: {e}")
            return None
    
    def clear(self):
        """Удаляет чекпоинт после успешного завершения"""
        if os.path.exists(self.checkpoint_file):
            os.remove(self.checkpoint_file)
            logger.info("🧹 Чекпоинт удалён")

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
    
    checkpoint = CheckpointManager()
    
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