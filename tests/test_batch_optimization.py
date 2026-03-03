#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Тестирование влияния batch_size на производительность
Запуск: python -m tests.test_batch_optimization
"""

import os
import sys
import time
import logging
from typing import List

# Добавляем корневую директорию проекта в путь
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app.services.ner import ner_model
from app.services.extractor import extract_entities_compact

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Тестовые тексты разного размера
TEST_TEXTS = [
    "Москва - столица России. Санкт-Петербург основан Петром Первым.",
    "В поездке по Золотому кольцу мы посетили Суздаль, Владимир и Ярославль.",
    "Байкал - самое глубокое озеро в мире, находится в Сибири.",
    "Я живу в New York, но часто летаю в Москву.",
    "Конференция пройдет в Санкт-Петербурге (St. Petersburg) в June 2024.",
    "Moskva i Sankt-Peterburg - krupneyshiye goroda Rossii.",
    "Как указано в (IV. 109. 2-3), город Сана находится в Йемене.",
]

def test_batch_sizes(batch_sizes: List[int], num_repeats: int = 5):
    """
    Тестирует разные размеры батча
    """
    logger.info("=" * 60)
    logger.info("🧪 ТЕСТИРОВАНИЕ BATCH_SIZE")
    logger.info("=" * 60)
    
    # Сохраняем оригинальное значение
    original_batch_size = ner_model.pipeline._batch_size if hasattr(ner_model.pipeline, '_batch_size') else None
    
    results = []
    
    for batch_size in batch_sizes:
        # Меняем batch_size
        if hasattr(ner_model.pipeline, '_batch_size'):
            ner_model.pipeline._batch_size = batch_size
        
        logger.info(f"\n📊 Тестирование batch_size = {batch_size}")
        
        times = []
        for repeat in range(num_repeats):
            start = time.time()
            
            # Обрабатываем все тексты последовательно
            for text in TEST_TEXTS:
                extract_entities_compact(text)
            
            elapsed = time.time() - start
            times.append(elapsed)
            logger.debug(f"  Повтор {repeat+1}: {elapsed:.3f} сек")
        
        avg_time = sum(times) / len(times)
        docs_per_sec = len(TEST_TEXTS) / avg_time
        results.append({
            'batch_size': batch_size,
            'avg_time': round(avg_time, 3),
            'docs_per_sec': round(docs_per_sec, 2)
        })
    
    # Восстанавливаем оригинальное значение
    if original_batch_size and hasattr(ner_model.pipeline, '_batch_size'):
        ner_model.pipeline._batch_size = original_batch_size
    
    # Вывод результатов
    logger.info("\n" + "=" * 60)
    logger.info("📊 РЕЗУЛЬТАТЫ")
    logger.info("=" * 60)
    logger.info(f"{'batch_size':>10} | {'время (сек)':>12} | {'док/сек':>10}")
    logger.info("-" * 40)
    for r in results:
        logger.info(f"{r['batch_size']:10d} | {r['avg_time']:12.3f} | {r['docs_per_sec']:10.2f}")

def test_batch_processing_vs_sequential():
    """
    Сравнивает обработку по одному vs батчем (экспериментально)
    """
    logger.info("\n" + "=" * 60)
    logger.info("🔄 СРАВНЕНИЕ ПОСЛЕДОВАТЕЛЬНОЙ И БАТЧЕВОЙ ОБРАБОТКИ")
    logger.info("=" * 60)
    
    # Подготовка данных (берем 10 копий тестовых текстов)
    texts = TEST_TEXTS * 10
    logger.info(f"Тестовых документов: {len(texts)}")
    
    # 1. Последовательная обработка (текущий способ)
    start = time.time()
    sequential_results = []
    for text in texts:
        result = extract_entities_compact(text)
        sequential_results.append(result)
    sequential_time = time.time() - start
    
    # 2. Батчевая обработка (прямой вызов pipeline)
    start = time.time()
    batch_results = ner_model.pipeline(texts, batch_size=len(texts))
    batch_time = time.time() - start
    
    logger.info(f"Последовательная обработка: {sequential_time:.3f} сек, {len(texts)/sequential_time:.1f} док/сек")
    logger.info(f"Батчевая обработка (pipeline): {batch_time:.3f} сек, {len(texts)/batch_time:.1f} док/сек")
    logger.info(f"Ускорение: {sequential_time / batch_time:.2f}x")
    
    # Проверяем, что батчевый результат можно обработать
    logger.info(f"Батчевый результат: {len(batch_results)} окон, первое окно содержит {len(batch_results[0]) if batch_results else 0} сущностей")

if __name__ == "__main__":
    # Тестируем разные batch_size
    test_batch_sizes([1, 2, 4, 8, 16, 32])
    
    # Сравниваем подходы
    test_batch_processing_vs_sequential()