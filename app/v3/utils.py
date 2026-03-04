#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Вспомогательные функции для сохранения результатов
(точная копия из app/batch_processor_v3.py)
"""

import json
import logging
import pandas as pd
from datetime import datetime
from typing import List, Dict, Optional
from pathlib import Path

logger = logging.getLogger(__name__)


def save_results_batch(results: List[Dict], batch_num: int, results_dir: Path, format='json'):
    """Сохраняет результаты батча в файл"""
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    if format == 'json':
        filename = results_dir / f'batch_{batch_num:06d}_{timestamp}.json'
        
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
            filename = results_dir / f'batch_{batch_num:06d}_{timestamp}.parquet'
            df.to_parquet(filename, index=False)
            logger.debug(f"Батч {batch_num} сохранён: {filename}")
            return filename
    
    return None


def save_final_stats(stats: Dict, total_docs: int, results_dir: Path):
    """Сохраняет итоговую статистику"""
    stats['total_docs_in_db'] = total_docs
    stats['completion_percent'] = round(stats['processed'] / total_docs * 100, 2) if total_docs else 0
    stats['timestamp'] = datetime.now().isoformat()
    
    filename = results_dir / f'final_stats_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    
    return filename