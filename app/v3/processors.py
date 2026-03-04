#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Мульти-GPU процессор для пакетной обработки
(точная копия класса MultiGPUProcessor из app/batch_processor_v3.py)
"""

import logging
import threading
import time
from queue import Queue
from typing import List, Dict, Any, Optional

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from app.config import get_settings
from app.v3.constants import DOC_BATCH_SIZE

logger = logging.getLogger(__name__)
settings = get_settings()


class MultiGPUProcessor:
    """
    Процессор, использующий несколько GPU параллельно.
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
            self.gpu_ids = [0]
        else:
            self.gpu_ids = gpu_ids

        self.num_workers = len(self.gpu_ids)
        logger.info(f"🚀 MultiGPUProcessor инициализирован с {self.num_workers} GPU: {self.gpu_ids}")

        self.task_queue = Queue()
        self.result_queue = Queue()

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

        tokenizer = AutoTokenizer.from_pretrained(settings.model_name)
        model = AutoModelForTokenClassification.from_pretrained(
            settings.model_name,
            torch_dtype=torch.float16
        ).to(device)
        model.eval()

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

                self.result_queue.put((results, worker_stats))

            except Exception as e:
                logger.error(f"Ошибка в рабочем потоке GPU {gpu_id}: {e}")
                self.result_queue.put(([], worker_stats))

    def _process_document_tokens(self, tokens, predictions, original_text, tokenizer):
        """
        Полная версия извлечения сущностей из токенов с правильными пробелами
        """
        id2label = self.model.config.id2label if hasattr(self, 'model') else {}

        inputs = tokenizer(original_text, return_offsets_mapping=True,
                          max_length=settings.max_tokens, truncation=True)
        offsets = inputs['offset_mapping']

        entities = {'LOC': [], 'PER': [], 'ORG': [], 'MISC': []}

        i = 0
        while i < len(tokens):
            token = tokens[i]

            if token in ['<s>', '</s>', '<pad>'] or i >= len(offsets):
                i += 1
                continue

            pred_id = predictions[i].item() if hasattr(predictions[i], 'item') else predictions[i]
            label = id2label.get(pred_id, 'O')

            if label == 'O' or label.startswith('I-'):
                i += 1
                continue

            if label.startswith('B-'):
                start_idx = i
                entity_tokens = [token]
                j = i + 1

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

                if offsets and start_idx < len(offsets) and j-1 < len(offsets):
                    start_pos = offsets[start_idx][0]
                    end_pos = offsets[j-1][1]
                    full_text = original_text[start_pos:end_pos]

                    if not full_text or len(full_text) < 2:
                        text_parts = []
                        for t in entity_tokens:
                            word = t.replace('▁', '')
                            if text_parts and not word.startswith(("'", "-", ".")):
                                text_parts.append(' ')
                            text_parts.append(word)
                        full_text = ''.join(text_parts)
                else:
                    text_parts = []
                    for t in entity_tokens:
                        word = t.replace('▁', '')
                        if text_parts and not word.startswith(("'", "-", ".")):
                            text_parts.append(' ')
                        text_parts.append(word)
                    full_text = ''.join(text_parts)

                full_text = ' '.join(full_text.split())

                entity_type = label[2:] if label.startswith(('B-', 'I-')) else label
                if entity_type not in entities:
                    entity_type = 'MISC'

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
        """Распределяет документы по GPU и собирает результаты"""
        if not documents:
            return []

        from app.services.sliding_window import count_tokens
        total_tokens = sum(count_tokens(doc['text']) for doc in documents)

        chunk_size = max(1, len(documents) // self.num_workers)
        chunks = []

        for i in range(0, len(documents), chunk_size):
            chunk = documents[i:i+chunk_size]
            doc_ids = [d['id'] for d in chunk]
            texts = [d['text'] for d in chunk]
            chunks.append((doc_ids, texts))

        for chunk in chunks:
            self.task_queue.put(chunk)

        all_results = []
        batch_stats = {'LOC': 0, 'PER': 0, 'ORG': 0, 'MISC': 0}

        for _ in range(len(chunks)):
            results, worker_stats = self.result_queue.get()
            all_results.extend(results)

            for etype in batch_stats:
                batch_stats[etype] += worker_stats.get(etype, 0)

        with self.stats_lock:
            self.stats['total_tokens'] += total_tokens
            self.stats['processed'] += len(documents)
            total_entities = sum(len(r['entities'][etype]) for r in all_results for etype in r['entities'])
            self.stats['entities_found'] += total_entities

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