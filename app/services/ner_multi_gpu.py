#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
NER модель с поддержкой нескольких GPU
"""

import logging
import torch
import torch.nn as nn
from transformers import pipeline, AutoModelForTokenClassification, AutoTokenizer
from app.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

class MultiGPUModel:
    """NER модель с поддержкой нескольких GPU"""
    
    def __init__(self, device_ids=None):
        self.model_name = settings.model_name
        
        if device_ids is None:
            # По умолчанию используем все доступные GPU
            self.device_ids = list(range(torch.cuda.device_count()))
        else:
            self.device_ids = device_ids
        
        self.num_gpus = len(self.device_ids)
        logger.info(f"🖥️  Доступно GPU: {torch.cuda.device_count()}")
        logger.info(f"🎯 Используем GPU: {self.device_ids}")
        
        # Загружаем модель и токенизатор
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForTokenClassification.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16
        )
        
        # Распределяем модель по GPU
        if self.num_gpus > 1:
            self.model = nn.DataParallel(self.model, device_ids=self.device_ids)
            self.model = self.model.cuda()
            self.main_device = f'cuda:{self.device_ids[0]}'
            logger.info(f"✅ Модель распределена по {self.num_gpus} GPU")
        else:
            self.model = self.model.cuda(self.device_ids[0])
            self.main_device = f'cuda:{self.device_ids[0]}'
            logger.info(f"✅ Модель загружена на {self.main_device}")
        
        self.model.eval()
        
        # Создаём pipeline для удобства
        # ВАЖНО: pipeline не поддерживает DataParallel напрямую,
        # поэтому будем использовать прямой вызов model
        logger.info(f"✅ MultiGPU модель готова")
        
        # Информация о памяти
        for device_id in self.device_ids:
            memory = torch.cuda.memory_allocated(device_id) / 1e9
            total = torch.cuda.get_device_properties(device_id).total_memory / 1e9
            logger.info(f"   GPU {device_id}: {memory:.2f} GB / {total:.2f} GB")
    
    def forward_batch(self, texts, batch_size=None):
        """
        Прямой проход модели для батча текстов
        
        Args:
            texts: список текстов
            batch_size: размер батча (если None, используем settings.batch_size)
        
        Returns:
            список результатов для каждого текста
        """
        if batch_size is None:
            batch_size = settings.batch_size
        
        all_results = []
        
        # Разбиваем на подбатчи для токенизации
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            
            # Токенизация
            inputs = self.tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=settings.max_tokens
            )
            
            # Переносим на устройство
            inputs = {k: v.cuda(self.device_ids[0]) for k, v in inputs.items()}
            
            # Прямой проход
            with torch.no_grad():
                outputs = self.model(**inputs)
            
            # Получаем предсказания
            logits = outputs.logits
            predictions = torch.argmax(logits, dim=-1)
            probabilities = torch.softmax(logits, dim=-1)
            
            # Конвертируем в формат, похожий на pipeline
            for batch_idx, (input_ids, pred_seq, prob_seq) in enumerate(
                zip(inputs['input_ids'], predictions, probabilities)
            ):
                tokens = self.tokenizer.convert_ids_to_tokens(input_ids)
                offsets = inputs.get('offset_mapping', [None] * len(batch_texts))[batch_idx]
                
                doc_results = []
                for token_idx, (token, pred_id, probs) in enumerate(zip(tokens, pred_seq, prob_seq)):
                    if token in ['<s>', '</s>', '<pad>']:
                        continue
                    
                    # Получаем метку из id2label
                    label = self.model.module.config.id2label[pred_id.item()] if hasattr(self.model, 'module') else self.model.config.id2label[pred_id.item()]
                    
                    # Получаем позиции в тексте
                    if offsets is not None and token_idx < len(offsets):
                        start, end = offsets[token_idx].tolist()
                    else:
                        start, end = 0, 0
                    
                    doc_results.append({
                        'word': token,
                        'entity': label,
                        'score': float(probs[pred_id].item()),
                        'start': start,
                        'end': end,
                        'index': token_idx
                    })
                
                all_results.append(doc_results)
        
        return all_results
    
    def is_ready(self) -> bool:
        """Проверка готовности модели"""
        return self.model is not None

# Глобальный экземпляр
ner_model_multi = MultiGPUModel()