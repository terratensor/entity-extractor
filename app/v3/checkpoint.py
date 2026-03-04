#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Менеджер чекпоинтов для возобновления обработки
(точная копия класса CheckpointManager из app/batch_processor_v3.py)
"""

import os
import json
import logging
from datetime import datetime
from typing import Dict, Optional

logger = logging.getLogger(__name__)


class CheckpointManager:
    """Управление чекпоинтами для возобновления обработки"""
    
    def __init__(self, checkpoint_file: str):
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