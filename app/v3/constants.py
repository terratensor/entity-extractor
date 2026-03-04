#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Константы для пакетной обработки v3
(точная копия из app/batch_processor_v3.py)
"""

from pathlib import Path
from app.config import get_settings

settings = get_settings()

# Константы
TABLE_NAME = "library2026"  # таблица в Manticore
BATCH_SIZE = 1000  # документов за раз из Manticore
DOC_BATCH_SIZE = settings.document_batch_size
CHECKPOINT_FILE = "batch_checkpoint_v3.json"
RESULTS_DIR = Path("batch_results_v3")