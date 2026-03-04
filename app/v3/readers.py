#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Reader для Manticore Search
(точная копия класса ManticoreReader из app/batch_processor_v3.py)
"""

import logging
from typing import List, Dict, Iterator
import pymysql
import pymysql.cursors

from app.v3.constants import BATCH_SIZE, TABLE_NAME

logger = logging.getLogger(__name__)


class ManticoreReader:
    """Чтение документов из Manticore по ID"""
    
    def __init__(self, host='localhost', port=9306, table=TABLE_NAME):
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
                cursor.execute(query, (last_id, batch_size, batch_size))
                rows = cursor.fetchall()
                
                if not rows:
                    break
                
                yield rows
                total_read += len(rows)
                last_id = rows[-1]['id']
    
    def close(self):
        self.conn.close()