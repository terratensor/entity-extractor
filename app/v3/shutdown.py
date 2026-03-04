#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Graceful shutdown для корректного завершения
(точная копия класса GracefulShutdown из app/batch_processor_v3.py)
"""

import signal
import logging
import time

logger = logging.getLogger(__name__)


class GracefulShutdown:
    """Обработчик сигналов для корректного завершения"""

    def __init__(self):
        self.shutdown_flag = False
        self.processor = None
        self.reader = None

        # Регистрируем обработчики сигналов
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