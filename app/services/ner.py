import logging
import torch
from transformers import pipeline
from app.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

class NERModel:
    """Класс для работы с NER моделью"""
    
    def __init__(self):
        self.model_name = settings.model_name
        self.device = 0 if torch.cuda.is_available() else -1
        
        logger.info(f"Загрузка модели {self.model_name}...")
        logger.info(f"Устройство: {'CUDA' if self.device >= 0 else 'CPU'}")
        logger.info(f"Batch size: {settings.batch_size}")
        
        try:
            # ВАЖНО: используем batch_size из конфига
            self.pipeline = pipeline(
                "ner",
                model=self.model_name,
                tokenizer=self.model_name,
                device=self.device,
                aggregation_strategy=None,
                batch_size=settings.batch_size  # теперь настраивается!
            )
            logger.info("✅ Модель успешно загружена")
            logger.info(f"Режим: потокенная разметка (aggregation_strategy=None)")
            
            if self.device >= 0 and torch.cuda.is_available():
                logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
                logger.info(f"VRAM: {torch.cuda.memory_allocated(0) / 1e9:.2f} GB")
                
        except Exception as e:
            logger.error(f"❌ Ошибка загрузки модели: {e}")
            raise
    
    def is_ready(self) -> bool:
        """Проверка готовности модели"""
        return hasattr(self, 'pipeline') and self.pipeline is not None

# Создаём глобальный экземпляр
ner_model = NERModel()