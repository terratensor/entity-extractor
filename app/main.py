#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import logging
import torch
from fastapi import FastAPI, status, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.services.ner import ner_model
from app.services.extractor import extract_all_entities
from app.services.sliding_window import count_tokens, create_sliding_windows
from app.models import (
    HealthResponse, 
    ErrorResponse, 
    ExtractRequest, 
    ExtractResponse
)

# Настройка логирования
settings = get_settings()
logging.basicConfig(
    level=getattr(logging, settings.log_level.upper()),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Создаём FastAPI приложение
app = FastAPI(
    title="entity-extractor",
    description="Сервис для извлечения всех типов сущностей (LOC, PER, ORG, MISC) из текста",
    version="0.2.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health", response_model=HealthResponse, tags=["health"])
async def health_check():
    """Проверка состояния сервиса"""
    if not ner_model.is_ready():
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "error": {
                    "type": "service_unavailable",
                    "message": "Model not loaded"
                }
            }
        )
    
    response = {
        "status": "ok",
        "model": ner_model.model_name,
        "device": "cuda" if ner_model.device >= 0 else "cpu"
    }
    
    if ner_model.device >= 0 and torch.cuda.is_available():
        response["gpu_name"] = torch.cuda.get_device_name(0)
        response["vram_gb"] = round(torch.cuda.memory_allocated(0) / 1e9, 2)
    
    return response

@app.post("/extract", response_model=ExtractResponse, tags=["extract"])
async def extract(request: ExtractRequest):
    """Извлечение всех типов сущностей из текста"""
    logger.info(f"📥 Получен запрос, текст длиной {len(request.text)} символов")
    
    # Вызываем новый экстрактор со всеми сущностями
    result = extract_all_entities(request.text, request.min_score)
    
    # Логируем статистику
    token_count = count_tokens(request.text)
    windows = create_sliding_windows(request.text)
    logger.info(f"📊 Токенов: {token_count}, окон: {len(windows)}, время: {result.time_ms}ms")
    logger.info(f"📊 Сущности: LOC={len(result.grouped['LOC'])}, PER={len(result.grouped['PER'])}, ORG={len(result.grouped['ORG'])}, MISC={len(result.grouped['MISC'])}")
    
    return result

@app.get("/", tags=["root"])
async def root():
    """Корневой эндпоинт"""
    return {
        "service": "entity-extractor",
        "version": "0.2.0",
        "description": "Извлечение всех типов сущностей (LOC, PER, ORG, MISC)",
        "status": "running",
        "endpoints": {
            "health": "/health",
            "extract": "/extract (POST)",
            "docs": "/docs"
        }
    }

@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Глобальный обработчик ошибок"""
    logger.error(f"❌ Unhandled error: {exc}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": {
                "type": "internal_error",
                "message": str(exc)
            }
        }
    )

if __name__ == "__main__":
    import uvicorn
    logger.info(f"🚀 Запуск entity-extractor на {settings.host}:{settings.port}")
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.reload,
        log_level=settings.log_level.lower()
    )