#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import logging
import torch
from fastapi import FastAPI, status, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.services.ner import ner_model
from app.services.extractor import extract_toponyms
from app.services.sliding_window import count_tokens, create_sliding_windows
from app.services.extractor import extract_toponyms
from app.models import (
    HealthResponse, 
    ErrorResponse, 
    ExtractRequest, 
    ExtractResponse,
    Toponym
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
    description="Сервис для извлечения топонимов из текста",
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS для доступа из Yii2
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # В продакшене ограничить!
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
    """Извлечение топонимов из текста с автоматическим разбиением длинных текстов"""
    logger.info(f"Получен запрос, текст длиной {len(request.text)} символов")
    
    import time
    start_time = time.time()
    
    # Просто вызываем extract_toponyms, он сам разобьёт если нужно
    toponyms = extract_toponyms(request.text, request.min_score)
    
    proc_time = (time.time() - start_time) * 1000
    
    # Логируем статистику
    token_count = count_tokens(request.text)
    logger.info(f"Токенов: {token_count}, окон: {len(create_sliding_windows(request.text))}")
    
    return ExtractResponse(
        toponyms=toponyms,
        count=len(toponyms),
        time_ms=round(proc_time, 2)
    )

@app.get("/", tags=["root"])
async def root():
    """Корневой эндпоинт"""
    return {
        "service": "entity-extractor",
        "version": "0.1.0",
        "status": "running",
        "endpoints": {
            "health": "/health",
            "extract": "/extract",
            "docs": "/docs"
        }
    }

@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Глобальный обработчик ошибок"""
    logger.error(f"Unhandled error: {exc}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": {
                "type": "internal_error",
                "message": "Internal server error"
            }
        }
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.reload,
        log_level=settings.log_level.lower()
    )