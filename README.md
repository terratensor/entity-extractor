
# entity-extractor

Сервис для извлечения всех типов сущностей из текста:
- **LOC** - топонимы (города, страны, реки)
- **PER** - имена людей
- **ORG** - организации
- **MISC** - прочие сущности

## API

### `POST /extract`

**Запрос:**
```json
{
  "text": "Текст для анализа",
  "min_score": 0.5
}
```

**Ответ:**
```json
{
  "entities": [...],  // все токены с метками
  "grouped": {         // сгруппировано по типу
    "LOC": [...],
    "PER": [...],
    "ORG": [...],
    "MISC": [...]
  },
  "toponyms": [...],   // обратная совместимость
  "count": 42,
  "time_ms": 123.45
}
```

## Технологии
- XLM-RoBERTa-large NER
- FastAPI
- PyTorch
- Docker + GPU


## 📋 Техническое описание API сервиса `entity-extractor`

### 1. Общая информация

| Параметр | Значение |
|----------|----------|
| **Сервис** | `entity-extractor` |
| **Назначение** | Извлечение именованных сущностей (LOC, PER, ORG, MISC) из текста |
| **Базовый URL** | `http://library-manticore-proxy:1122` (через прокси) |
| **Аутентификация** | X-API-Key в заголовке |
| **Формат** | JSON |

### 2. Эндпоинты

#### `POST /extract`

Извлекает все сущности из переданного текста.

**Заголовки:**
```
X-API-Key: <ключ_доступа>
Content-Type: application/json
```

**Тело запроса:**
```json
{
    "text": "Текст для анализа",
    "min_score": 0.5,           // опционально, порог уверенности (0.0-1.0)
    "include_positions": false   // опционально, добавлять позиции в тексте
}
```

### 3. Формат ответа

```json
{
    "entities": {
        "LOC": [     // топонимы (города, страны, реки и т.д.)
            {
                "text": "Москва",
                "type": "LOC",
                "confidence": 0.999,
                "positions": null  // если include_positions=true
            }
        ],
        "PER": [     // имена людей
            {
                "text": "Иван Петров",
                "type": "PER",
                "confidence": 0.995
            }
        ],
        "ORG": [     // организации
            {
                "text": "ООН",
                "type": "ORG",
                "confidence": 0.998
            }
        ],
        "MISC": [    // прочие сущности
            {
                "text": "Рождество",
                "type": "MISC",
                "confidence": 0.987
            }
        ]
    },
    "total": 42,           // общее количество сущностей
    "time_ms": 156.78      // время обработки в миллисекундах
}
```

### 4. Примеры использования

#### Простой запрос
```bash
curl -X POST http://localhost:1122/extract \
  -H "X-API-Key: ваш_ключ" \
  -H "Content-Type: application/json" \
  -d '{"text": "Москва - столица России. Президент Путин посетил Кремль."}'
```

#### Ответ
```json
{
    "entities": {
        "LOC": [
            {"text": "Москва", "type": "LOC", "confidence": 0.999},
            {"text": "России", "type": "LOC", "confidence": 0.999},
            {"text": "Кремль", "type": "LOC", "confidence": 0.998}
        ],
        "PER": [
            {"text": "Путин", "type": "PER", "confidence": 0.999}
        ],
        "ORG": [],
        "MISC": []
    },
    "total": 4,
    "time_ms": 45.67
}
```

#### С позициями в тексте
```bash
curl -X POST http://localhost:1122/extract \
  -H "X-API-Key: ваш_ключ" \
  -H "Content-Type: application/json" \
  -d '{"text": "Москва - столица России", "include_positions": true}'
```

#### Ответ с позициями
```json
{
    "entities": {
        "LOC": [
            {
                "text": "Москва",
                "type": "LOC",
                "confidence": 0.999,
                "positions": [{"start": 0, "end": 6}]
            },
            {
                "text": "России",
                "type": "LOC",
                "confidence": 0.999,
                "positions": [{"start": 18, "end": 24}]
            }
        ]
    },
    "total": 2,
    "time_ms": 42.34
}
```

### 5. Особенности реализации

- **Автоматическое разбиение** длинных текстов на окна (512 токенов)
- **Скользящее окно** без перекрытия (OVERLAP_RATIO=0) для предотвращения дублей
- **Батчевая обработка** окон для оптимальной производительности GPU
- **Кэширование модели** на диске (первый запрос медленный, далее быстро)

### 6. Возможные ошибки

```json
// 401 Unauthorized
{
    "error": "Invalid API key"
}

// 500 Internal Server Error
{
    "error": {
        "type": "internal_error",
        "message": "Текст ошибки"
    }
}
```

### 7. Рекомендации для UI

- **Подсветка в тексте**: можно использовать поля `positions` для выделения сущностей
- **Фильтрация по типу**: показывать только LOC/PER/ORG по выбору пользователя
- **Сортировка по уверенности**: наиболее достоверные сущности сверху
- **Debouncing**: не отправлять запрос на каждое нажатие клавиши
- **Индикация загрузки**: учитывать время ответа (обычно 20-200ms)


# entity-extractor

Сервис для извлечения именованных сущностей (LOC, PER, ORG, MISC) из текста.

## Быстрый старт

### Установка

```bash
# Клонировать репозиторий
git clone <url>
cd entity-extractor

# Создать виртуальное окружение (или использовать существующее)
python -m venv venv
source venv/bin/activate

# Установить зависимости
pip install -r requirements/base.txt
```

### Запуск HTTP сервиса

```bash
# Локально
python -m app.main

# В Docker с GPU
docker-compose up -d
```

## 🚀 Пакетная обработка (три версии)

### Версия 1 (базовая) - 13.5 док/сек
```bash
# Тест на 1000 документов
python -m app.batch_processor --limit 1000

# Полная обработка
python -m app.batch_processor

# С возобновлением после остановки
python -m app.batch_processor --resume
```
Результаты: `batch_results/` (JSON/Parquet)

### Версия 2 (оптимизированная) - 25.7 док/сек
```bash
# Тест на 1000 документов
python -m app.batch_processor_v2 --limit 1000

# С изменением размера батча
python -m app.batch_processor_v2 --limit 1000 --doc-batch 32

# Полная обработка в Parquet
python -m app.batch_processor_v2 --format parquet

# С сохранением позиций для подсветки в UI
python -m app.batch_processor_v2 --include-positions
```
Результаты: `batch_results_v2/`

### Версия 3 (мульти-GPU) - 70+ док/сек ⚡
```bash
# Использовать оба GPU (RTX 5060 Ti + RTX 3060)
python -m app.batch_processor_v3 --limit 1000 --gpu-ids 0,1

# Только GPU 0
python -m app.batch_processor_v3 --limit 1000 --gpu-ids 0

# Только GPU 1
python -m app.batch_processor_v3 --limit 1000 --gpu-ids 1

# Полная обработка на двух GPU
python -m app.batch_processor_v3 --format parquet --gpu-ids 0,1

# С возобновлением
python -m app.batch_processor_v3 --resume --gpu-ids 0,1
```
Результаты: `batch_results_v3/`

## 📊 Сравнение версий

| Версия | Док/сек | Время на 38M | Особенности |
|--------|---------|--------------|-------------|
| v1 | 13.5 | 32.5 дня | Базовая, стабильная |
| v2 | 25.7 | 17.1 дня | Оптимизированный batch |
| **v3** | **70.0** | **6.3 дня** | **Два GPU, максимальная скорость** |

## 📁 Форматы результатов

### JSON
```json
{
  "doc_id": 12345,
  "total": 42,
  "entities": {
    "LOC": [{"text": "Москва", "confidence": 0.999, "type": "LOC"}],
    "PER": [{"text": "Иван Петров", "confidence": 0.995, "type": "PER"}],
    "ORG": [{"text": "ООН", "confidence": 0.998, "type": "ORG"}],
    "MISC": []
  }
}
```

### Parquet (рекомендуется)
Плоская структура для аналитики:
- `doc_id`, `entity_type`, `entity_text`, `confidence`

## 🔧 Параметры командной строки

Общие для всех версий:
- `--limit N` - обработать только N документов (для теста)
- `--format [json|parquet]` - формат сохранения
- `--min-score 0.5` - порог уверенности
- `--include-positions` - сохранять позиции в тексте

Специфичные:
- v2: `--doc-batch 32` - размер батча документов
- v3: `--gpu-ids 0,1` - какие GPU использовать

## 💡 Советы

1. **Для тестирования** используйте `--limit 1000`
2. **Для production** запускайте v3 с `--format parquet`
3. **Чекпоинты** позволяют возобновить обработку после остановки
4. **Мониторинг** смотрите логи в `batch_processor_v3.log`
