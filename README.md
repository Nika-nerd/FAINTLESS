# FAINTLESS

> **ILMUcode: Jom Bina Hackathon (1–8 декабря 2026)**
> Эволюция прототипа **FAINT** в строгий конвейер превращения лекционных слайдов и аудиозаписей в структурированные конспекты, глоссарий, экзаменационные ловушки и мини-квизы.

## Архитектура репозитория

```text
FAINTLESS/
├── backend/
│   ├── __init__.py
│   ├── main.py           # FastAPI-приложение и REST API (/health, /api/lectures, /api/lectures/{id})
│   ├── schemas.py        # Строгие Pydantic v2 контракты результата обработки лекции
│   ├── storage.py        # Локальное SQLite-хранилище истории конспектов (WAL)
│   ├── parsers.py        # Интерфейс парсинга слайдов (PDF / PPTX)
│   ├── transcriber.py    # Интерфейс транскрибации аудио лекции
│   ├── llm_client.py     # Интерфейс LLM-синтеза конспекта
│   └── pdf_exporter.py   # Интерфейс экспорта конспекта в PDF
├── frontend/
│   ├── index.html        # Базовый веб-интерфейс (контрастный navy + пурпурно-розовые акценты)
│   ├── styles.css
│   └── app.js
├── data/                 # Локальная БД и временные артефакты (игнорируются через data/.gitignore)
├── tests/
│   └── test_stage1.py
├── requirements.txt
└── requirements-dev.txt
```

## Локальный запуск

Требуется **Python 3.11+**.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
uvicorn backend.main:app --reload
```

После запуска интерфейс доступен на `http://127.0.0.1:8000`, OpenAPI-документация — на `http://127.0.0.1:8000/docs`.

## Деплой (Render / Hugging Face Spaces)

- Переменная окружения `FAINTLESS_DB_PATH` позволяет указать путь к SQLite-файлу на постоянном диске (по умолчанию `data/faintless.db`).
- Переменная `FAINTLESS_CORS_ORIGINS` принимает список разрешённых origin через запятую (по умолчанию `*`).
- Команда запуска: `uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000}`.

## Тесты

```bash
pytest tests/test_stage1.py -v
```
