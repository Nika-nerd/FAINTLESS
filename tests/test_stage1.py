"""Stage 1 verification tests for FAINTLESS schemas, storage, API, and interfaces."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.llm_client import LectureLLMClient, LectureSynthesisInput
from backend.main import create_app
from backend.parsers import SlideParser
from backend.pdf_exporter import LecturePDFExporter
from backend.schemas import LecturePayload, NoteBlock, QuizQuestion
from backend.storage import LectureStorage
from backend.transcriber import AudioTranscriber


def build_sample_payload(title: str = "  Градиентный спуск и регуляризация  ") -> dict[str, Any]:
    """Construct a valid LecturePayload dictionary for tests."""
    return {
        "title": title,
        "tldr": "Разбираем скорость сходимости SGD и роль L2-регуляризации.",
        "source": {
            "slides_filename": "lecture_03.pdf",
            "slides_format": "pdf",
            "slide_count": 24,
            "audio_filename": "lecture_03.m4a",
            "audio_duration_seconds": 3120.5,
            "language": "ru",
            "course_name": "Машинное обучение",
            "lecturer": "Д-р Ахмад",
        },
        "blocks": [
            {
                "heading": "Градиентный спуск",
                "summary": "Обновление весов в направлении антиградиента функции потерь.",
                "key_points": [
                    "Выбор learning rate влияет на стабильность сходимости",
                    "Липшицева непрерывность градиента задаёт верхнюю границу шага",
                ],
                "slide_refs": [3, 4],
                "image_refs": ["slide_04_loss_surface.png"],
                "latex_formulas": [r"\theta_{t+1} = \theta_t - \eta \nabla L(\theta_t)"],
            }
        ],
        "glossary": [
            {
                "term": "Learning rate",
                "definition": "Гиперпараметр, определяющий размер шага вдоль антиградиента.",
                "slide_or_context": "Слайд 4, введение в оптимизацию",
            }
        ],
        "exam_traps": [
            {
                "trap": "Путаница между L1 и L2-регуляризацией при отборе признаков.",
                "why_it_matters": "Только L1 даёт разреженные веса за счёт ромбовидной области ограничений.",
                "slide_refs": [15],
            }
        ],
        "quiz": [
            {
                "question": "Что произойдёт при слишком большом learning rate?",
                "options": [
                    "Алгоритм может расходиться или осциллировать",
                    "Веса гарантированно занулятся",
                ],
                "correct_index": 0,
                "explanation": "Слишком большой шаг перепрыгивает минимум и увеличивает функцию потерь.",
            }
        ],
    }


def test_schema_valid_payload_strips_whitespace() -> None:
    payload = LecturePayload.model_validate(build_sample_payload())
    assert payload.title == "Градиентный спуск и регуляризация"
    assert payload.source.slides_format == "pdf"
    assert payload.blocks[0].slide_refs == [3, 4]


def test_schema_rejects_extra_fields() -> None:
    raw = build_sample_payload()
    raw["unexpected_field"] = "nope"
    with pytest.raises(ValidationError):
        LecturePayload.model_validate(raw)


def test_quiz_question_validates_bounds_and_options() -> None:
    with pytest.raises(ValidationError):
        QuizQuestion(
            question="Вопрос?",
            options=["Вариант A", "Вариант B"],
            correct_index=2,
            explanation="Индекс вне диапазона.",
        )

    with pytest.raises(ValidationError):
        QuizQuestion(
            question="Вопрос?",
            options=["Только один вариант"],
            correct_index=0,
            explanation="Нужно минимум 2 варианта.",
        )


def test_note_block_rejects_non_positive_slide_refs() -> None:
    with pytest.raises(ValidationError):
        NoteBlock(
            heading="Введение",
            summary="Краткое описание",
            slide_refs=[0],
        )

    with pytest.raises(ValidationError):
        NoteBlock(
            heading="Введение",
            summary="Краткое описание",
            slide_refs=[-2],
        )


def test_lecture_payload_rejects_empty_blocks() -> None:
    raw = build_sample_payload()
    raw["blocks"] = []
    with pytest.raises(ValidationError):
        LecturePayload.model_validate(raw)


def test_storage_crud_and_persistence(tmp_path: Path) -> None:
    db_file = tmp_path / "faintless_test.db"
    storage = LectureStorage(db_path=db_file)
    storage.init_db()

    p1 = LecturePayload.model_validate(build_sample_payload("Лекция 1"))
    p2 = LecturePayload.model_validate(build_sample_payload("Лекция 2"))
    p3 = LecturePayload.model_validate(build_sample_payload("Лекция 3"))

    r1 = storage.save_lecture(p1)
    r2 = storage.save_lecture(p2)
    r3 = storage.save_lecture(p3)

    listing = storage.list_lectures(limit=2, offset=0)
    assert listing.total == 3
    assert [item.id for item in listing.items] == [r3.id, r2.id]

    page2 = storage.list_lectures(limit=2, offset=2)
    assert [item.id for item in page2.items] == [r1.id]

    # Re-instantiate storage on the same SQLite file to verify persistence
    reloaded_storage = LectureStorage(db_path=db_file)
    loaded = reloaded_storage.get_lecture(r2.id)
    assert loaded is not None
    assert loaded.title == "Лекция 2"
    assert loaded.quiz[0].correct_index == 0

    assert reloaded_storage.delete_lecture(r2.id) is True
    assert reloaded_storage.delete_lecture(r2.id) is False
    assert reloaded_storage.get_lecture(r2.id) is None
    assert reloaded_storage.count_lectures() == 2


def test_api_endpoints_and_static_assets(tmp_path: Path) -> None:
    app = create_app(
        db_path=tmp_path / "api_test.db",
        artifacts_dir=tmp_path / "artifacts",
        load_env=False,
    )
    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health_data = health_resp.json()
        assert health_data["status"] == "ok"
        assert health_data["service"] == "FAINTLESS"
        assert health_data["version"] == "0.1.0"
        assert health_data["storage_backend"] == "sqlite"
        assert health_data["lectures_count"] == 0
        assert isinstance(health_data["deepseek_configured"], bool)
        assert isinstance(health_data["groq_configured"], bool)
        assert isinstance(health_data["pdf_engines"], list)

        empty_list = client.get("/api/lectures")
        assert empty_list.status_code == 200
        assert empty_list.json() == {"items": [], "total": 0}

        bad_payload = build_sample_payload()
        bad_payload["quiz"][0]["correct_index"] = 5
        bad_resp = client.post("/api/lectures", json=bad_payload)
        assert bad_resp.status_code == 422

        extra_payload = build_sample_payload()
        extra_payload["extra"] = 123
        extra_resp = client.post("/api/lectures", json=extra_payload)
        assert extra_resp.status_code == 422

        create_resp = client.post("/api/lectures", json=build_sample_payload())
        assert create_resp.status_code == 201
        created = create_resp.json()
        lecture_id = created["id"]
        assert created["title"] == "Градиентный спуск и регуляризация"

        get_resp = client.get(f"/api/lectures/{lecture_id}")
        assert get_resp.status_code == 200
        assert get_resp.json()["id"] == lecture_id
        assert get_resp.json()["blocks"][0]["heading"] == "Градиентный спуск"

        missing_resp = client.get("/api/lectures/nonexistent-id")
        assert missing_resp.status_code == 404

        health_after = client.get("/health")
        assert health_after.status_code == 200
        assert health_after.json()["lectures_count"] == 1

        del_resp = client.delete(f"/api/lectures/{lecture_id}")
        assert del_resp.status_code == 204

        get_deleted = client.get(f"/api/lectures/{lecture_id}")
        assert get_deleted.status_code == 404

        del_missing = client.delete(f"/api/lectures/{lecture_id}")
        assert del_missing.status_code == 404

        index_resp = client.get("/")
        assert index_resp.status_code == 200
        assert "FAINTLESS" in index_resp.text
        for label in ("Lecture History", "Notes", "Glossary", "Exam Traps", "Mini Quiz", "ex-FAINT"):
            assert label in index_resp.text

        css_resp = client.get("/static/styles.css")
        assert css_resp.status_code == 200

        js_resp = client.get("/static/app.js")
        assert js_resp.status_code == 200


def test_pipeline_interfaces_are_abstract_and_validated() -> None:
    for abstract_cls in (
        SlideParser,
        AudioTranscriber,
        LectureLLMClient,
        LecturePDFExporter,
    ):
        with pytest.raises(TypeError):
            abstract_cls()  # type: ignore[abstract]

    with pytest.raises(ValidationError):
        LectureSynthesisInput(deck=None, transcript=None, language="ru")
