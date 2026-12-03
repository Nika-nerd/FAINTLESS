"""Tests for .env configuration loading, /health diagnostics, and deployment artifacts."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.main import PROJECT_ROOT, create_app, load_env_file


def test_health_reports_service_readiness_without_leaking_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    app_unconfigured = create_app(
        db_path=tmp_path / "db_off.db",
        artifacts_dir=tmp_path / "art_off",
        pdf_engines_probe=lambda: [],
        load_env=False,
    )
    with TestClient(app_unconfigured) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {
            "status": "ok",
            "service": "FAINTLESS",
            "version": "0.1.0",
            "storage_backend": "sqlite",
            "lectures_count": 0,
            "deepseek_configured": False,
            "groq_configured": False,
            "pdf_engines": [],
        }

    deepseek_secret = "deepseek-super-secret-value"
    groq_secret = "gsk-super-secret-value"
    monkeypatch.setenv("DEEPSEEK_API_KEY", deepseek_secret)
    monkeypatch.setenv("GROQ_API_KEY", groq_secret)

    app_configured = create_app(
        db_path=tmp_path / "db_on.db",
        artifacts_dir=tmp_path / "art_on",
        pdf_engines_probe=lambda: ["weasyprint"],
        load_env=False,
    )
    with caplog.at_level(logging.INFO, logger="faintless"):
        with TestClient(app_configured) as client:
            resp = client.get("/health")
            assert resp.status_code == 200
            data = resp.json()
            assert data["deepseek_configured"] is True
            assert data["groq_configured"] is True
            assert data["pdf_engines"] == ["weasyprint"]
            assert deepseek_secret not in resp.text
            assert groq_secret not in resp.text

    assert any("deepseek=True" in rec.message and "groq=True" in rec.message for rec in caplog.records)
    assert all(deepseek_secret not in rec.message and groq_secret not in rec.message for rec in caplog.records)


def test_load_env_file_loads_unset_and_preserves_existing_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "DEEPSEEK_MODEL=from-dotenv-model\nGROQ_API_KEY=dotenv-groq-key\n",
        encoding="utf-8",
    )

    monkeypatch.delenv("DEEPSEEK_MODEL", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "system-groq-key")

    loaded = load_env_file(env_file)
    assert loaded is True
    assert os.getenv("DEEPSEEK_MODEL") == "from-dotenv-model"
    assert os.getenv("GROQ_API_KEY") == "system-groq-key"

    assert load_env_file(tmp_path / "missing.env") is False


def test_deployment_files_and_env_example_present() -> None:
    env_example = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
    for var_name in (
        "DEEPSEEK_API_KEY",
        "DEEPSEEK_BASE_URL",
        "DEEPSEEK_MODEL",
        "DEEPSEEK_TIMEOUT_SECONDS",
        "GROQ_API_KEY",
        "FAINTLESS_DB_PATH",
        "FAINTLESS_ARTIFACTS_DIR",
        "FAINTLESS_CORS_ORIGINS",
    ):
        assert var_name in env_example

    gitignore = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert ".env" in gitignore.splitlines()

    dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    for token in (
        "FROM python:3.11-slim",
        "ffmpeg",
        "libpango-1.0-0",
        "libpangocairo-1.0-0",
        "libgdk-pixbuf-2.0-0",
        "libffi-dev",
        "shared-mime-info",
        "7860",
        "uvicorn backend.main:app",
    ):
        assert token in dockerfile

    dockerignore = (PROJECT_ROOT / ".dockerignore").read_text(encoding="utf-8")
    for entry in (".git/", ".venv/", "__pycache__/", "data/*.db", "data/artifacts/*", ".env", "tests/"):
        assert entry in dockerignore

    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    assert "Hugging Face Spaces" in readme
    assert "Render" in readme
    assert "FAINTLESS" in readme
