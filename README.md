# FAINTLESS

> **FAINTLESS — DeepSeek-Powered Study Pipeline**
> Turn lecture slides, audio recordings, and raw study notes into structured, exam-ready study packs.

*Archive note:* **FAINTLESS** is the full evolution of an earlier **FAINT** prototype — replacing fragile prompt chains with strict Pydantic v2 contracts, slide-grounded figure citations, automatic JSON repair, and printable PDF study packs.

---

## Key Features

- **Multi-Source Ingestion (`POST /api/lectures/process`)**: Upload PDF or PPTX slide decks, lecture audio recordings, or raw notes text (or combine all three).
- **PDF & PPTX Slide Parsing (`backend/parsers.py`)**:
  - `PDFSlideParser` (`PyMuPDF`) extracts per-page text and renders page snapshots to PNG.
  - `PPTXSlideParser` (`python-pptx`) extracts slide text, tables, speaker notes, and embedded images.
- **Chunked Audio Transcription (`backend/transcriber.py`)**: `GroqWhisperTranscriber` (`whisper-large-v3-turbo`) automatically splits oversized recordings with `ffmpeg`, shifts segment timestamps, and merges transcripts.
- **Strict LLM Synthesis & Auto-Repair (`backend/llm_client.py`)**: `DeepSeekLLMClient` talks to an OpenAI-compatible `/chat/completions` endpoint, enforces `LecturePayload` (`extra="forbid"`), blocks hallucinated `image_refs`, and repairs invalid JSON/schema responses.
- **Local History Store (`backend/storage.py`)**: Zero-config SQLite (`WAL` mode) persistence for lectures, summaries, and deletion.
- **Printable PDF Export (`backend/pdf_exporter.py`)**: Jinja2 print template (`backend/templates/lecture_pdf.html.j2`) rendered via **WeasyPrint** (or **Playwright** fallback) with `@page` pagination, `break-inside: avoid`, slide images, exam traps, and optional quiz answer keys.
- **Web UI (`frontend/`)**: Deep-navy & magenta-pink interface with live service readiness badges, lecture history sidebar, **KaTeX** formula rendering, slide image previews, interactive **Mini Quiz**, raw JSON import, and a clickable `ex-FAINT // v0` easter egg.

---

## Repository Structure

```text
FAINTLESS/
├── backend/
│   ├── __init__.py
│   ├── main.py                  # FastAPI app, REST endpoints, DI wiring, /health diagnostics
│   ├── schemas.py               # Strict Pydantic v2 contracts (LecturePayload, HealthResponse, etc.)
│   ├── storage.py               # SQLite history persistence (WAL mode)
│   ├── parsers.py               # PDFSlideParser (PyMuPDF) & PPTXSlideParser (python-pptx)
│   ├── transcriber.py           # GroqWhisperTranscriber with ffmpeg chunking
│   ├── llm_client.py            # DeepSeekLLMClient with prompt builder & JSON auto-repair
│   ├── pdf_exporter.py          # JinjaLecturePDFExporter (WeasyPrint / Playwright)
│   └── templates/
│       └── lecture_pdf.html.j2  # Print-ready Jinja2 HTML/CSS study pack template
├── frontend/
│   ├── index.html               # Single-page UI with KaTeX CDN & upload workflow
│   ├── styles.css               # Deep-navy + magenta-pink theme
│   └── app.js                   # History, lecture tabs, KaTeX rendering, PDF download
├── data/
│   └── .gitignore               # Keeps data/ tracked while ignoring local DBs & artifacts
├── tests/
│   ├── test_stage1.py           # Schemas, SQLite CRUD, core REST API & UI checks
│   ├── test_parsers.py          # Real PDF/PPTX generation & parsing tests
│   ├── test_transcriber.py      # Mock Groq SDK & ffmpeg chunking tests
│   ├── test_llm_client.py       # Mock httpx transport, prompt & auto-repair tests
│   ├── test_pdf_exporter.py     # Jinja2 template, path traversal & PDF engine tests
│   ├── test_pipeline_api.py     # End-to-end FastAPI process/artifacts/PDF tests
│   └── test_config_health.py    # .env loading & /health readiness diagnostics tests
├── .env.example                 # Documented environment variable template
├── .dockerignore
├── Dockerfile                   # Production image (python:3.11-slim + ffmpeg + Pango/Cairo)
├── requirements.txt
└── requirements-dev.txt
```

---

## Local Quickstart

**Prerequisites:** Python 3.11+ and `ffmpeg` (optional locally, required only when splitting large audio files).

1. **Clone and create a virtual environment:**
   ```bash
   git clone https://github.com/Nika-nerd/FAINTLESS
   cd FAINTLESS
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements-dev.txt
   ```
   > **Note for macOS WeasyPrint PDF export:** Install system Pango/Cairo/GLib libraries (`brew install pango cairo gdk-pixbuf libffi glib`) if you want local WeasyPrint PDF rendering. FAINTLESS automatically adds `/opt/homebrew/lib` and `/usr/local/lib` to `DYLD_FALLBACK_LIBRARY_PATH` on macOS; for standalone CLI usage outside the app you can set `DYLD_FALLBACK_LIBRARY_PATH="/opt/homebrew/lib:/usr/lib"`. On Linux/Docker, the `Dockerfile` installs them automatically.

3. **Configure environment variables:**
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and fill in your keys (`DEEPSEEK_API_KEY`, and `GROQ_API_KEY` if transcribing audio). System environment variables always take precedence over `.env`.

4. **Start the server:**
   ```bash
   uvicorn backend.main:app --reload
   ```

5. **Open in browser:**
   - Web UI: `http://127.0.0.1:8000`
   - Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`
   - Health & service readiness: `http://127.0.0.1:8000/health`

---

## Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `DEEPSEEK_API_KEY` | *(required for LLM)* | API key for the DeepSeek OpenAI-compatible endpoint |
| `DEEPSEEK_BASE_URL` | `https://api.deepseek.com` | Base URL for `/chat/completions` (compatible `/v1` endpoint also supported) |
| `DEEPSEEK_MODEL` | `deepseek-chat` | Target model ID for lecture synthesis |
| `DEEPSEEK_TIMEOUT_SECONDS` | `90` | HTTP request timeout in seconds |
| `GROQ_API_KEY` | *(required for audio)* | Groq API key for `whisper-large-v3-turbo` |
| `FAINTLESS_DB_PATH` | `data/faintless.db` | SQLite database file path |
| `FAINTLESS_ARTIFACTS_DIR` | `data/artifacts` | Root directory for uploaded files and extracted slide PNGs |
| `FAINTLESS_CORS_ORIGINS` | `*` | Comma-separated allowed CORS origins |

---

## REST API Overview

| Method & Path | Description |
| --- | --- |
| `GET /health` | Service status, SQLite count, `deepseek_configured`, `groq_configured`, `pdf_engines` |
| `GET /api/lectures` | Paginated lecture history ordered newest-first |
| `POST /api/lectures` | Validate and store a pre-built `LecturePayload` JSON |
| `POST /api/lectures/process` | `multipart/form-data` end-to-end pipeline (PDF/PPTX, audio, and/or notes) |
| `GET /api/lectures/{lecture_id}` | Fetch full persisted `LectureRecord` |
| `DELETE /api/lectures/{lecture_id}` | Delete lecture record and its artifact directory |
| `GET /api/lectures/{lecture_id}/artifacts/{path}` | Serve extracted slide PNGs safely (path traversal protected) |
| `GET /api/lectures/{lecture_id}/pdf` | Render and download printable PDF (`include_quiz`, `include_quiz_answers`, `include_images`, `theme`, `page_size`, `engine`) |

---

## Docker & Free Deployment

### Build and Run Locally with Docker

```bash
docker build -t faintless .
docker run --rm -p 7860:7860 --env-file .env faintless
```
Then open `http://127.0.0.1:7860`.

### Deploy to Hugging Face Spaces (Free Docker Space)

1. Create a new Space on Hugging Face and choose **Docker** as the Space SDK (blank template).
2. Push this repository (containing `Dockerfile` at the root) to your Space repository.
3. In **Settings → Variables and secrets**, add:
   - Secret: `DEEPSEEK_API_KEY`
   - Secret: `GROQ_API_KEY`
   - Optional Variables: `DEEPSEEK_BASE_URL`, `DEEPSEEK_MODEL`
4. HF Spaces automatically routes traffic to port `7860` and runs as non-root UID `1000` (already configured in `Dockerfile`).

### Deploy to Render (Free Docker Web Service)

1. Create a new **Web Service** on Render connected to your GitHub repo.
2. Render automatically detects `Dockerfile` (`Runtime: Docker`) and injects `PORT`.
3. Under **Environment**, set `DEEPSEEK_API_KEY` and `GROQ_API_KEY` (plus optional `DEEPSEEK_BASE_URL` / `DEEPSEEK_MODEL`).
4. Optional: attach a persistent disk mounted at `/app/data` if you want SQLite history and artifacts to survive restarts.

---

## Running Tests

```bash
.venv/bin/python -m pytest -v
```
