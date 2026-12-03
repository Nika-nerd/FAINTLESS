"""PDF export contract and Jinja2 + WeasyPrint/Playwright renderer for FAINTLESS."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import mimetypes
import os
import re
import sys
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from backend.schemas import LectureRecord, StrictModel

DEFAULT_TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
DEFAULT_TEMPLATE_NAME = "lecture_pdf.html.j2"
IMAGE_METADATA_FILENAME = "image_metadata.json"
_MACOS_LIBRARY_DIRS: tuple[str, ...] = ("/opt/homebrew/lib", "/usr/local/lib")
_MACOS_SYSTEM_FALLBACK_DIR = "/usr/lib"

_SLIDE_IMG_RE = re.compile(r"^slide_0*(\d+)_img_0*(\d+)\.[a-z0-9]+$", re.IGNORECASE)
_SLIDE_ONLY_RE = re.compile(r"^slide_0*(\d+)\.[a-z0-9]+$", re.IGNORECASE)
_SLIDE_DESC_RE = re.compile(r"^slide_0*(\d+)_([a-z0-9_-]+)\.[a-z0-9]+$", re.IGNORECASE)
_FIGURE_RE = re.compile(
    r"^(?:fig|figure)_?0*(\d+)(?:_([a-z0-9_-]+))?\.[a-z0-9]+$",
    re.IGNORECASE,
)
_GENERIC_CAPTION_RE = re.compile(
    r"^(?:picture|image|object|graphic|shape|content\s+placeholder|google\s+shape|rendered\s+slide\s+\d+|slide\s+\d+\s+image\s+\d+)\b.*$",
    re.IGNORECASE,
)

logger = logging.getLogger("faintless.pdf_exporter")

_EXTENSION_MIME_MAP: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".svg": "image/svg+xml",
}


class PDFExportOptions(StrictModel):
    """Configuration flags controlling sections, layout, and engine for exported PDFs."""

    include_glossary: bool = Field(default=True)
    include_exam_traps: bool = Field(default=True)
    include_quiz: bool = Field(default=True)
    include_quiz_answers: bool = Field(default=False)
    include_images: bool = Field(default=True)
    theme: Literal["light", "dark"] = Field(default="light")
    page_size: Literal["A4", "Letter"] = Field(default="A4")
    margin_mm: int = Field(default=16, ge=5, le=40)
    engine: Literal["auto", "weasyprint", "playwright"] = Field(default="auto")


class PDFExportError(Exception):
    """Raised when rendering or writing the lecture PDF document fails."""


class _EngineUnavailableError(Exception):
    """Internal signal that a PDF backend is missing or lacks native runtime dependencies."""


class ResolvedImage(StrictModel):
    """Validated slide image payload ready for template embedding or fallback display."""

    image_ref: str
    caption: str = ""
    available: bool
    data_uri: str | None = None
    fallback_reason: str | None = None


class LecturePDFExporter(ABC):
    """Contract for rendering a persisted LectureRecord into a printable PDF."""

    @abstractmethod
    def export(
        self,
        lecture: LectureRecord,
        output_path: Path,
        options: PDFExportOptions | None = None,
    ) -> Path:
        """Render lecture content to output_path and return the written file path.

        Implementations must raise PDFExportError if rendering fails or output_path
        cannot be written.
        """


def _ensure_macos_library_path(
    candidate_dirs: tuple[str, ...] = _MACOS_LIBRARY_DIRS,
) -> str | None:
    """Ensure Homebrew/local lib dirs are searchable by ctypes/dlopen on macOS."""
    if sys.platform != "darwin":
        return None

    present_dirs = [directory for directory in candidate_dirs if Path(directory).is_dir()]
    raw_existing = os.environ.get("DYLD_FALLBACK_LIBRARY_PATH", "")
    if not present_dirs:
        return raw_existing or None

    existing_entries = [entry for entry in raw_existing.split(":") if entry]
    merged = list(existing_entries)
    for directory in present_dirs:
        if directory not in merged:
            merged.append(directory)

    # Setting DYLD_FALLBACK_LIBRARY_PATH disables ctypes' DEFAULT_LIBRARY_FALLBACK;
    # keep /usr/lib so macOS dyld shared-cache system libraries still resolve.
    if not existing_entries and _MACOS_SYSTEM_FALLBACK_DIR not in merged:
        merged.append(_MACOS_SYSTEM_FALLBACK_DIR)

    updated = ":".join(merged)
    if updated != raw_existing:
        os.environ["DYLD_FALLBACK_LIBRARY_PATH"] = updated
    return updated


def _format_duration(seconds: float | None) -> str | None:
    """Format audio duration in seconds as MM:SS or H:MM:SS."""
    if seconds is None:
        return None
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _clean_caption_text(raw: str | None, *, max_len: int = 80) -> str | None:
    """Normalize whitespace and truncate optional caption/title metadata."""
    if not raw:
        return None
    cleaned = " ".join(raw.split())
    if not cleaned:
        return None
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 1].rstrip() + "…"


def format_image_caption(
    image_ref: str,
    *,
    slide_number: int | None = None,
    slide_title: str | None = None,
    caption_hint: str | None = None,
) -> str:
    """Turn a technical artifact image_ref into a clean human-readable figure caption."""
    cleaned_ref = image_ref.strip()
    name = Path(cleaned_ref).name if cleaned_ref else ""
    fallback_name = name or cleaned_ref

    base_label: str | None = None
    has_descriptor = False

    if name:
        match = _SLIDE_IMG_RE.match(name)
        if match:
            base_label = f"Slide {int(match.group(1))} — Figure {int(match.group(2))}"
        else:
            match = _SLIDE_ONLY_RE.match(name)
            if match:
                base_label = f"Slide {int(match.group(1))}"
            else:
                match = _SLIDE_DESC_RE.match(name)
                if match:
                    pretty_desc = " ".join(
                        part for part in re.split(r"[_-]+", match.group(2)) if part
                    ).title()
                    if pretty_desc:
                        base_label = f"Slide {int(match.group(1))} — {pretty_desc}"
                        has_descriptor = True
                else:
                    match = _FIGURE_RE.match(name)
                    if match:
                        fig_num = int(match.group(1))
                        raw_desc = match.group(2)
                        if raw_desc:
                            pretty_desc = " ".join(
                                part for part in re.split(r"[_-]+", raw_desc) if part
                            ).title()
                            if pretty_desc:
                                base_label = f"Figure {fig_num} — {pretty_desc}"
                                has_descriptor = True
                        if base_label is None:
                            base_label = f"Figure {fig_num}"

    if base_label is None and slide_number is not None and slide_number >= 1:
        base_label = f"Slide {slide_number}"

    clean_hint = _clean_caption_text(caption_hint)
    if clean_hint and _GENERIC_CAPTION_RE.match(clean_hint):
        clean_hint = None
    clean_title = _clean_caption_text(slide_title)

    if clean_hint:
        return f"{base_label}: {clean_hint}" if base_label else clean_hint
    if clean_title and base_label and not has_descriptor:
        return f"{base_label}: {clean_title}"
    return base_label or fallback_name


def resolve_image_ref(
    image_ref: str,
    artifacts_dir: Path | None,
    *,
    image_metadata: dict[str, Any] | None = None,
) -> ResolvedImage:
    """Safely resolve image_ref inside artifacts_dir, preventing path traversal."""
    meta = image_metadata or {}
    raw_slide = meta.get("slide_number")
    slide_num = raw_slide if isinstance(raw_slide, int) and raw_slide >= 1 else None
    raw_title = meta.get("slide_title")
    slide_title = raw_title if isinstance(raw_title, str) else None
    raw_hint = meta.get("caption_hint")
    caption_hint = raw_hint if isinstance(raw_hint, str) else None
    caption = format_image_caption(
        image_ref,
        slide_number=slide_num,
        slide_title=slide_title,
        caption_hint=caption_hint,
    )

    if artifacts_dir is None:
        return ResolvedImage(
            image_ref=image_ref,
            caption=caption,
            available=False,
            fallback_reason="Artifacts directory not configured",
        )

    cleaned = image_ref.strip()
    if not cleaned or "\x00" in cleaned:
        return ResolvedImage(
            image_ref=image_ref,
            caption=caption,
            available=False,
            fallback_reason="Invalid image reference",
        )

    ref_path = Path(cleaned)
    if ref_path.is_absolute() or ".." in ref_path.parts:
        return ResolvedImage(
            image_ref=image_ref,
            caption=caption,
            available=False,
            fallback_reason="Path traversal blocked",
        )

    base = artifacts_dir.resolve()
    candidate = (base / ref_path).resolve()
    if not candidate.is_relative_to(base):
        return ResolvedImage(
            image_ref=image_ref,
            caption=caption,
            available=False,
            fallback_reason="Path traversal blocked",
        )

    if not candidate.is_file():
        return ResolvedImage(
            image_ref=image_ref,
            caption=caption,
            available=False,
            fallback_reason="Image file not found",
        )

    try:
        raw_bytes = candidate.read_bytes()
    except OSError:
        return ResolvedImage(
            image_ref=image_ref,
            caption=caption,
            available=False,
            fallback_reason="Unable to read image file",
        )

    suffix = candidate.suffix.lower()
    mime = _EXTENSION_MIME_MAP.get(suffix)
    if mime is None:
        guessed, _ = mimetypes.guess_type(candidate.name)
        mime = guessed or "application/octet-stream"

    encoded = base64.b64encode(raw_bytes).decode("ascii")
    return ResolvedImage(
        image_ref=image_ref,
        caption=caption,
        available=True,
        data_uri=f"data:{mime};base64,{encoded}",
    )


class JinjaLecturePDFExporter(LecturePDFExporter):
    """Render LectureRecord via Jinja2 HTML/CSS template and WeasyPrint or Playwright."""

    def __init__(
        self,
        *,
        artifacts_dir: Path | str | None = None,
        templates_dir: Path | str | None = None,
        template_name: str = DEFAULT_TEMPLATE_NAME,
        preferred_engine: Literal["auto", "weasyprint", "playwright"] = "auto",
    ) -> None:
        self.artifacts_dir = Path(artifacts_dir) if artifacts_dir is not None else None
        self.templates_dir = (
            Path(templates_dir) if templates_dir is not None else DEFAULT_TEMPLATES_DIR
        )
        self.template_name = template_name
        self.preferred_engine = preferred_engine
        self._env: Any | None = None

    def _get_env(self) -> Any:
        """Lazily configure the Jinja2 template environment with HTML autoescaping."""
        if self._env is not None:
            return self._env
        try:
            from jinja2 import Environment, FileSystemLoader, select_autoescape
        except ImportError as exc:
            raise PDFExportError("The 'jinja2' package is required for PDF export.") from exc

        if not self.templates_dir.is_dir():
            logger.error("PDF templates directory not found: %s", self.templates_dir)
            raise PDFExportError("PDF templates directory is not available.")

        self._env = Environment(
            loader=FileSystemLoader(str(self.templates_dir)),
            autoescape=select_autoescape(["html", "xml", "j2"]),
            trim_blocks=True,
            lstrip_blocks=True,
        )
        return self._env

    def _load_image_metadata(self) -> dict[str, dict[str, Any]]:
        """Read optional parser image metadata if present in artifacts_dir."""
        if self.artifacts_dir is None:
            return {}
        metadata_path = self.artifacts_dir / IMAGE_METADATA_FILENAME
        if not metadata_path.is_file():
            return {}
        try:
            raw = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        if not isinstance(raw, dict):
            return {}
        return {
            str(key): value
            for key, value in raw.items()
            if isinstance(value, dict)
        }

    def render_html(
        self,
        lecture: LectureRecord,
        options: PDFExportOptions | None = None,
    ) -> str:
        """Render the LectureRecord into printable HTML using the Jinja2 template."""
        opts = options or PDFExportOptions()
        env = self._get_env()

        try:
            template = env.get_template(self.template_name)
        except Exception as exc:
            logger.exception("Failed to load PDF template '%s'", self.template_name)
            raise PDFExportError("Failed to load PDF template.") from exc

        metadata_map = self._load_image_metadata() if opts.include_images else {}
        resolved_blocks: list[dict[str, Any]] = []
        for block in lecture.blocks:
            images = (
                [
                    resolve_image_ref(
                        ref,
                        self.artifacts_dir,
                        image_metadata=metadata_map.get(ref),
                    )
                    for ref in block.image_refs
                ]
                if opts.include_images
                else []
            )
            resolved_blocks.append({"block": block, "images": images})

        formatted_created_at = lecture.created_at.strftime("%Y-%m-%d %H:%M UTC")
        formatted_audio_duration = _format_duration(lecture.source.audio_duration_seconds)

        try:
            return template.render(
                lecture=lecture,
                options=opts,
                resolved_blocks=resolved_blocks,
                formatted_created_at=formatted_created_at,
                formatted_audio_duration=formatted_audio_duration,
            )
        except Exception as exc:
            logger.exception("Failed to render lecture HTML template")
            raise PDFExportError("Failed to render lecture HTML template.") from exc

    def _render_with_weasyprint(
        self,
        html: str,
        output_path: Path,
        options: PDFExportOptions,
    ) -> Path:
        """Render HTML to PDF using WeasyPrint."""
        _ensure_macos_library_path()
        try:
            from weasyprint import HTML
        except ImportError as exc:
            logger.warning("WeasyPrint package unavailable: %s", exc)
            raise _EngineUnavailableError("WeasyPrint package is not installed") from exc
        except OSError as exc:
            logger.warning("WeasyPrint native libraries unavailable: %s", exc)
            raise _EngineUnavailableError(
                "WeasyPrint native libraries (GLib/Pango/Cairo) are unavailable"
            ) from exc

        try:
            base_url = str(self.artifacts_dir) if self.artifacts_dir is not None else None
            HTML(string=html, base_url=base_url).write_pdf(str(output_path))
        except Exception as exc:
            logger.exception("WeasyPrint failed to render PDF")
            raise PDFExportError("WeasyPrint failed to render the PDF document.") from exc

        return output_path

    def _render_with_playwright(
        self,
        html: str,
        output_path: Path,
        options: PDFExportOptions,
    ) -> Path:
        """Render HTML to PDF using headless Chromium via Playwright."""
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:
            logger.warning("Playwright package unavailable: %s", exc)
            raise _EngineUnavailableError("Playwright package is not installed") from exc
        except OSError as exc:
            logger.warning("Playwright runtime libraries unavailable: %s", exc)
            raise _EngineUnavailableError("Playwright runtime libraries are unavailable") from exc

        margin_css = f"{options.margin_mm}mm"

        def _run_sync() -> None:
            with sync_playwright() as p:
                try:
                    browser = p.chromium.launch(headless=True)
                except Exception as exc:
                    logger.warning("Playwright Chromium browser unavailable: %s", exc)
                    raise _EngineUnavailableError(
                        "Playwright Chromium browser is unavailable"
                    ) from exc

                try:
                    page = browser.new_page()
                    page.set_content(html, wait_until="load")
                    page.pdf(
                        path=str(output_path),
                        format=options.page_size,
                        print_background=True,
                        margin={
                            "top": margin_css,
                            "right": margin_css,
                            "bottom": margin_css,
                            "left": margin_css,
                        },
                    )
                finally:
                    browser.close()

        try:
            asyncio.get_running_loop()
            in_running_loop = True
        except RuntimeError:
            in_running_loop = False

        try:
            if in_running_loop:
                with ThreadPoolExecutor(max_workers=1) as pool:
                    pool.submit(_run_sync).result()
            else:
                _run_sync()
        except _EngineUnavailableError:
            raise
        except Exception as exc:
            logger.exception("Playwright failed to render PDF")
            raise PDFExportError("Playwright failed to render the PDF document.") from exc

        return output_path

    @staticmethod
    def available_engines() -> list[str]:
        """Return the list of PDF engine packages importable in the current environment."""
        available: list[str] = []
        _ensure_macos_library_path()
        try:
            import weasyprint  # noqa: F401

            available.append("weasyprint")
        except (ImportError, OSError):
            pass

        try:
            import playwright.sync_api  # noqa: F401

            available.append("playwright")
        except (ImportError, OSError):
            pass

        return available

    def export(
        self,
        lecture: LectureRecord,
        output_path: Path,
        options: PDFExportOptions | None = None,
    ) -> Path:
        """Render lecture content to output_path and verify a valid PDF file was created."""
        opts = options or PDFExportOptions()
        html = self.render_html(lecture, opts)

        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)

        effective_engine = opts.engine if opts.engine != "auto" else self.preferred_engine
        engine_order: list[str] = (
            ["weasyprint", "playwright"]
            if effective_engine == "auto"
            else [effective_engine]
        )

        unavailable_reasons: list[str] = []
        rendered = False
        for engine_name in engine_order:
            try:
                if engine_name == "weasyprint":
                    self._render_with_weasyprint(html, dest, opts)
                else:
                    self._render_with_playwright(html, dest, opts)
                rendered = True
                break
            except _EngineUnavailableError as exc:
                unavailable_reasons.append(str(exc))
                continue

        if not rendered:
            details = "; ".join(unavailable_reasons) or "No PDF engine configured"
            raise PDFExportError(
                f"No PDF rendering engine is available ({details}). "
                "Install WeasyPrint with Pango/Cairo/GLib system libraries or Playwright with Chromium."
            )

        if not dest.is_file():
            raise PDFExportError("PDF output file was not created.")

        try:
            with dest.open("rb") as fh:
                header = fh.read(5)
        except OSError as exc:
            logger.exception("Failed to verify generated PDF output")
            raise PDFExportError("Failed to verify generated PDF output.") from exc

        if header != b"%PDF-":
            raise PDFExportError(
                f"Generated file is not a valid PDF (header={header!r})."
            )

        return dest
