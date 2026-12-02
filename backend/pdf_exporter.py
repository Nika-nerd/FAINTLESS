"""PDF export contract and Jinja2 + WeasyPrint/Playwright renderer for FAINTLESS."""

from __future__ import annotations

import asyncio
import base64
import mimetypes
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from backend.schemas import LectureRecord, StrictModel

DEFAULT_TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
DEFAULT_TEMPLATE_NAME = "lecture_pdf.html.j2"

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


def resolve_image_ref(image_ref: str, artifacts_dir: Path | None) -> ResolvedImage:
    """Safely resolve image_ref inside artifacts_dir, preventing path traversal."""
    if artifacts_dir is None:
        return ResolvedImage(
            image_ref=image_ref,
            available=False,
            fallback_reason="Artifacts directory not configured",
        )

    cleaned = image_ref.strip()
    if not cleaned or "\x00" in cleaned:
        return ResolvedImage(
            image_ref=image_ref,
            available=False,
            fallback_reason="Invalid image reference",
        )

    ref_path = Path(cleaned)
    if ref_path.is_absolute() or ".." in ref_path.parts:
        return ResolvedImage(
            image_ref=image_ref,
            available=False,
            fallback_reason="Path traversal blocked",
        )

    base = artifacts_dir.resolve()
    candidate = (base / ref_path).resolve()
    if not candidate.is_relative_to(base):
        return ResolvedImage(
            image_ref=image_ref,
            available=False,
            fallback_reason="Path traversal blocked",
        )

    if not candidate.is_file():
        return ResolvedImage(
            image_ref=image_ref,
            available=False,
            fallback_reason="Image file not found",
        )

    try:
        raw_bytes = candidate.read_bytes()
    except OSError:
        return ResolvedImage(
            image_ref=image_ref,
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
            raise PDFExportError(f"Templates directory not found: {self.templates_dir}")

        self._env = Environment(
            loader=FileSystemLoader(str(self.templates_dir)),
            autoescape=select_autoescape(["html", "xml", "j2"]),
            trim_blocks=True,
            lstrip_blocks=True,
        )
        return self._env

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
            raise PDFExportError(
                f"Failed to load PDF template '{self.template_name}': {exc}"
            ) from exc

        resolved_blocks: list[dict[str, Any]] = []
        for block in lecture.blocks:
            images = (
                [resolve_image_ref(ref, self.artifacts_dir) for ref in block.image_refs]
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
            raise PDFExportError(f"Failed to render lecture HTML template: {exc}") from exc

    def _render_with_weasyprint(
        self,
        html: str,
        output_path: Path,
        options: PDFExportOptions,
    ) -> Path:
        """Render HTML to PDF using WeasyPrint."""
        try:
            from weasyprint import HTML
        except (ImportError, OSError) as exc:
            raise _EngineUnavailableError(f"WeasyPrint unavailable: {exc}") from exc

        try:
            base_url = str(self.artifacts_dir) if self.artifacts_dir is not None else None
            HTML(string=html, base_url=base_url).write_pdf(str(output_path))
        except Exception as exc:
            raise PDFExportError(f"WeasyPrint failed to render PDF: {exc}") from exc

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
        except (ImportError, OSError) as exc:
            raise _EngineUnavailableError(f"Playwright unavailable: {exc}") from exc

        margin_css = f"{options.margin_mm}mm"

        def _run_sync() -> None:
            with sync_playwright() as p:
                try:
                    browser = p.chromium.launch(headless=True)
                except Exception as exc:
                    raise _EngineUnavailableError(
                        f"Playwright Chromium browser unavailable: {exc}"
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
            raise PDFExportError(f"Playwright failed to render PDF: {exc}") from exc

        return output_path

    @staticmethod
    def available_engines() -> list[str]:
        """Return the list of PDF engine packages importable in the current environment."""
        available: list[str] = []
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
                "Install WeasyPrint with Pango/Cairo system libraries or Playwright with Chromium."
            )

        if not dest.is_file():
            raise PDFExportError(f"PDF output file was not created: {dest}")

        try:
            with dest.open("rb") as fh:
                header = fh.read(5)
        except OSError as exc:
            raise PDFExportError(f"Failed to verify generated PDF '{dest}': {exc}") from exc

        if header != b"%PDF-":
            raise PDFExportError(
                f"Generated file '{dest}' is not a valid PDF (header={header!r})."
            )

        return dest
