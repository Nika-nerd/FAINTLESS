"""Slide deck parsers for PDF (PyMuPDF) and PPTX (python-pptx)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from backend.schemas import NonEmptyStr, PositiveSlideNumber, StrictModel

IMAGE_METADATA_FILENAME = "image_metadata.json"


class ExtractedImage(StrictModel):
    """Image asset extracted from a slide and saved into the lecture artifacts folder."""

    image_ref: NonEmptyStr
    slide_number: PositiveSlideNumber
    caption_hint: str | None = Field(default=None, min_length=1, max_length=500)
    width: int | None = Field(default=None, ge=1)
    height: int | None = Field(default=None, ge=1)


class ParsedSlide(StrictModel):
    """Normalized representation of a single slide from PDF or PPTX."""

    slide_number: PositiveSlideNumber
    title: str | None = Field(default=None, min_length=1, max_length=300)
    text: str = Field(default="")
    speaker_notes: str = Field(default="")
    images: list[ExtractedImage] = Field(default_factory=list)


class ParsedDeck(StrictModel):
    """Structured output produced by a slide parser implementation."""

    filename: NonEmptyStr
    format: Literal["pdf", "pptx"]
    slide_count: int = Field(..., ge=1)
    slides: list[ParsedSlide] = Field(..., min_length=1)


class SlideParserError(Exception):
    """Raised when a slide deck cannot be opened, validated, or parsed."""


class SlideParser(ABC):
    """Contract for slide parsers converting PDF/PPTX files into ParsedDeck."""

    @abstractmethod
    def supports(self, file_path: Path) -> bool:
        """Return True if this parser handles the given file extension or format."""

    @abstractmethod
    def parse(self, file_path: Path, artifacts_dir: Path) -> ParsedDeck:
        """Extract slide text, speaker notes, and image assets into artifacts_dir.

        Implementations must raise SlideParserError on unreadable or invalid files
        and never silently fabricate missing slides.
        """


def _infer_title_from_text(text: str) -> str | None:
    """Return the first non-empty line truncated to 300 characters, if any."""
    for line in text.splitlines():
        cleaned = line.strip()
        if cleaned:
            return cleaned[:300]
    return None


def _write_image_metadata(artifacts_dir: Path, slides: list[ParsedSlide]) -> None:
    """Persist per-image slide title and caption hints for downstream PDF captions."""
    metadata: dict[str, dict[str, Any]] = {}
    for slide in slides:
        for image in slide.images:
            metadata[image.image_ref] = {
                "slide_number": image.slide_number,
                "slide_title": slide.title,
                "caption_hint": image.caption_hint,
            }
    if not metadata:
        return
    (artifacts_dir / IMAGE_METADATA_FILENAME).write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


class PDFSlideParser(SlideParser):
    """Slide parser extracting text and rendered page PNGs from PDF files via PyMuPDF."""

    def __init__(self, render_dpi: int = 150, render_pages: bool = True) -> None:
        if render_dpi <= 0:
            raise ValueError("render_dpi must be positive.")
        self.render_dpi = render_dpi
        self.render_pages = render_pages

    def supports(self, file_path: Path) -> bool:
        """Return True for .pdf files."""
        return file_path.suffix.lower() == ".pdf"

    def parse(self, file_path: Path, artifacts_dir: Path) -> ParsedDeck:
        """Extract text per page and render PNG snapshots into artifacts_dir."""
        if not file_path.is_file():
            raise SlideParserError(f"PDF file not found: {file_path}")
        if not self.supports(file_path):
            raise SlideParserError(f"Unsupported file extension for PDFSlideParser: {file_path.suffix}")

        try:
            import fitz
        except ImportError as exc:
            raise SlideParserError("PyMuPDF (pymupdf) is required to parse PDF files.") from exc

        artifacts_dir.mkdir(parents=True, exist_ok=True)

        try:
            doc = fitz.open(str(file_path))
        except Exception as exc:
            raise SlideParserError(f"Failed to open PDF '{file_path.name}': {exc}") from exc

        try:
            if len(doc) == 0:
                raise SlideParserError(f"PDF file '{file_path.name}' contains no pages.")

            slides: list[ParsedSlide] = []
            for index, page in enumerate(doc):
                slide_number = index + 1
                text = page.get_text("text").strip()
                title = _infer_title_from_text(text)

                images: list[ExtractedImage] = []
                if self.render_pages:
                    image_filename = f"slide_{slide_number:03d}.png"
                    pix = page.get_pixmap(dpi=self.render_dpi)
                    pix.save(str(artifacts_dir / image_filename))
                    images.append(
                        ExtractedImage(
                            image_ref=image_filename,
                            slide_number=slide_number,
                            caption_hint=f"Rendered slide {slide_number}",
                            width=int(pix.width) if pix.width > 0 else None,
                            height=int(pix.height) if pix.height > 0 else None,
                        )
                    )

                slides.append(
                    ParsedSlide(
                        slide_number=slide_number,
                        title=title,
                        text=text,
                        speaker_notes="",
                        images=images,
                    )
                )
        except SlideParserError:
            raise
        except Exception as exc:
            raise SlideParserError(f"Error while parsing PDF '{file_path.name}': {exc}") from exc
        finally:
            doc.close()

        _write_image_metadata(artifacts_dir, slides)
        return ParsedDeck(
            filename=file_path.name,
            format="pdf",
            slide_count=len(slides),
            slides=slides,
        )


def _iter_shapes(shapes: Iterable[Any], group_shape_type: Any) -> Iterator[Any]:
    """Yield shapes recursively, descending into grouped shapes."""
    for shape in shapes:
        yield shape
        if getattr(shape, "shape_type", None) == group_shape_type and hasattr(shape, "shapes"):
            yield from _iter_shapes(shape.shapes, group_shape_type)


class PPTXSlideParser(SlideParser):
    """Slide parser extracting text, tables, notes, and embedded images from PPTX files."""

    def supports(self, file_path: Path) -> bool:
        """Return True for .pptx files."""
        return file_path.suffix.lower() == ".pptx"

    def parse(self, file_path: Path, artifacts_dir: Path) -> ParsedDeck:
        """Parse slides, speaker notes, tables, and embedded images via python-pptx."""
        if not file_path.is_file():
            raise SlideParserError(f"PPTX file not found: {file_path}")
        if not self.supports(file_path):
            raise SlideParserError(f"Unsupported file extension for PPTXSlideParser: {file_path.suffix}")

        try:
            from pptx import Presentation
            from pptx.enum.shapes import MSO_SHAPE_TYPE
        except ImportError as exc:
            raise SlideParserError("python-pptx is required to parse PPTX files.") from exc

        artifacts_dir.mkdir(parents=True, exist_ok=True)

        try:
            prs = Presentation(str(file_path))
        except Exception as exc:
            raise SlideParserError(f"Failed to open PPTX '{file_path.name}': {exc}") from exc

        if len(prs.slides) == 0:
            raise SlideParserError(f"PPTX file '{file_path.name}' contains no slides.")

        slides: list[ParsedSlide] = []
        for index, slide in enumerate(prs.slides):
            slide_number = index + 1
            slide_title: str | None = None
            if getattr(slide.shapes, "title", None) is not None:
                raw_title = (slide.shapes.title.text or "").strip()
                if raw_title:
                    slide_title = raw_title[:300]

            text_chunks: list[str] = []
            images: list[ExtractedImage] = []
            img_counter = 0

            for shape in _iter_shapes(slide.shapes, MSO_SHAPE_TYPE.GROUP):
                if getattr(shape, "has_text_frame", False):
                    for paragraph in shape.text_frame.paragraphs:
                        line = (paragraph.text or "").strip()
                        if line:
                            text_chunks.append(line)

                if getattr(shape, "has_table", False):
                    for row in shape.table.rows:
                        cells = [
                            (cell.text or "").strip().replace("\n", " ")
                            for cell in row.cells
                        ]
                        if any(cells):
                            text_chunks.append(" | ".join(cells))

                if getattr(shape, "shape_type", None) == MSO_SHAPE_TYPE.PICTURE:
                    try:
                        image = shape.image
                        ext = (image.ext or "png").lower().lstrip(".") or "png"
                        img_counter += 1
                        image_filename = f"slide_{slide_number:03d}_img_{img_counter:02d}.{ext}"
                        (artifacts_dir / image_filename).write_bytes(image.blob)

                        width: int | None = None
                        height: int | None = None
                        try:
                            raw_w, raw_h = image.size
                            width = int(raw_w) if raw_w and raw_w > 0 else None
                            height = int(raw_h) if raw_h and raw_h > 0 else None
                        except Exception:
                            width, height = None, None

                        raw_name = getattr(shape, "name", None)
                        caption_hint = (
                            raw_name.strip()[:500]
                            if isinstance(raw_name, str) and raw_name.strip()
                            else f"Slide {slide_number} image {img_counter}"
                        )
                        images.append(
                            ExtractedImage(
                                image_ref=image_filename,
                                slide_number=slide_number,
                                caption_hint=caption_hint,
                                width=width,
                                height=height,
                            )
                        )
                    except Exception:
                        # Skip unreadable embedded media formats (e.g. legacy OLE wrappers) without failing slide text.
                        continue

            speaker_notes = ""
            if getattr(slide, "has_notes_slide", False):
                notes_tf = getattr(slide.notes_slide, "notes_text_frame", None)
                if notes_tf is not None:
                    speaker_notes = (notes_tf.text or "").strip()

            full_text = "\n".join(text_chunks)
            if slide_title is None:
                slide_title = _infer_title_from_text(full_text)

            slides.append(
                ParsedSlide(
                    slide_number=slide_number,
                    title=slide_title,
                    text=full_text,
                    speaker_notes=speaker_notes,
                    images=images,
                )
            )

        _write_image_metadata(artifacts_dir, slides)
        return ParsedDeck(
            filename=file_path.name,
            format="pptx",
            slide_count=len(slides),
            slides=slides,
        )


def get_slide_parser(file_path: Path | str, *, render_dpi: int = 150) -> SlideParser:
    """Select an appropriate SlideParser implementation for the file extension."""
    path = Path(file_path)
    for parser in (PDFSlideParser(render_dpi=render_dpi), PPTXSlideParser()):
        if parser.supports(path):
            return parser
    suffix_label = path.suffix or "<none>"
    raise SlideParserError(
        f"Unsupported slide format '{suffix_label}'. Supported extensions: .pdf, .pptx."
    )
