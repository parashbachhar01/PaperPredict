from io import BytesIO
from pathlib import Path
import textwrap

from backend.extractor import PaperExtractionError, extract_document_text


class PaperPreviewError(RuntimeError):
    pass


def create_pdf_preview(filename: str, file_data: bytes) -> bytes:
    if Path(filename).suffix.lower() == ".pdf":
        return file_data

    try:
        text = extract_document_text(filename, BytesIO(file_data))
    except PaperExtractionError as error:
        raise PaperPreviewError(str(error)) from error
    return render_text_preview(filename, text)


def render_text_preview(title: str, text: str) -> bytes:
    try:
        import pymupdf
    except ImportError as error:
        raise PaperPreviewError(
            "PDF preview support is unavailable. Install the project requirements and retry."
        ) from error

    document = pymupdf.open()
    page = None
    y = 0
    try:
        source_lines = text.splitlines() or [""]
        lines = []
        for source_line in source_lines:
            lines.extend(
                textwrap.wrap(
                    source_line,
                    width=96,
                    replace_whitespace=False,
                    break_long_words=True,
                    break_on_hyphens=False,
                )
                or [""]
            )

        for line in lines:
            if page is None or y > 790:
                page = document.new_page(width=595, height=842)
                page_title = title if page.number == 0 else f"{title} (continued)"
                page.insert_text((48, 48), page_title[:100], fontname="hebo", fontsize=13)
                y = 76
            if line:
                page.insert_text((48, y), line, fontname="helv", fontsize=10)
            y += 14
        return document.tobytes()
    except (RuntimeError, ValueError) as error:
        raise PaperPreviewError(f"Could not create a PDF preview: {error}") from error
    finally:
        document.close()
