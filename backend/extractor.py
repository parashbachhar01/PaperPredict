from io import BytesIO
from pathlib import Path
from typing import BinaryIO
from zipfile import BadZipFile

from backend.cleaner import (
    remove_cam_scanner_watermarks,
    split_question_sets_with_metadata,
)
from backend.ocr import OCRUnavailableError, extract_pdf_page_texts, extract_pdf_text


class PaperExtractionError(ValueError):
    pass


def extract_document_text(filename: str, file_stream: BinaryIO) -> str:
    extension = Path(filename).suffix.lower()
    try:
        if extension == ".pdf":
            from pypdf import PdfReader
            from pypdf.errors import PdfReadError

            try:
                pdf_data = file_stream.read()
                reader = PdfReader(BytesIO(pdf_data))
                page_texts = [page.extract_text() or "" for page in reader.pages]
            except (PdfReadError, ValueError) as error:
                raise PaperExtractionError("This PDF could not be read.") from error
            pages_to_ocr = [
                page_number
                for page_number, page_text in enumerate(page_texts)
                if not remove_cam_scanner_watermarks(page_text)
            ]
            if len(pages_to_ocr) == len(page_texts):
                try:
                    text = extract_pdf_text(pdf_data)
                except OCRUnavailableError as error:
                    raise PaperExtractionError(str(error)) from error
            else:
                if pages_to_ocr:
                    try:
                        page_texts_by_number = extract_pdf_page_texts(
                            pdf_data, pages_to_ocr
                        )
                    except OCRUnavailableError as error:
                        raise PaperExtractionError(str(error)) from error
                    for page_number, page_text in page_texts_by_number.items():
                        page_texts[page_number] = page_text
                text = "\n".join(page_texts)
            text = remove_cam_scanner_watermarks(text)
        elif extension == ".docx":
            from docx import Document
            from docx.opc.exceptions import PackageNotFoundError

            try:
                document = Document(file_stream)
            except (BadZipFile, PackageNotFoundError, ValueError) as error:
                raise PaperExtractionError("This DOCX file could not be read.") from error
            parts = [paragraph.text for paragraph in document.paragraphs]
            parts.extend(
                " ".join(cell.text for cell in row.cells)
                for table in document.tables
                for row in table.rows
            )
            text = "\n".join(parts)
        elif extension == ".txt":
            content = file_stream.read()
            try:
                text = content.decode("utf-8-sig")
            except UnicodeDecodeError:
                try:
                    text = content.decode("cp1252")
                except UnicodeDecodeError as error:
                    raise PaperExtractionError("This text file is not valid UTF-8 or Windows text.") from error
        else:
            raise PaperExtractionError("Supported formats are PDF, DOCX, and TXT.")
    except ImportError as error:
        raise PaperExtractionError(
            "A file-reading dependency is missing. Install the project requirements and retry."
        ) from error

    return text


def extract_questions(filename: str, file_stream: BinaryIO) -> list[str]:
    return [
        question
        for _, question in extract_question_sets(filename, file_stream)
    ]


def extract_question_sets(
    filename: str,
    file_stream: BinaryIO,
) -> list[tuple[str | None, str]]:
    return [
        (set_label, question)
        for set_label, question, _ in extract_question_sets_with_evidence(
            filename, file_stream
        )
    ]


def extract_question_sets_with_evidence(
    filename: str,
    file_stream: BinaryIO,
) -> list[tuple[str | None, str, str]]:
    return [
        (set_label, question, evidence)
        for set_label, _, question, evidence in extract_question_sets_with_metadata(
            filename, file_stream
        )
    ]


def extract_question_sets_with_metadata(
    filename: str,
    file_stream: BinaryIO,
) -> list[tuple[str | None, int | None, str, str]]:
    question_sets, _ = extract_question_sets_and_document_text(filename, file_stream)
    return question_sets


def extract_question_sets_and_document_text(
    filename: str,
    file_stream: BinaryIO,
) -> tuple[list[tuple[str | None, int | None, str, str]], str]:
    text = extract_document_text(filename, file_stream)
    question_sets = split_question_sets_with_metadata(text)
    if not question_sets:
        raise PaperExtractionError("No readable question text was found in this file.")
    return question_sets, text