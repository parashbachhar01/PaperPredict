from typing import BinaryIO

from backend.extractor import (
    PaperExtractionError,
    extract_question_sets,
    extract_question_sets_and_document_text,
    extract_question_sets_with_metadata,
    extract_questions,
)


class PaperImportError(ValueError):
    pass


def import_paper(filename: str, file_stream: BinaryIO) -> list[str]:
    try:
        return extract_questions(filename, file_stream)
    except PaperExtractionError as error:
        raise PaperImportError(str(error)) from error


def import_paper_sets(
    filename: str,
    file_stream: BinaryIO,
) -> list[tuple[str | None, str]]:
    try:
        return extract_question_sets(filename, file_stream)
    except PaperExtractionError as error:
        raise PaperImportError(str(error)) from error


def import_paper_sets_with_evidence(
    filename: str,
    file_stream: BinaryIO,
) -> list[tuple[str | None, str, str]]:
    try:
        return [
            (set_label, question, evidence)
            for set_label, _, question, evidence
            in extract_question_sets_with_metadata(filename, file_stream)
        ]
    except PaperExtractionError as error:
        raise PaperImportError(str(error)) from error


def import_paper_sets_with_metadata(
    filename: str,
    file_stream: BinaryIO,
) -> list[tuple[str | None, int | None, str, str]]:
    try:
        return extract_question_sets_with_metadata(filename, file_stream)
    except PaperExtractionError as error:
        raise PaperImportError(str(error)) from error


def import_paper_sets_with_document_text(
    filename: str,
    file_stream: BinaryIO,
) -> tuple[list[tuple[str | None, int | None, str, str]], str]:
    try:
        return extract_question_sets_and_document_text(filename, file_stream)
    except PaperExtractionError as error:
        raise PaperImportError(str(error)) from error