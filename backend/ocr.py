from io import BytesIO

import numpy as np

_engine = None


class OCRUnavailableError(RuntimeError):
    pass


def extract_pdf_page_texts(
    pdf_data: bytes,
    page_numbers: list[int] | None = None,
) -> dict[int, str]:
    global _engine

    try:
        import pymupdf
        from PIL import Image
        from rapidocr_onnxruntime import RapidOCR
    except ImportError as error:
        raise OCRUnavailableError(
            "OCR dependencies are missing. Install the project requirements and retry."
        ) from error

    if _engine is None:
        try:
            _engine = RapidOCR()
        except (OSError, RuntimeError) as error:
            raise OCRUnavailableError(
                f"The local OCR model could not be loaded: {error}"
            ) from error

    try:
        document = pymupdf.open(stream=pdf_data, filetype="pdf")
    except (RuntimeError, ValueError) as error:
        raise OCRUnavailableError("The PDF could not be opened for OCR.") from error

    page_text = {}
    try:
        if page_numbers is None:
            page_numbers = range(len(document))
        for page_index in page_numbers:
            page_number = page_index + 1
            if not 0 <= page_index < len(document):
                raise OCRUnavailableError(
                    f"PDF page {page_number} is outside the document."
                )
            page = document[page_index]
            try:
                pixmap = page.get_pixmap(matrix=pymupdf.Matrix(2.5, 2.5), alpha=False)
                image = Image.open(BytesIO(pixmap.tobytes("png")))
            except (OSError, RuntimeError, ValueError) as error:
                raise OCRUnavailableError(
                    f"Could not render PDF page {page_number} for OCR."
                ) from error

            try:
                result, _ = _engine(np.asarray(image.convert("RGB"))[:, :, ::-1].copy())
            except (OSError, RuntimeError, ValueError) as error:
                raise OCRUnavailableError(f"OCR failed on PDF page {page_number}: {error}") from error
            if result:
                page_text[page_index] = "\n".join(
                    str(line[1]) for line in result if len(line) > 1
                )
            else:
                page_text[page_index] = ""
    finally:
        document.close()
    return page_text


def extract_pdf_text(pdf_data: bytes) -> str:
    page_text = extract_pdf_page_texts(pdf_data)
    page_numbers = sorted(page_text)
    return "\n".join(page_text[index] for index in page_numbers)