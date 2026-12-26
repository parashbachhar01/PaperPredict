from __future__ import annotations

from io import BytesIO
from pathlib import Path

from flask import Flask, jsonify, request, send_file, send_from_directory
from werkzeug.exceptions import HTTPException
from werkzeug.utils import secure_filename

from backend.cleaner import (
    clean_question_text,
    split_question_sets_with_metadata,
)
from backend.database import (
    add_paper,
    delete_paper,
    get_paper_preview,
    get_questions_for_paper,
    get_questions_for_subject,
    initialize_database,
    list_papers,
    list_subjects,
    replace_paper_questions,
)
from backend.ollama import OLLAMA_MODEL, OllamaError, analyze_questions
from backend.preview import PaperPreviewError, create_pdf_preview, render_text_preview
from backend.scoring import (
    count_question_sets,
    rank_ollama_groups,
)
from backend.updater import (
    PaperImportError,
    import_paper_sets_with_document_text,
)


ROOT = Path(__file__).resolve().parent
STORAGE = ROOT / "storage"
STORAGE.mkdir(exist_ok=True)
DATABASE_PATH = STORAGE / "papers.db"
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
initialize_database(DATABASE_PATH)


@app.errorhandler(HTTPException)
def handle_http_error(error: HTTPException):
    return jsonify(error=error.description), error.code


@app.get("/")
def home():
    return send_from_directory(ROOT, "index.html")


@app.get("/api/papers")
def papers():
    return jsonify(papers=list_papers(DATABASE_PATH), subjects=list_subjects(DATABASE_PATH))


@app.get("/api/papers/<int:paper_id>/preview")
def paper_preview(paper_id: int):
    preview_pdf = get_paper_preview(DATABASE_PATH, paper_id)
    if preview_pdf is None:
        questions = get_questions_for_paper(DATABASE_PATH, paper_id)
        if not questions:
            return jsonify(error="Paper not found."), 404
        try:
            preview_pdf = render_text_preview(
                "Stored question text",
                "\n\n".join(questions),
            )
        except PaperPreviewError as error:
            return jsonify(error=str(error)), 503

    return send_file(
        BytesIO(preview_pdf),
        mimetype="application/pdf",
        as_attachment=False,
        download_name=f"paper-{paper_id}.pdf",
    )


def _reprocess_legacy_combined_papers(records: list[dict], subject: str) -> list[dict]:
    records_by_paper: dict[int, list[dict]] = {}
    for record in records:
        records_by_paper.setdefault(record["paper_id"], []).append(record)

    updated = False
    for paper_id, paper_records in records_by_paper.items():
        if (
            len(paper_records) >= 20
            or any(record["set_label"] is not None for record in paper_records)
            or max(len(record["text"]) for record in paper_records) < 300
        ):
            continue

        parsed_sets = split_question_sets_with_metadata(
            "\n".join(record["text"] for record in paper_records)
        )
        labels = [label for label, _, _, _ in parsed_sets]
        if (
            len(parsed_sets) < max(20, len(paper_records) * 2)
            or len({label for label in labels if label}) < 2
        ):
            continue

        updated = replace_paper_questions(
            DATABASE_PATH,
            paper_id,
            [question for _, _, question, _ in parsed_sets],
            labels,
            [evidence for _, _, _, evidence in parsed_sets],
            [number for _, number, _, _ in parsed_sets],
        ) or updated

    return get_questions_for_subject(DATABASE_PATH, subject) if updated else records


@app.delete("/api/papers/<int:paper_id>")
def remove_paper(paper_id: int):
    if not delete_paper(DATABASE_PATH, paper_id):
        return jsonify(error="Paper not found."), 404
    return jsonify(message="Paper and its saved questions and preview were deleted.")


@app.post("/api/papers")
def upload_paper():
    uploaded_file = request.files.get("paper")
    subject = request.form.get("subject", "").strip()
    year_text = request.form.get("year", "").strip()

    if uploaded_file is None or not uploaded_file.filename:
        return jsonify(error="Choose a past paper to upload."), 400
    if not subject or len(subject) > 100:
        return jsonify(error="Enter a subject name (up to 100 characters)."), 400

    filename = secure_filename(uploaded_file.filename)
    extension = Path(filename).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        return jsonify(error="Supported formats are PDF, DOCX, and TXT."), 400

    year = None
    if year_text:
        try:
            year = int(year_text)
        except ValueError:
            return jsonify(error="Year must be a number between 1800 and 2200."), 400
        if not 1800 <= year <= 2200:
            return jsonify(error="Year must be a number between 1800 and 2200."), 400

    file_data = uploaded_file.read()
    try:
        extracted_sets, document_text = import_paper_sets_with_document_text(
            filename, BytesIO(file_data)
        )
        preview_pdf = create_pdf_preview(filename, file_data)
    except PaperImportError as error:
        return jsonify(error=str(error)), 400
    except PaperPreviewError as error:
        return jsonify(error=str(error)), 503

    paper_id = add_paper(
        DATABASE_PATH,
        filename,
        subject,
        year,
        [question for _, _, question, _ in extracted_sets],
        preview_pdf=preview_pdf,
        set_labels=[label for label, _, _, _ in extracted_sets],
        set_evidence=[evidence for _, _, _, evidence in extracted_sets],
        question_numbers=[number for _, number, _, _ in extracted_sets],
        document_text=document_text,
    )
    return jsonify(
        message=(
            f"Added {len(extracted_sets)} questions from {filename}. "
            "PDF preview is ready."
        ),
        paper_id=paper_id,
        question_count=len(extracted_sets),
    ), 201


@app.post("/api/predict")
def predict():
    payload = request.get_json(silent=True) or {}
    if not isinstance(payload, dict):
        return jsonify(error="Prediction options must be sent as an object."), 400
    subject = str(payload.get("subject", "")).strip()
    if not subject:
        return jsonify(error="Choose a subject first."), 400

    records = get_questions_for_subject(DATABASE_PATH, subject)
    if not records:
        return jsonify(error="Add at least one past paper for this subject first."), 400
    records = _reprocess_legacy_combined_papers(records, subject)

    valid_records = []
    for record in records:
        question_text = clean_question_text(record["text"])
        if question_text:
            clean_record = dict(record)
            clean_record["text"] = question_text
            valid_records.append(clean_record)
    records = valid_records
    if not records:
        return jsonify(
            error=(
                "No readable question text is stored for this subject. The imported file "
                "may have contained only a CamScanner watermark; upload it again after OCR "
                "is available."
            )
        ), 400

    try:
        analysis = analyze_questions(records)
    except OllamaError as error:
        return jsonify(error=str(error)), 503
    predictions = rank_ollama_groups(
        records,
        analysis,
        limit=len(records),
    )

    return jsonify(
        subject=subject,
        paper_count=len({record["paper_id"] for record in records}),
        question_count=len(records),
        set_count=count_question_sets(records),
        model=OLLAMA_MODEL,
        predictions=predictions,
    )


if __name__ == "__main__":
    print("Open http://127.0.0.1:5000 in your browser.")
    app.run(host="127.0.0.1", port=5000, debug=False)