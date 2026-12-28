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
    add_question,
    delete_paper,
    delete_question,
    get_paper_preview,
    get_question_records_for_paper,
    get_questions_for_paper,
    get_questions_for_subject,
    initialize_database,
    list_papers,
    list_subjects,
    merge_questions,
    replace_paper_questions,
    split_question,
    update_question,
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


def _paper_exists(paper_id: int) -> bool:
    return any(paper["id"] == paper_id for paper in list_papers(DATABASE_PATH))


@app.get("/api/papers/<int:paper_id>/questions")
def paper_questions(paper_id: int):
    if not _paper_exists(paper_id):
        return jsonify(error="Paper not found."), 404
    questions = get_question_records_for_paper(DATABASE_PATH, paper_id)
    for question in questions:
        question["verified"] = bool(question["verified"])
    return jsonify(questions=questions)


@app.post("/api/papers/<int:paper_id>/questions")
def create_paper_question(paper_id: int):
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error="Question details must be sent as an object."), 400
    text = payload.get("text")
    set_label = payload.get("set_label")
    if not isinstance(text, str) or not text.strip():
        return jsonify(error="Enter question text."), 400
    if set_label is not None and (
        not isinstance(set_label, str) or len(set_label.strip()) > 100
    ):
        return jsonify(error="Set label must be up to 100 characters."), 400
    question_id = add_question(
        DATABASE_PATH,
        paper_id,
        text.strip(),
        set_label.strip() or None if isinstance(set_label, str) else None,
    )
    if question_id is None:
        return jsonify(error="Paper not found."), 404
    return jsonify(message="Question added.", question_id=question_id), 201


@app.patch("/api/papers/<int:paper_id>/questions/<int:question_id>")
def edit_paper_question(paper_id: int, question_id: int):
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error="Question updates must be sent as an object."), 400
    text = payload.get("text")
    verified = payload.get("verified")
    if "text" in payload and (not isinstance(text, str) or not text.strip()):
        return jsonify(error="Question text cannot be empty."), 400
    if "verified" in payload and type(verified) is not bool:
        return jsonify(error="Verified must be true or false."), 400
    if "text" not in payload and "verified" not in payload:
        return jsonify(error="Provide question text or verification status."), 400
    if not update_question(
        DATABASE_PATH,
        paper_id,
        question_id,
        text.strip() if isinstance(text, str) else None,
        verified,
    ):
        return jsonify(error="Question not found."), 404
    return jsonify(message="Question updated.")


@app.delete("/api/papers/<int:paper_id>/questions/<int:question_id>")
def remove_paper_question(paper_id: int, question_id: int):
    if not delete_question(DATABASE_PATH, paper_id, question_id):
        return jsonify(error="Question not found."), 404
    return jsonify(message="Question deleted.")


@app.post("/api/papers/<int:paper_id>/questions/merge")
def merge_paper_questions(paper_id: int):
    payload = request.get_json(silent=True)
    question_ids = payload.get("question_ids") if isinstance(payload, dict) else None
    if (
        not isinstance(question_ids, list)
        or not all(type(question_id) is int for question_id in question_ids)
    ):
        return jsonify(error="Select question IDs to merge."), 400
    try:
        question_id = merge_questions(DATABASE_PATH, paper_id, question_ids)
    except ValueError as error:
        return jsonify(error=str(error)), 400
    return jsonify(message="Questions merged.", question_id=question_id)


@app.post("/api/papers/<int:paper_id>/questions/<int:question_id>/split")
def split_paper_question(paper_id: int, question_id: int):
    payload = request.get_json(silent=True)
    parts = payload.get("parts") if isinstance(payload, dict) else None
    if not isinstance(parts, list) or not all(isinstance(part, str) for part in parts):
        return jsonify(error="Provide the resulting question parts."), 400
    try:
        question_ids = split_question(DATABASE_PATH, paper_id, question_id, parts)
    except ValueError as error:
        return jsonify(error=str(error)), 400
    return jsonify(message="Question split.", question_ids=question_ids)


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