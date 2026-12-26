from contextlib import contextmanager
import sqlite3
from collections.abc import Generator
from pathlib import Path


@contextmanager
def _connect(database_path: Path) -> Generator[sqlite3.Connection, None, None]:
    connection = sqlite3.connect(database_path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def initialize_database(database_path: Path) -> None:
    database_path.parent.mkdir(parents=True, exist_ok=True)
    with _connect(database_path) as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS papers (
                id INTEGER PRIMARY KEY,
                filename TEXT NOT NULL,
                subject TEXT NOT NULL COLLATE NOCASE,
                year INTEGER,
                document_text TEXT,
                added_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS questions (
                id INTEGER PRIMARY KEY,
                paper_id INTEGER NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
                question_text TEXT NOT NULL,
                set_label TEXT,
                set_evidence TEXT,
                question_number INTEGER
            );
            CREATE TABLE IF NOT EXISTS paper_previews (
                paper_id INTEGER PRIMARY KEY REFERENCES papers(id) ON DELETE CASCADE,
                pdf_data BLOB NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_papers_subject ON papers(subject);
            CREATE INDEX IF NOT EXISTS idx_questions_paper ON questions(paper_id);
            """
        )
        question_columns = {
            str(row["name"])
            for row in connection.execute("PRAGMA table_info(questions)").fetchall()
        }
        if "set_label" not in question_columns:
            connection.execute("ALTER TABLE questions ADD COLUMN set_label TEXT")
        if "set_evidence" not in question_columns:
            connection.execute("ALTER TABLE questions ADD COLUMN set_evidence TEXT")
        if "question_number" not in question_columns:
            connection.execute("ALTER TABLE questions ADD COLUMN question_number INTEGER")
        paper_columns = {
            str(row["name"])
            for row in connection.execute("PRAGMA table_info(papers)").fetchall()
        }
        if "document_text" not in paper_columns:
            connection.execute("ALTER TABLE papers ADD COLUMN document_text TEXT")


def add_paper(
    database_path: Path,
    filename: str,
    subject: str,
    year: int | None,
    questions: list[str],
    preview_pdf: bytes | None = None,
    set_labels: list[str | None] | None = None,
    set_evidence: list[str | None] | None = None,
    question_numbers: list[int | None] | None = None,
    document_text: str | None = None,
) -> int:
    if set_labels is not None and len(set_labels) != len(questions):
        raise ValueError("Each question must have one set label.")
    if set_evidence is not None and len(set_evidence) != len(questions):
        raise ValueError("Each question must have one set evidence value.")
    if question_numbers is not None and len(question_numbers) != len(questions):
        raise ValueError("Each question must have one question number.")
    question_rows = [
        (
            question,
            set_labels[index] if set_labels is not None else None,
            set_evidence[index] if set_evidence is not None else None,
            question_numbers[index] if question_numbers is not None else None,
        )
        for index, question in enumerate(questions)
    ]
    with _connect(database_path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO papers (filename, subject, year, document_text)
            VALUES (?, ?, ?, ?)
            """,
            (filename, subject, year, document_text),
        )
        paper_id = int(cursor.lastrowid)
        connection.executemany(
            """
            INSERT INTO questions
                (paper_id, question_text, set_label, set_evidence, question_number)
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                (paper_id, question, set_label, evidence, question_number)
                for question, set_label, evidence, question_number in question_rows
            ],
        )
        if preview_pdf is not None:
            connection.execute(
                "INSERT INTO paper_previews (paper_id, pdf_data) VALUES (?, ?)",
                (paper_id, preview_pdf),
            )
        return paper_id


def replace_paper_questions(
    database_path: Path,
    paper_id: int,
    questions: list[str],
    set_labels: list[str | None],
    set_evidence: list[str | None] | None = None,
    question_numbers: list[int | None] | None = None,
) -> bool:
    if len(set_labels) != len(questions):
        raise ValueError("Each question must have one set label.")
    if set_evidence is not None and len(set_evidence) != len(questions):
        raise ValueError("Each question must have one set evidence value.")
    if question_numbers is not None and len(question_numbers) != len(questions):
        raise ValueError("Each question must have one question number.")
    evidence_values = set_evidence or [None] * len(questions)
    question_number_values = question_numbers or [None] * len(questions)
    with _connect(database_path) as connection:
        paper = connection.execute(
            "SELECT id FROM papers WHERE id = ?",
            (paper_id,),
        ).fetchone()
        if paper is None:
            return False
        connection.execute("DELETE FROM questions WHERE paper_id = ?", (paper_id,))
        connection.executemany(
            """
            INSERT INTO questions
                (paper_id, question_text, set_label, set_evidence, question_number)
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                (paper_id, question, set_label, evidence, question_number)
                for question, set_label, evidence, question_number in zip(
                    questions,
                    set_labels,
                    evidence_values,
                    question_number_values,
                )
            ],
        )
        return True


def delete_paper(database_path: Path, paper_id: int) -> bool:
    with _connect(database_path) as connection:
        cursor = connection.execute(
            "DELETE FROM papers WHERE id = ?",
            (paper_id,),
        )
        return cursor.rowcount > 0


def get_paper_preview(database_path: Path, paper_id: int) -> bytes | None:
    with _connect(database_path) as connection:
        row = connection.execute(
            "SELECT pdf_data FROM paper_previews WHERE paper_id = ?",
            (paper_id,),
        ).fetchone()
    return bytes(row["pdf_data"]) if row is not None else None


def get_document_texts_for_subject(
    database_path: Path,
    subject: str,
) -> dict[int, str]:
    with _connect(database_path) as connection:
        rows = connection.execute(
            """
            SELECT id, document_text
            FROM papers
            WHERE subject = ? COLLATE NOCASE
            """,
            (subject,),
        ).fetchall()
    return {
        int(row["id"]): str(row["document_text"])
        for row in rows
        if row["document_text"] is not None
    }


def set_paper_document_text(
    database_path: Path,
    paper_id: int,
    document_text: str,
) -> bool:
    with _connect(database_path) as connection:
        cursor = connection.execute(
            "UPDATE papers SET document_text = ? WHERE id = ?",
            (document_text, paper_id),
        )
    return cursor.rowcount > 0


def get_questions_for_paper(database_path: Path, paper_id: int) -> list[str]:
    with _connect(database_path) as connection:
        rows = connection.execute(
            """
            SELECT question_text
            FROM questions
            WHERE paper_id = ?
            ORDER BY id
            """,
            (paper_id,),
        ).fetchall()
    return [str(row["question_text"]) for row in rows]


def list_papers(database_path: Path) -> list[dict]:
    with _connect(database_path) as connection:
        rows = connection.execute(
            """
            SELECT p.id, p.filename, p.subject, p.year, p.added_at,
                   COUNT(q.id) AS question_count
            FROM papers AS p
            LEFT JOIN questions AS q ON q.paper_id = p.id
            GROUP BY p.id
            ORDER BY p.subject COLLATE NOCASE, p.year DESC, p.added_at DESC
            """
        ).fetchall()
    return [dict(row) for row in rows]


def list_subjects(database_path: Path) -> list[str]:
    with _connect(database_path) as connection:
        rows = connection.execute(
            "SELECT DISTINCT subject FROM papers ORDER BY subject COLLATE NOCASE"
        ).fetchall()
    return [str(row["subject"]) for row in rows]


def get_questions_for_subject(database_path: Path, subject: str) -> list[dict]:
    with _connect(database_path) as connection:
        rows = connection.execute(
            """
            SELECT q.id, q.paper_id, q.question_text AS text,
                   q.set_label, q.set_evidence, q.question_number,
                   p.filename, p.year, p.added_at
            FROM questions AS q
            JOIN papers AS p ON p.id = q.paper_id
            WHERE p.subject = ? COLLATE NOCASE
            ORDER BY p.year, p.added_at, q.id
            """,
            (subject,),
        ).fetchall()
    return [dict(row) for row in rows]