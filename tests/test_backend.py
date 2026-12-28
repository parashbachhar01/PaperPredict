from io import BytesIO
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.cleaner import (
    clean_question_text,
    split_question_sets,
    split_question_sets_with_evidence,
    split_question_sets_with_metadata,
    split_questions,
)
from backend.database import (
    add_paper,
    delete_paper,
    get_paper_preview,
    get_document_texts_for_subject,
    get_question_records_for_paper,
    get_questions_for_paper,
    get_questions_for_subject,
    initialize_database,
    list_papers,
    list_subjects,
    replace_paper_questions,
)
from backend.extractor import extract_questions
from backend.preview import create_pdf_preview
from backend.ollama import (
    OllamaError,
    _merge_question_groups,
    _validate_result,
    _verify_year,
    analyze_questions,
)
from backend.scoring import rank_ollama_groups
from pypdf import PdfReader, PdfWriter


class CleanerTests(unittest.TestCase):
    def test_splits_numbered_questions_and_discards_paper_heading(self):
        text = (
            "BIOLOGY FINAL EXAM\n\n"
            "Question 1. Explain cell division.\n"
            "Include the stages.\n"
            "Q2) Describe photosynthesis."
        )
        self.assertEqual(
            split_questions(text),
            [
                "Explain cell division.\nInclude the stages.",
                "Describe photosynthesis.",
            ],
        )

    def test_falls_back_to_paragraphs_and_preserves_repeated_questions(self):
        self.assertEqual(
            split_questions("Define osmosis.\n\nExplain diffusion.\n\nDefine osmosis."),
            ["Define osmosis.", "Explain diffusion.", "Define osmosis."],
        )

    def test_extracts_questions_from_utf8_text_file(self):
        from io import BytesIO

        questions = extract_questions(
            "past-paper.txt",
            BytesIO("1. Explain mitosis.\n2. Define osmosis.".encode("utf-8")),
        )
        self.assertEqual(len(questions), 2)

    def test_preserves_identical_numbered_questions_as_separate_occurrences(self):
        self.assertEqual(
            split_questions("1. Define osmosis.\n2. Define osmosis."),
            ["Define osmosis.", "Define osmosis."],
        )

    def test_discards_standalone_camscanner_watermark(self):
        self.assertEqual(split_questions("CamScanner"), [])

    def test_discards_ocr_header_and_fragment_lines(self):
        noisy_text = (
            "PURBANCHALUNIVERSITY\n"
            "3\n8\n3\n"
            "strategies for the Knapsack\n"
            "W\n#3\n9\n4\np(a)"
        )
        self.assertEqual(
            split_questions(noisy_text),
            ["strategies for the Knapsack"],
        )
        self.assertEqual(clean_question_text(noisy_text), "strategies for the Knapsack")

    def test_removes_exam_instructions_and_course_header(self):
        paper_text = (
            "\u624b\u738b\n"
            "BEG371CO: Algorithm Analysis & Design (New Course)\n"
            "Instructions:\n"
            "DearStudents!\n"
            "This model of examination is for you as the end of your current semester.\n"
            "Follow the following instructions without fail.\n"
            "Donotwriteyournameintheanswer-sheet(s).\n"
            "Alltheanswer-sheetsshouldbesenttocollegethroughyourapprovedemail.\n"
            "Donot write questions in the answer-sheet but mention clearly the question number.\n"
            "The figures in the margin indicate full marks.\n"
            "AnswerEIGHT questions.\n"
            "1. Explain algorithm analysis.\n"
        )

        self.assertEqual(split_questions(paper_text), ["Explain algorithm analysis."])
        self.assertEqual(clean_question_text(paper_text), "Explain algorithm analysis.")

    def test_splits_ocr_question_prompts_and_labels_years_in_one_pdf(self):
        question_sets = split_question_sets(
            "2024\n"
            "1. Explain cell division.\n"
            "2(a) Define osmosis.\n"
            "2023\n"
            "1.Explain cell division.\n"
            "2. Describe diffusion.\n"
        )
        self.assertEqual(
            question_sets,
            [
                ("2024", "Explain cell division."),
                ("2024", "Define osmosis."),
                ("2023", "Explain cell division."),
                ("2023", "Describe diffusion."),
            ],
        )

    def test_retains_ocr_heading_evidence_for_year_verification(self):
        question_sets = split_question_sets_with_evidence(
            "2024\n1. Explain cell division.\n"
            "2023\n1. Describe cell division.\n"
        )

        self.assertEqual(question_sets[0][0:2], ("2024", "Explain cell division."))
        self.assertIn("2024", question_sets[0][2])
        self.assertEqual(question_sets[1][0:2], ("2023", "Describe cell division."))
        self.assertIn("2023", question_sets[1][2])

    def test_preserves_original_question_numbers_with_each_set(self):
        question_sets = split_question_sets_with_metadata(
            "2024\n17. Explain cell division.\n"
            "2023\n4(a) Describe cell division.\n"
        )

        self.assertEqual(
            question_sets,
            [
                ("2024", 17, "Explain cell division.", "2024"),
                ("2023", 4, "Describe cell division.", "2023"),
            ],
        )

    def test_splits_ocr_question_numbers_without_spaces(self):
        self.assertEqual(
            split_questions(
                "13.Write any two characteristics of Greedy Algorithms.\n"
                "2(a) Explain binary search."
            ),
            [
                "Write any two characteristics of Greedy Algorithms.",
                "Explain binary search.",
            ],
        )

    def test_scanned_pdf_uses_ocr_and_ignores_camscanner_watermark(self):
        pdf_buffer = BytesIO()
        writer = PdfWriter()
        writer.add_blank_page(width=612, height=792)
        writer.write(pdf_buffer)
        pdf_buffer.seek(0)

        with patch(
            "backend.extractor.extract_pdf_text",
            return_value="CamScanner\nQ1. Explain cell division.",
        ):
            questions = extract_questions("scan.pdf", pdf_buffer)

        self.assertEqual(questions, ["Explain cell division."])

    def test_scanned_pages_in_mixed_pdf_are_ocrd(self):
        from unittest.mock import Mock

        pages = [Mock(), Mock()]
        pages[0].extract_text.return_value = "Q1. Searchable question."
        pages[1].extract_text.return_value = ""
        reader = Mock(pages=pages)
        with (
            patch("pypdf.PdfReader", return_value=reader),
            patch(
                "backend.extractor.extract_pdf_page_texts",
                return_value={1: "Q2. Scanned question."},
            ) as extract_pages,
        ):
            questions = extract_questions("mixed.pdf", BytesIO(b"pdf data"))

        self.assertEqual(
            questions,
            ["Searchable question.", "Scanned question."],
        )
        extract_pages.assert_called_once_with(b"pdf data", [1])


class DatabaseTests(unittest.TestCase):
    def test_saves_and_retrieves_papers_by_subject_case_insensitively(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = Path(temporary_directory) / "papers.db"
            initialize_database(database_path)
            add_paper(database_path, "biology.txt", "Biology", 2024, ["Explain mitosis."])

            self.assertEqual(list_subjects(database_path), ["Biology"])
            self.assertEqual(
                get_questions_for_subject(database_path, "biology")[0]["text"],
                "Explain mitosis.",
            )
            self.assertEqual(list_papers(database_path)[0]["question_count"], 1)

    def test_deleting_paper_removes_its_questions_and_preview(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = Path(temporary_directory) / "papers.db"
            initialize_database(database_path)
            paper_id = add_paper(
                database_path,
                "biology.txt",
                "Biology",
                2024,
                ["Explain mitosis."],
                preview_pdf=b"%PDF-preview",
            )

            self.assertTrue(delete_paper(database_path, paper_id))
            self.assertEqual(get_questions_for_paper(database_path, paper_id), [])
            self.assertIsNone(get_paper_preview(database_path, paper_id))
            self.assertEqual(list_papers(database_path), [])
            self.assertFalse(delete_paper(database_path, paper_id))

    def test_replaces_questions_with_detected_set_labels(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = Path(temporary_directory) / "papers.db"
            initialize_database(database_path)
            paper_id = add_paper(
                database_path,
                "combined.txt",
                "Biology",
                None,
                ["Unsplit contents"],
            )

            self.assertTrue(
                replace_paper_questions(
                    database_path,
                    paper_id,
                    ["Explain cell division.", "Define osmosis."],
                    ["2024", "2023"],
                    ["2024\nQ1 Explain...", "2023\nQ1 Define..."],
                    [1, 2],
                )
            )
            records = get_questions_for_subject(database_path, "Biology")
            self.assertEqual(
                [
                    (
                        record["text"],
                        record["set_label"],
                        record["set_evidence"],
                        record["question_number"],
                    )
                    for record in records
                ],
                [
                    ("Explain cell division.", "2024", "2024\nQ1 Explain...", 1),
                    ("Define osmosis.", "2023", "2023\nQ1 Define...", 2),
                ],
            )

    def test_adds_evidence_column_to_an_existing_database(self):
        import sqlite3

        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = Path(temporary_directory) / "papers.db"
            with sqlite3.connect(database_path) as connection:
                connection.executescript(
                    """
                    CREATE TABLE papers (
                        id INTEGER PRIMARY KEY,
                        filename TEXT NOT NULL,
                        subject TEXT NOT NULL COLLATE NOCASE,
                        year INTEGER,
                        added_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                    );
                    CREATE TABLE questions (
                        id INTEGER PRIMARY KEY,
                        paper_id INTEGER NOT NULL REFERENCES papers(id),
                        question_text TEXT NOT NULL,
                        set_label TEXT
                    );
                    """
                )
            connection.close()

            initialize_database(database_path)
            paper_id = add_paper(
                database_path,
                "new.txt",
                "Biology",
                None,
                ["Explain mitosis."],
                set_evidence=["2024\nQ1 Explain mitosis."],
                question_numbers=[8],
                document_text="2024\nQ1 Explain mitosis.",
            )

            self.assertEqual(
                get_document_texts_for_subject(database_path, "Biology"),
                {paper_id: "2024\nQ1 Explain mitosis."},
            )
            self.assertEqual(
                (
                    get_question_records_for_paper(database_path, paper_id)[0]["set_evidence"],
                    get_question_records_for_paper(database_path, paper_id)[0]["question_number"],
                    get_question_records_for_paper(database_path, paper_id)[0]["verified"],
                ),
                ("2024\nQ1 Explain mitosis.", 8, 0),
            )


class PreviewTests(unittest.TestCase):
    def test_text_uploads_generate_readable_pdf_previews(self):
        preview = create_pdf_preview(
            "questions.txt",
            b"Q1. Define osmosis.\nQ2. Explain diffusion.",
        )
        page_text = PdfReader(BytesIO(preview)).pages[0].extract_text()

        self.assertIn("Define osmosis", page_text)
        self.assertIn("Explain diffusion", page_text)

    def test_docx_uploads_generate_readable_pdf_previews(self):
        from docx import Document

        document = Document()
        document.add_paragraph("Q1. Explain cell division.")
        file_data = BytesIO()
        document.save(file_data)

        preview = create_pdf_preview("questions.docx", file_data.getvalue())
        page_text = PdfReader(BytesIO(preview)).pages[0].extract_text()

        self.assertIn("Explain cell division", page_text)

    def test_pdf_uploads_keep_the_original_pdf_bytes(self):
        original_pdf = BytesIO()
        writer = PdfWriter()
        writer.add_blank_page(width=612, height=792)
        writer.write(original_pdf)

        self.assertEqual(
            create_pdf_preview("questions.pdf", original_pdf.getvalue()),
            original_pdf.getvalue(),
        )


class ScoringTests(unittest.TestCase):
    def test_ranks_more_than_ten_repeated_groups_by_default(self):
        records = []
        groups = []
        for index in range(12):
            first_id = index * 2 + 1
            records.extend([
                {
                    "id": first_id,
                    "paper_id": first_id,
                    "set_label": None,
                    "filename": f"{first_id}.txt",
                    "text": f"Question {index}",
                },
                {
                    "id": first_id + 1,
                    "paper_id": first_id + 1,
                    "set_label": None,
                    "filename": f"{first_id + 1}.txt",
                    "text": f"Question {index}",
                },
            ])
            groups.append({
                "question_ids": [first_id, first_id + 1],
                "match_reason": "Same question.",
            })

        predictions = rank_ollama_groups(
            records,
            {"groups": groups, "verified_years": {}},
        )

        self.assertEqual(len(predictions), 12)

    def test_ranks_qwen_groups_by_question_recurrence_across_sets(self):
        records = [
            {"id": 1, "paper_id": 1, "set_label": None, "year": 2022, "filename": "22.txt", "text": "Cell division"},
            {"id": 2, "paper_id": 2, "set_label": None, "year": 2023, "filename": "23.txt", "text": "Mitosis and cell division"},
            {"id": 3, "paper_id": 3, "set_label": None, "year": 2024, "filename": "24.txt", "text": "Stages of cell division"},
            {"id": 4, "paper_id": 4, "set_label": None, "year": 2024, "filename": "24b.txt", "text": "Define osmosis"},
        ]
        analysis = {
            "groups": [
                {
                    "question_ids": [1, 2, 3],
                    "match_reason": "All ask for an explanation of cell division.",
                }
            ],
            "verified_years": {},
        }

        predictions = rank_ollama_groups(records, analysis, limit=2)

        self.assertEqual(predictions[0]["support_count"], 3)
        self.assertEqual(predictions[0]["coverage"], 75)
        self.assertEqual(len(predictions[0]["support"]), 3)
        self.assertEqual(
            {item["text"] for item in predictions[0]["support"]},
            {"Cell division", "Mitosis and cell division", "Stages of cell division"},
        )

    def test_counts_repeated_questions_across_sets_inside_one_file(self):
        records = [
            {
                "id": 1,
                "paper_id": 1,
                "year": None,
                "set_label": "2024",
                "filename": "combined.pdf",
                "text": "Explain cell division.",
            },
            {
                "id": 2,
                "paper_id": 1,
                "year": None,
                "set_label": "2023",
                "filename": "combined.pdf",
                "text": "Describe cell division.",
            },
        ]
        predictions = rank_ollama_groups(
            records,
            {
                "groups": [
                    {"question_ids": [1, 2], "match_reason": "Same question."}
                ],
                "verified_years": {},
            },
        )

        self.assertEqual(len(predictions), 1)
        self.assertEqual(predictions[0]["occurrence_count"], 2)
        self.assertEqual(predictions[0]["paper_count"], 1)
        self.assertEqual(predictions[0]["set_count"], 2)
        self.assertEqual(predictions[0]["coverage"], 100)
        self.assertEqual(predictions[0]["support"][0]["year_status"], "unverified")

    def test_merges_approved_matches_transitively_across_multiple_sets(self):
        records = [
            {"id": 1, "paper_id": 1, "set_label": "2024"},
            {"id": 2, "paper_id": 1, "set_label": "2023"},
            {"id": 3, "paper_id": 1, "set_label": "2022"},
        ]
        question_records = {record["id"]: record for record in records}

        groups = _merge_question_groups(
            [
                {"question_ids": [1, 2], "match_reason": "Pair one."},
                {"question_ids": [2, 3], "match_reason": "Pair two."},
            ],
            question_records,
        )

        self.assertEqual(groups[0]["question_ids"], [1, 2, 3])


class OllamaTests(unittest.TestCase):
    def test_distinguishes_local_model_timeout_from_connection_failure(self):
        records = [
            {
                "id": 1,
                "paper_id": 1,
                "set_label": "2024",
                "text": "Explain cell division.",
            }
        ]

        with patch("backend.ollama.urlopen", side_effect=TimeoutError("timed out")):
            with self.assertRaisesRegex(OllamaError, "request timed out"):
                analyze_questions(records)

    def test_groups_paraphrases_and_verifies_year_only_from_quoted_evidence(self):
        import json
        from io import BytesIO

        from backend.ollama import OLLAMA_MODEL

        records = [
            {
                "id": 11,
                "paper_id": 1,
                "set_label": "2024",
                "set_evidence": "2024\n1. Explain cell division.",
                "text": "Explain cell division.",
            },
            {
                "id": 12,
                "paper_id": 1,
                "set_label": "2023",
                "set_evidence": "2023\n1. Describe cell division.",
                "text": "Describe cell division.",
            },
        ]
        model_result = {
            "groups": [
                {
                    "question_ids": [11, 12],
                    "match_reason": "Both ask for an explanation of cell division.",
                }
            ],
            "set_years": [
                {"set_id": "s1", "year": 2024, "evidence_quote": "2024"},
                {"set_id": "s2", "year": 2023, "evidence_quote": "2023"},
            ],
        }
        def ollama_response(result):
            return BytesIO(
                json.dumps(
                    {"message": {"content": json.dumps(result)}}
                ).encode()
            )

        with patch(
            "backend.ollama.urlopen",
            return_value=ollama_response(model_result),
        ) as open_url:
            analysis = analyze_questions(records)

        self.assertEqual(analysis["groups"][0]["question_ids"], [11, 12])
        self.assertEqual(analysis["verified_years"][(1, "2024")]["year"], 2024)
        self.assertTrue(analysis["verified_years"][(1, "2023")]["verified"])
        request = open_url.call_args_list[0].args[0]
        self.assertIn(OLLAMA_MODEL, request.data.decode())
        request_payload = json.loads(request.data)
        model_input = json.loads(request_payload["messages"][1]["content"])
        self.assertNotIn("papers", model_input)
        self.assertEqual(len(model_input["questions"]), 2)
        self.assertEqual(len(model_input["sets"]), 2)
        self.assertEqual(open_url.call_count, 1)

    def test_rejects_question_ids_not_present_in_input(self):
        import json
        from io import BytesIO

        result = {
            "groups": [
                {"question_ids": [1, 999], "match_reason": "Same question"}
            ],
            "set_years": [],
        }
        response = BytesIO(
            json.dumps(
                {"message": {"content": json.dumps(result)}}
            ).encode()
        )
        records = [
            {"id": 1, "paper_id": 1, "set_label": "2024", "text": "Question A"},
            {"id": 2, "paper_id": 1, "set_label": "2023", "text": "Question B"},
        ]

        with patch("backend.ollama.urlopen", return_value=response):
            with self.assertRaisesRegex(OllamaError, "question ID"):
                analyze_questions(records)

    def test_validates_grouped_matches_without_redundant_pairs(self):
        question_records = {
            1: {"paper_id": 1, "set_label": "2024"},
            2: {"paper_id": 1, "set_label": "2024"},
            3: {"paper_id": 2, "set_label": "2023"},
            4: {"paper_id": 3, "set_label": "2022"},
        }
        set_records = {
            (1, "2024"): {"set_id": "s1", "evidence": ""},
            (2, "2023"): {"set_id": "s2", "evidence": ""},
            (3, "2022"): {"set_id": "s3", "evidence": ""},
        }

        result = _validate_result(
            {
                "groups": [{
                    "question_ids": [1, 2, 3, 4],
                    "match_reason": "Same recurring topic.",
                }],
                "set_years": [],
            },
            question_records,
            set_records,
        )

        self.assertEqual(result["groups"][0]["question_ids"], [1, 3, 4])

    def test_matches_same_topic_despite_different_question_forms(self):
        import json
        from io import BytesIO

        result = {
            "groups": [{
                "question_ids": [1, 2],
                "match_reason": "Both are about dynamic programming, in different forms.",
            }],
            "set_years": [],
        }
        response = BytesIO(
            json.dumps(
                {"message": {"content": json.dumps(result)}}
            ).encode()
        )
        records = [
            {
                "id": 1,
                "paper_id": 1,
                "set_label": "2018",
                "text": "What is dynamic programming? How does it differ from greedy methods?",
            },
            {
                "id": 2,
                "paper_id": 1,
                "set_label": "2016",
                "text": "Write short notes on dynamic programming technique.",
            },
        ]

        with patch("backend.ollama.urlopen", return_value=response):
            analysis = analyze_questions(records)

        self.assertEqual(analysis["groups"][0]["question_ids"], [1, 2])

    def test_keeps_a_match_reason_even_when_it_uses_different_vocabulary(self):
        records = [
            {
                "id": 1,
                "paper_id": 1,
                "set_label": "2018",
                "text": "What is dynamic programming? How does it differ from greedy methods?",
            },
            {
                "id": 2,
                "paper_id": 1,
                "set_label": "2016",
                "text": "Write short notes on dynamic programming technique.",
            },
        ]
        question_records = {record["id"]: record for record in records}
        set_records = {
            (record["paper_id"], record["set_label"]): {
                "set_id": f"s{index}",
                "label": record["set_label"],
                "evidence": "",
            }
            for index, record in enumerate(records, start=1)
        }

        analysis = _validate_result(
            {
                "groups": [{
                    "question_ids": [1, 2],
                    "match_reason": (
                        "Both ask about dynamic programming and its differences "
                        "with greedy methods."
                    ),
                }],
                "set_years": [],
            },
            question_records,
            set_records,
        )

        self.assertEqual(analysis["groups"][0]["question_ids"], [1, 2])

    def test_unverifies_missing_or_conflicting_year_evidence(self):
        self.assertIsNone(_verify_year(2024, "2024", ""))
        self.assertIsNone(_verify_year(2024, "2024", "2024\n2023"))
        self.assertIsNone(_verify_year(2024, "2023", "2024"))
        self.assertEqual(_verify_year(2024, "2024", "2024\nQuestion text"), 2024)
        self.assertEqual(_verify_year(None, "", "2024"), 2024)


class ApiTests(unittest.TestCase):
    def test_question_review_can_edit_verify_split_merge_add_and_delete(self):
        import app as application

        original_database_path = application.DATABASE_PATH
        try:
            with tempfile.TemporaryDirectory() as temporary_directory:
                application.DATABASE_PATH = Path(temporary_directory) / "papers.db"
                initialize_database(application.DATABASE_PATH)
                paper_id = add_paper(
                    application.DATABASE_PATH,
                    "review.txt",
                    "Biology",
                    2024,
                    ["Incorrect fragment", "Existing question", "Unrelated set question"],
                    set_labels=["Set A", "Set A", "Set B"],
                    question_numbers=[1, 2, 1],
                )
                client = application.app.test_client()
                initial = client.get(f"/api/papers/{paper_id}/questions")
                self.assertEqual(initial.status_code, 200)
                self.assertEqual(len(initial.json["questions"]), 3)
                self.assertFalse(initial.json["questions"][0]["verified"])
                question_ids = [
                    question["id"] for question in initial.json["questions"]
                ]

                edit_response = client.patch(
                    f"/api/papers/{paper_id}/questions/{question_ids[0]}",
                    json={"text": "Corrected first part", "verified": True},
                )
                self.assertEqual(edit_response.status_code, 200)
                self.assertEqual(
                    get_question_records_for_paper(
                        application.DATABASE_PATH, paper_id
                    )[0]["verified"],
                    1,
                )

                split_response = client.post(
                    f"/api/papers/{paper_id}/questions/{question_ids[0]}/split",
                    json={"parts": ["Corrected first part", "Second part"]},
                )
                self.assertEqual(split_response.status_code, 200)
                split_ids = split_response.json["question_ids"]
                self.assertEqual(len(split_ids), 2)
                self.assertEqual(
                    get_question_records_for_paper(
                        application.DATABASE_PATH, paper_id
                    )[0]["verified"],
                    0,
                )

                merge_response = client.post(
                    f"/api/papers/{paper_id}/questions/merge",
                    json={"question_ids": split_ids},
                )
                self.assertEqual(merge_response.status_code, 200)
                merged = get_question_records_for_paper(
                    application.DATABASE_PATH, paper_id
                )
                self.assertEqual(merged[0]["text"], "Corrected first part\nSecond part")
                self.assertEqual(merged[0]["verified"], 0)

                cross_set_response = client.post(
                    f"/api/papers/{paper_id}/questions/merge",
                    json={"question_ids": [question_ids[0], question_ids[2]]},
                )
                self.assertEqual(cross_set_response.status_code, 400)
                self.assertIn("different sets", cross_set_response.json["error"])

                add_response = client.post(
                    f"/api/papers/{paper_id}/questions",
                    json={"text": "New question", "set_label": "Set A"},
                )
                self.assertEqual(add_response.status_code, 201)
                new_question_id = add_response.json["question_id"]
                delete_response = client.delete(
                    f"/api/papers/{paper_id}/questions/{new_question_id}"
                )
                self.assertEqual(delete_response.status_code, 200)
                delete_existing_response = client.delete(
                    f"/api/papers/{paper_id}/questions/{question_ids[2]}"
                )
                self.assertEqual(delete_existing_response.status_code, 200)
                self.assertEqual(
                    len(
                        client.get(
                            f"/api/papers/{paper_id}/questions"
                        ).json["questions"]
                    ),
                    2,
                )
        finally:
            application.DATABASE_PATH = original_database_path

    def test_prediction_cleans_ocr_noise_from_existing_questions(self):
        import app as application

        original_database_path = application.DATABASE_PATH
        try:
            with tempfile.TemporaryDirectory() as temporary_directory:
                application.DATABASE_PATH = Path(temporary_directory) / "papers.db"
                initialize_database(application.DATABASE_PATH)
                add_paper(
                    application.DATABASE_PATH,
                    "old.pdf",
                    "Algorithms",
                    2023,
                    [
                        "PURBANCHALUNIVERSITY\n3\n8\n3\n"
                        "strategies for the Knapsack\nW\n#3\n9\n4\np(a)"
                    ],
                )
                add_paper(
                    application.DATABASE_PATH,
                    "new.pdf",
                    "Algorithms",
                    2024,
                    ["strategies for the Knapsack"],
                )
                client = application.app.test_client()
                with patch.object(
                    application,
                    "analyze_questions",
                    side_effect=lambda records, _=None: {
                        "groups": [{
                            "question_ids": [record["id"] for record in records],
                            "match_reason": "Same question.",
                        }],
                        "verified_years": {},
                    },
                ) as analyze:
                    response = client.post(
                        "/api/predict",
                        json={"subject": "Algorithms"},
                    )

                self.assertEqual(response.status_code, 200)
                self.assertEqual(
                    [record["text"] for record in analyze.call_args.args[0]],
                    [
                        "strategies for the Knapsack",
                        "strategies for the Knapsack",
                    ],
                )
                self.assertEqual(
                    response.json["predictions"][0]["question"],
                    "strategies for the Knapsack",
                )
        finally:
            application.DATABASE_PATH = original_database_path

    def test_prediction_does_not_reextract_text_from_legacy_preview(self):
        import app as application

        original_database_path = application.DATABASE_PATH
        try:
            with tempfile.TemporaryDirectory() as temporary_directory:
                application.DATABASE_PATH = Path(temporary_directory) / "papers.db"
                initialize_database(application.DATABASE_PATH)
                preview_pdf = create_pdf_preview(
                    "legacy.txt",
                    b"1. Explain cell division.",
                )
                add_paper(
                    application.DATABASE_PATH,
                    "legacy.pdf",
                    "Biology",
                    2024,
                    ["Explain cell division."],
                    preview_pdf=preview_pdf,
                )
                client = application.app.test_client()
                with patch.object(
                    application,
                    "analyze_questions",
                    return_value={"groups": [], "verified_years": {}},
                ) as analyze:
                    response = client.post(
                        "/api/predict",
                        json={"subject": "Biology"},
                    )

                self.assertEqual(response.status_code, 200)
                self.assertEqual(len(analyze.call_args.args), 1)
        finally:
            application.DATABASE_PATH = original_database_path

    def test_imports_papers_and_returns_recurrence_predictions(self):
        import app as application

        original_database_path = application.DATABASE_PATH
        try:
            with tempfile.TemporaryDirectory() as temporary_directory:
                application.DATABASE_PATH = Path(temporary_directory) / "papers.db"
                initialize_database(application.DATABASE_PATH)
                client = application.app.test_client()
                questions_seen = []

                def mock_analyze(records):
                    questions_seen.extend(record["text"] for record in records)
                    return {
                        "groups": [{
                            "question_ids": [record["id"] for record in records],
                            "match_reason": "Both ask about cell division.",
                        }],
                        "verified_years": {},
                    }

                for year, question_number, question in (
                    (2023, 17, "Explain the stages of cell division."),
                    (2024, 4, "Describe the stages involved in cell division."),
                ):
                    response = client.post(
                        "/api/papers",
                        data={
                            "subject": "Biology",
                            "year": str(year),
                            "paper": (
                                BytesIO(f"{question_number}. {question}".encode()),
                                f"{year}.txt",
                            ),
                        },
                        content_type="multipart/form-data",
                    )
                    self.assertEqual(response.status_code, 201)

                with patch.object(
                    application,
                    "analyze_questions",
                    side_effect=mock_analyze,
                ):
                    response = client.post(
                        "/api/predict",
                        json={"subject": "Biology", "count": 5},
                    )
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json["paper_count"], 2)
                self.assertEqual(response.json["predictions"][0]["support_count"], 2)
                self.assertEqual(response.json["model"], "qwen2.5:3b")
                self.assertTrue(
                    all(
                        "cell division" in text.lower()
                        for text in questions_seen
                    )
                )
                self.assertEqual(
                    {
                        (item["year"], item["question_number"])
                        for item in response.json["predictions"][0]["support"]
                    },
                    {(2023, 17), (2024, 4)},
                )
        finally:
            application.DATABASE_PATH = original_database_path

    def test_imports_one_combined_file_and_reports_question_occurrences(self):
        import app as application

        original_database_path = application.DATABASE_PATH
        try:
            with tempfile.TemporaryDirectory() as temporary_directory:
                application.DATABASE_PATH = Path(temporary_directory) / "papers.db"
                initialize_database(application.DATABASE_PATH)
                client = application.app.test_client()
                response = client.post(
                    "/api/papers",
                    data={
                        "subject": "Biology",
                        "year": "",
                        "paper": (
                            BytesIO(
                                b"1. Explain cell division.\n"
                                b"2. Describe the stages of cell division.\n"
                                b"3. Define osmosis."
                            ),
                            "combined-years.txt",
                        ),
                    },
                    content_type="multipart/form-data",
                )
                self.assertEqual(response.status_code, 201)

                with patch.object(
                    application,
                    "analyze_questions",
                    side_effect=lambda records, _=None: {
                        "groups": [{
                            "question_ids": [records[0]["id"], records[1]["id"]],
                            "match_reason": "Both ask about cell division.",
                        }],
                        "verified_years": {},
                    },
                ):
                    response = client.post(
                        "/api/predict",
                        json={"subject": "Biology", "count": 5},
                    )

                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json["paper_count"], 1)
                self.assertEqual(response.json["predictions"][0]["occurrence_count"], 2)
                self.assertEqual(len(response.json["predictions"]), 1)
        finally:
            application.DATABASE_PATH = original_database_path

    def test_uploaded_text_paper_has_an_inline_pdf_preview(self):
        import app as application

        original_database_path = application.DATABASE_PATH
        try:
            with tempfile.TemporaryDirectory() as temporary_directory:
                application.DATABASE_PATH = Path(temporary_directory) / "papers.db"
                initialize_database(application.DATABASE_PATH)
                client = application.app.test_client()
                upload_response = client.post(
                    "/api/papers",
                    data={
                        "subject": "Biology",
                        "paper": (BytesIO(b"Q1. Define osmosis."), "biology.txt"),
                    },
                    content_type="multipart/form-data",
                )
                paper_id = upload_response.json["paper_id"]

                preview_response = client.get(
                    f"/api/papers/{paper_id}/preview"
                )

                self.assertEqual(preview_response.status_code, 200)
                self.assertEqual(preview_response.mimetype, "application/pdf")
                self.assertIn("Define osmosis", PdfReader(BytesIO(preview_response.data)).pages[0].extract_text())
                self.assertEqual(
                    get_paper_preview(application.DATABASE_PATH, paper_id),
                    preview_response.data,
                )
        finally:
            application.DATABASE_PATH = original_database_path

    def test_combined_upload_detects_repeat_across_year_sets(self):
        import app as application

        original_database_path = application.DATABASE_PATH
        try:
            with tempfile.TemporaryDirectory() as temporary_directory:
                application.DATABASE_PATH = Path(temporary_directory) / "papers.db"
                initialize_database(application.DATABASE_PATH)
                client = application.app.test_client()
                upload_response = client.post(
                    "/api/papers",
                    data={
                        "subject": "Biology",
                        "paper": (
                            BytesIO(
                                b"2024\n"
                                b"1. Explain cell division.\n"
                                b"2. Define osmosis.\n"
                                b"2023\n"
                                b"1. Describe cell division.\n"
                                b"2. Explain diffusion.\n"
                            ),
                            "combined-years.txt",
                        ),
                    },
                    content_type="multipart/form-data",
                )
                self.assertEqual(upload_response.status_code, 201)
                imported_records = get_questions_for_subject(
                    application.DATABASE_PATH,
                    "Biology",
                )
                self.assertIn("2024", imported_records[0]["set_evidence"])
                self.assertIn("2023", imported_records[2]["set_evidence"])

                with patch.object(
                    application,
                    "analyze_questions",
                    side_effect=lambda records, _=None: {
                        "groups": [{
                            "question_ids": [records[0]["id"], records[2]["id"]],
                            "match_reason": "Both ask about cell division.",
                        }],
                        "verified_years": {},
                    },
                ):
                    prediction_response = client.post(
                        "/api/predict",
                        json={"subject": "Biology"},
                    )

                self.assertEqual(prediction_response.status_code, 200)
                self.assertEqual(prediction_response.json["question_count"], 4)
                self.assertEqual(prediction_response.json["paper_count"], 1)
                self.assertEqual(prediction_response.json["set_count"], 2)
                self.assertEqual(
                    prediction_response.json["predictions"][0]["set_count"],
                    2,
                )
        finally:
            application.DATABASE_PATH = original_database_path

    def test_prediction_surfaces_local_ollama_failures(self):
        import app as application

        original_database_path = application.DATABASE_PATH
        try:
            with tempfile.TemporaryDirectory() as temporary_directory:
                application.DATABASE_PATH = Path(temporary_directory) / "papers.db"
                initialize_database(application.DATABASE_PATH)
                add_paper(
                    application.DATABASE_PATH,
                    "biology.txt",
                    "Biology",
                    2024,
                    ["Explain cell division."],
                )
                with patch.object(
                    application,
                    "analyze_questions",
                    side_effect=OllamaError("Local Ollama is unavailable."),
                ):
                    response = application.app.test_client().post(
                        "/api/predict",
                        json={"subject": "Biology"},
                    )

                self.assertEqual(response.status_code, 503)
                self.assertEqual(response.json["error"], "Local Ollama is unavailable.")
        finally:
            application.DATABASE_PATH = original_database_path

    def test_prediction_repairs_legacy_combined_ocr_blocks(self):
        import app as application

        original_database_path = application.DATABASE_PATH
        try:
            with tempfile.TemporaryDirectory() as temporary_directory:
                application.DATABASE_PATH = Path(temporary_directory) / "papers.db"
                initialize_database(application.DATABASE_PATH)
                legacy_text = "\n".join(
                    [
                        "2024",
                        *[
                            f"{number}. Explain algorithm topic {number} in detail."
                            for number in range(1, 11)
                        ],
                        "2023",
                        *[
                            f"{number}. Describe algorithm topic {number} in detail."
                            for number in range(1, 11)
                        ],
                    ]
                )
                add_paper(
                    application.DATABASE_PATH,
                    "combined-old.pdf",
                    "Algorithms",
                    None,
                    [legacy_text],
                )
                client = application.app.test_client()

                with patch.object(
                    application,
                    "analyze_questions",
                    side_effect=lambda records, _=None: {
                        "groups": [{
                            "question_ids": [record["id"] for record in records],
                            "match_reason": "Both ask about algorithms.",
                        }],
                        "verified_years": {},
                    },
                ):
                    response = client.post(
                        "/api/predict",
                        json={"subject": "Algorithms"},
                    )

                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json["question_count"], 20)
                self.assertEqual(response.json["set_count"], 2)
                self.assertEqual(list_papers(application.DATABASE_PATH)[0]["question_count"], 20)
        finally:
            application.DATABASE_PATH = original_database_path

    def test_delete_paper_endpoint_removes_upload_and_returns_not_found_afterward(self):
        import app as application

        original_database_path = application.DATABASE_PATH
        try:
            with tempfile.TemporaryDirectory() as temporary_directory:
                application.DATABASE_PATH = Path(temporary_directory) / "papers.db"
                initialize_database(application.DATABASE_PATH)
                client = application.app.test_client()
                upload_response = client.post(
                    "/api/papers",
                    data={
                        "subject": "Biology",
                        "paper": (BytesIO(b"Q1. Define osmosis."), "biology.txt"),
                    },
                    content_type="multipart/form-data",
                )
                paper_id = upload_response.json["paper_id"]

                delete_response = client.delete(f"/api/papers/{paper_id}")

                self.assertEqual(delete_response.status_code, 200)
                self.assertEqual(client.get("/api/papers").json["papers"], [])
                self.assertEqual(
                    client.get(f"/api/papers/{paper_id}/preview").status_code,
                    404,
                )
                self.assertEqual(
                    client.delete(f"/api/papers/{paper_id}").status_code,
                    404,
                )
        finally:
            application.DATABASE_PATH = original_database_path

    def test_analysis_rejects_old_stored_camscanner_watermark_text(self):
        import app as application

        original_database_path = application.DATABASE_PATH
        try:
            with tempfile.TemporaryDirectory() as temporary_directory:
                application.DATABASE_PATH = Path(temporary_directory) / "papers.db"
                initialize_database(application.DATABASE_PATH)
                add_paper(
                    application.DATABASE_PATH,
                    "AAD_old_questions.pdf",
                    "Biology",
                    None,
                    ["CamScanner"] * 15,
                )
                response = application.app.test_client().post(
                    "/api/predict",
                    json={"subject": "Biology"},
                )

                self.assertEqual(response.status_code, 400)
                self.assertIn("only a CamScanner watermark", response.json["error"])
        finally:
            application.DATABASE_PATH = original_database_path


if __name__ == "__main__":
    unittest.main()
