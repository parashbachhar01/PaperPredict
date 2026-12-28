# PaperPredict

PaperPredict is a local, single-user web application for finding recurring questions in past exam papers. It imports PDF, DOCX, and text files, extracts individual questions, recognizes year/set headings, and uses a local Ollama model to group semantically related questions across papers and sets.

The ranking is intended as a revision aid. It does not provide a probability of a question appearing in a future exam.

## Features

- Imports `.pdf`, `.docx`, and `.txt` files up to 16 MB.
- Supports UTF-8 and Windows-1252 text files.
- Extracts text directly from PDFs and uses local RapidOCR for scanned or unreadable PDF pages.
- Reads text and tables from DOCX files.
- Detects numbered questions, common instruction/noise text, year headings, and `Set`/`Series` headings.
- Preserves duplicate question occurrences and original question numbers.
- Supports combined PDFs or text files containing several year/set sections.
- Stores paper metadata, extracted text, question records, heading evidence, and PDF previews in SQLite.
- Sends question text and set evidence to a local Ollama model for semantic grouping.
- Returns recurring question groups ordered by occurrence count, set coverage, and score.
- Displays OCR-year verification status and the supporting occurrences.
- Provides in-browser PDF previews for uploaded PDFs and generated text previews for DOCX/TXT files.
- Lets users review, edit, add, split, merge, delete, and verify extracted questions from each paper.
- Deletes the paper, saved questions, and preview from the local library.

## Technology

- Flask 3 web server
- SQLite database
- pypdf for PDF text extraction
- PyMuPDF for PDF rendering and text previews
- python-docx for DOCX parsing
- RapidOCR ONNX Runtime for local OCR
- Pillow and NumPy for OCR image processing
- Ollama with `qwen2.5:3b` for semantic question matching
- Browser-native HTML, CSS, and JavaScript

## Quick start

### 1. Install Python

Use Python 3.10 or newer.

From the project directory, create and activate a virtual environment:

```powershell
py -3 -m venv venv
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks the activation script, activate it with:

```powershell
.\venv\Scripts\activate.bat
```

### 2. Install Python dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The OCR package may download or initialize its local model when it is first used.

### 3. Start Ollama

Install Ollama separately and make sure its local server is running. In a second terminal, pull the required model:

```powershell
ollama pull qwen2.5:3b
```

PaperPredict expects the Ollama API at:

```text
http://127.0.0.1:11434
```

### 4. Run the app

```powershell
python app.py
```

Open <http://127.0.0.1:5000> in a browser.

The Flask server is local-only and binds to `127.0.0.1`. It creates `storage/papers.db` automatically if it does not already exist.

## Using the application

1. Enter a subject name, such as `Biology` or `Algorithms`.
2. Enter the paper year when the file represents one year. Leave it blank for a combined file.
3. Choose a PDF, DOCX, or TXT file.
4. Click **Add question file**.
5. Select the subject in **Subject to analyze**.
6. Click **Analyze all sets**.

Uploaded papers appear in the local paper library with their subject, year, question count, and actions:

- **View PDF** opens the saved preview.
- **Review questions** opens an editor for correcting extracted text and managing individual questions. Split parts are separated with `|||`; merging is limited to questions from the same set.
- **Delete** removes the paper and its saved questions and preview after confirmation.
- **Refresh** reloads the library and subject list.

For a PDF that contains several years or series, add clear standalone headings such as `2024`, `2023`, `Set A`, or `Series B`. PaperPredict associates each extracted question with the nearest preceding heading.

## How extraction works

### PDFs

pypdf extracts text from every page first.

- A page with usable text is kept as searchable text.
- Pages that contain no usable text after watermark/noise removal are rendered and OCRed.
- For a fully scanned PDF, OCR is run across the document.
- OCR text and searchable text are combined in page order.
- OCR failures and unreadable PDFs are reported as import errors.

### DOCX

python-docx reads document paragraphs and table cells, then combines them in document order.

### Text files

TXT files are decoded as UTF-8 (including UTF-8 with BOM) first, then as Windows-1252 if UTF-8 decoding fails.

### Question cleaning

The cleaner:

- Normalizes line endings and whitespace.
- Removes common CamScanner and scanned-document watermark text.
- Removes instruction blocks and recognizable exam headers.
- Finds numbered questions such as `1.`, `Q2)`, `4(a)`, and questions beginning with recognized prompts.
- Removes extracted question numbers from displayed question text.
- Preserves repeated question text as separate occurrences.
- Falls back to paragraphs or lines when no numbered boundaries are found.

## Combined sets and duplicate questions

A set is identified by the paper ID and set label. Each occurrence remains separate even if the question text is identical.

Examples:

- Separate uploads are separate papers/sets.
- `2024` and `2023` headings in one combined PDF create separate set labels.
- `Set A` and `Set B` headings create separate set labels.
- A set contributes at most one occurrence to a merged recurring-question group.

When an older combined-paper database record has no set label, the application may automatically re-split it during prediction if its stored text meets the built-in legacy reprocessing conditions.

## Semantic matching and ranking

The application sends the extracted question records, set IDs, set labels, and heading evidence to local Ollama. It does not send PDF bytes or the complete extracted document text.

The model receives a temperature-zero request with:

- Model: `qwen2.5:3b`
- Structured JSON output
- 32,768-token context
- 4,096-token prediction limit
- A 900-second timeout

The model groups:

- Exact matches with different wording.
- The same specific academic topic expressed as different question forms.
- Questions in different languages when they have the same meaning or topic.

It must not merge unrelated concepts merely because they belong to a broad subject.

After validation, overlapping model groups are merged transitively and ranked using:

1. Number of occurrences
2. Number of distinct sets
3. Set coverage percentage

The browser displays all returned recurring groups. The detailed scores, match reasons, filenames, and question numbers are available in the API response but are not rendered as separate UI fields.

## Year verification

A result year is handled as follows:

1. Verified OCR evidence is preferred.
2. Otherwise, the paper's uploaded year is used.
3. Otherwise, a four-digit set label is used.

A year is marked `verified` only when:

- Saved heading evidence contains exactly one distinct four-digit year (19xx or 20xx).
- The model does not suggest a conflicting year.
- Any model evidence quote exactly matches the saved heading evidence.

Missing evidence, conflicting headings, or older imports without saved evidence remain `unverified`.

Re-upload older papers to capture fresh heading evidence and previews.

## PDFs and previews

- Original PDF uploads are stored and previewed byte-for-byte.
- DOCX and TXT uploads are converted into text-based PDF previews.
- Previews are saved in the `paper_previews` SQLite table.
- If an older paper has no saved preview, the server creates a temporary text preview from its saved questions.
- Preview generation failures are returned as a `503` response.

## Local storage

The database is created at `storage/papers.db`.

`papers`

- Paper ID
- Original filename
- Subject
- Optional uploaded year
- Full extracted document text
- Added timestamp

`questions`

- Question ID
- Paper reference
- Extracted question text
- Set label
- Heading evidence
- Optional original question number
- Reviewed/verified status

`paper_previews`

- Paper reference
- PDF preview bytes

Deleting a paper cascades to its questions and preview through SQLite foreign keys.

The database initializer also adds missing `set_label`, `set_evidence`, `question_number`, `verified`, and `document_text` columns when opening an older database.

## HTTP API

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/` | Serves the browser interface |
| `GET` | `/api/papers` | Lists papers and available subjects |
| `POST` | `/api/papers` | Uploads and imports a past paper |
| `GET` | `/api/papers/<paper_id>/questions` | Lists questions for review |
| `POST` | `/api/papers/<paper_id>/questions` | Adds a question |
| `PATCH` | `/api/papers/<paper_id>/questions/<question_id>` | Edits question text and/or verified status |
| `DELETE` | `/api/papers/<paper_id>/questions/<question_id>` | Deletes a question |
| `POST` | `/api/papers/<paper_id>/questions/merge` | Merges selected questions from the same set |
| `POST` | `/api/papers/<paper_id>/questions/<question_id>/split` | Replaces a question with multiple parts |
| `GET` | `/api/papers/<paper_id>/preview` | Returns a stored or fallback PDF preview |
| `DELETE` | `/api/papers/<paper_id>` | Deletes a paper and related records |
| `POST` | `/api/predict` | Analyzes a subject and returns recurring groups |

Upload requests use `multipart/form-data` fields:

- `subject`: required; 1-100 characters
- `year`: optional integer from 1800 through 2200
- `paper`: the uploaded file

Prediction requests use JSON:

```json
{
  "subject": "Biology"
}
```

Invalid request data and unsupported uploads return JSON errors. Import, OCR, preview, and Ollama failures are also returned as JSON with a status code and readable message.

## Privacy

PaperPredict is designed to keep processing local:

- The Flask server listens only on `127.0.0.1`.
- Uploaded files and SQLite data remain in the project directory.
- OCR runs locally through RapidOCR.
- Ollama runs locally at `127.0.0.1:11434`.
- The application sends only question text, set IDs/labels, and short heading evidence to Ollama.
- PDF bytes and complete extracted document text are not sent to Ollama.

Removing the `storage/papers.db` file deletes all imported library data. Removing the model cache removes any cached OCR/model files held in `storage/model-cache`.

## Testing

Run all focused backend tests:

```powershell
python -m unittest discover -s tests
```

The suite covers:

- Numbered-question cleaning and set splitting
- UTF-8 and Windows text imports
- OCR and mixed searchable/scanned PDF paths
- SQLite migration and cascading deletion
- PDF preview generation
- Combined-year handling
- Semantic matching validation
- Year evidence verification
- Ranking and coverage
- Flask upload, preview, deletion, and prediction endpoints
- Question review, editing, verification, merge, split, and deletion endpoints

## Troubleshooting

### Ollama cannot be reached

Start Ollama and confirm the model is available:

```powershell
ollama run qwen2.5:3b
```

If it already runs, keep the server active and retry the prediction.

### No questions are extracted

- Check whether the PDF is readable or password protected.
- For scanned PDFs, confirm OCR dependencies are installed.
- Re-export DOCX files as `.docx`, not `.doc`.
- Ensure text files contain question text rather than only instructions or watermark fragments.

### A combined PDF is not split into sets

Place recognizable standalone headings near the beginning of each section. For example:

```text
2024
1. Explain cell division.

2023
1. Describe cell division.
```

Re-upload the file after correcting headings.

### OCR model fails to load

Install the requirements and ensure the process can write to `storage/model-cache`. OCR dependencies missing at runtime are reported by the app rather than silently skipped.

### Port 5000 is busy

Stop the process currently using the port or change the `app.run` host/port settings in `app.py`.
