import re


QUESTION_MARKER = re.compile(
    r"(?im)^[ \t]*(?:(?:question|q)[ \t]*)?\d{1,2}"
    r"(?:[ \t]*\([a-h]\))?[ \t]*[).:][ \t]*(?=\S)",
    re.IGNORECASE,
)
QUESTION_PROMPT_MARKER = re.compile(
    r"(?im)^[ \t]*(?:(?:question|q)[ \t]*)?[0-9a-h \t().:;+/\\-]*"
    r"(?:what|why|how|define|explain|describe|discuss|state|write|give|list|"
    r"compare|differentiate|distinguish|find|using|design|solve|derive|compute|"
    r"show|prove|draw|trace|elaborate|mention|obtain|illustrate|analyse|analyze|"
    r"construct|develop|calculate|determine|outline|enumerate|classify|suppose|"
    r"consider|assume)\b"
)
QUESTION_NUMBER_PREFIX = re.compile(
    r"(?i)^[ \t]*(?:(?:question|q)[ \t]*)?\d{1,2}"
    r"(?:[ \t]*\([a-h]\))?[ \t]*[).:]?[ \t]*"
)
YEAR_MARKER = re.compile(r"(?m)^[ \t]*((?:19|20)\d{2})[ \t]*$")
SET_MARKER = re.compile(
    r"(?im)^[ \t]*(set|series)[ \t]*[-:#]?[ \t]*([a-z0-9]+)[ \t]*$"
)
QUESTION_HEADER_NOISE = re.compile(
    r"(?i)^\s*(?:[A-Z]{2,}\d{3,}[A-Z0-9]*\s*:|"
    r"PURBANCHAL\s*UNIVERSITY|CHAL\s*UNIVERSITY|B\.?E\.?\s*\(Computer\)|"
    r"Time\s*[:;]|Full\s*Marks\b|Pass\s*Marks\b|Answer\s+(?:ALL|EIGHT|SEVEN|TWO)\b|"
    r"Answer\s*(?:ALL|EIGHT|SEVEN|TWO)\b|Answer\s*AI+L\s*questions?\s*$|"
    r"The figures in the margin\b|"
    r"Candidates are required\b|Group\s*[-:]?\s*[A-C]\b|"
    r"Contd\.{2,}|CS\s*$|\d+\s*x\s*\d+\s*=\s*\d+)"
)
INSTRUCTIONS_HEADER = re.compile(r"(?i)^\s*instructions?\s*:?\s*$")


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x0c", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n[ \t]+", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def remove_cam_scanner_watermarks(text: str) -> str:
    cleaned_lines = []
    for line in text.splitlines():
        line = re.sub(r"(?i)\bcamscanner\b", "", line)
        line = re.sub(r"(?i)^\s*scanned\s+(?:with|by)\s*$", "", line)
        if line.strip():
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines).strip()


def clean_question_text(text: str) -> str:
    cleaned = _remove_instruction_sections(
        normalize_text(remove_cam_scanner_watermarks(text))
    )
    cleaned = _clean_question_segment(cleaned, remove_ocr_fragments=True)
    return normalize_text(QUESTION_NUMBER_PREFIX.sub("", cleaned, count=1))


def split_questions(text: str) -> list[str]:
    return [question for _, question in split_question_sets(text)]


def split_question_sets(text: str) -> list[tuple[str | None, str]]:
    return [
        (set_label, question)
        for set_label, question, _ in split_question_sets_with_evidence(text)
    ]


def split_question_sets_with_evidence(
    text: str,
) -> list[tuple[str | None, str, str]]:
    return [
        (set_label, question, evidence)
        for set_label, _, question, evidence in split_question_sets_with_metadata(text)
    ]


def split_question_sets_with_metadata(
    text: str,
) -> list[tuple[str | None, int | None, str, str]]:
    cleaned = _remove_instruction_sections(
        normalize_text(remove_cam_scanner_watermarks(text))
    )
    if not cleaned:
        return []

    marker_positions = {
        marker.start()
        for pattern in (QUESTION_MARKER, QUESTION_PROMPT_MARKER)
        for marker in pattern.finditer(cleaned)
    }
    if marker_positions:
        positions = sorted(marker_positions)
        questions = []
        for index, start in enumerate(positions):
            end = positions[index + 1] if index + 1 < len(positions) else len(cleaned)
            question = cleaned[start:end].strip()
            question_number = _question_number_at(cleaned, start)
            question = QUESTION_NUMBER_PREFIX.sub("", question, count=1)
            question = _clean_question_segment(question, remove_ocr_fragments=True)
            if question:
                questions.append((start, question_number, question))
        return _label_question_sets_with_metadata(cleaned, questions)

    blocks = [block.strip() for block in re.split(r"\n\s*\n", cleaned) if block.strip()]
    if len(blocks) > 1:
        return [
            (None, None, question, "")
            for block in blocks
            if (question := _clean_question_segment(block, remove_ocr_fragments=True))
        ]

    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    return [
        (None, None, question, "")
        for line in lines
        if (question := _clean_question_segment(line, remove_ocr_fragments=True))
    ]


def _question_number_at(text: str, position: int) -> int | None:
    line_start = text.rfind("\n", 0, position) + 1
    line = text[line_start:].split("\n", 1)[0]
    match = re.match(
        r"(?i)^[ \t]*(?:(?:question|q)[ \t]*)?(\d{1,2})"
        r"(?:[ \t]*\([a-h]\))?[ \t]*[).:]?[ \t]*(?=\S)",
        line,
    )
    return int(match.group(1)) if match else None


def _remove_instruction_sections(text: str) -> str:
    lines = []
    in_instructions = False
    for line in text.splitlines():
        if INSTRUCTIONS_HEADER.fullmatch(line):
            in_instructions = True
            continue
        if in_instructions:
            if not QUESTION_MARKER.match(line) and not QUESTION_PROMPT_MARKER.match(line):
                continue
            in_instructions = False
        lines.append(line)
    return "\n".join(lines)


def _clean_question_segment(question: str, remove_ocr_fragments: bool = False) -> str:
    lines = []
    for line in question.splitlines():
        stripped = line.strip()
        if not stripped or YEAR_MARKER.fullmatch(stripped):
            continue
        if QUESTION_HEADER_NOISE.match(stripped):
            continue
        if re.fullmatch(r"\d+(?:\s*\+\s*\d+)+", stripped):
            continue
        if remove_ocr_fragments and (
            re.fullmatch(r"[\d\s.,:/#()-]+", stripped)
            or re.fullmatch(r"(?i)(?:[a-z]|#[ \t]*\d+|[a-z]\([a-h]\))", stripped)
            or re.fullmatch(r"[\u3400-\u9fff]{1,2}", stripped)
        ):
            continue
        lines.append(stripped)
    return normalize_text("\n".join(lines))


def _label_question_sets_with_metadata(
    text: str,
    questions: list[tuple[int, int | None, str]],
) -> list[tuple[str | None, int | None, str, str]]:
    set_markers = [
        (
            match.start(),
            f"{match.group(1).title()} {match.group(2).upper()}",
            _marker_evidence(text, match.start(), include_previous_year=True),
        )
        for match in SET_MARKER.finditer(text)
    ]
    set_markers.extend(
        (
            match.start(),
            match.group(1),
            _marker_evidence(text, match.start()),
        )
        for match in YEAR_MARKER.finditer(text)
    )
    set_markers.sort()
    if not set_markers:
        return [
            (None, question_number, question, "")
            for _, question_number, question in questions
        ]

    labels = []
    for position, question_number, question in questions:
        preceding_markers = [
            marker for marker in set_markers if marker[0] <= position
        ]
        _, label, evidence = preceding_markers[-1] if preceding_markers else set_markers[0]
        labels.append((label, question_number, question, evidence))
    return labels


def _marker_evidence(
    text: str,
    position: int,
    include_previous_year: bool = False,
) -> str:
    lines = text.splitlines()
    offset = 0
    marker_line = 0
    for line_index, line in enumerate(lines):
        if offset <= position <= offset + len(line):
            marker_line = line_index
            break
        offset += len(line) + 1

    marker_lines = []
    year_lines = set()
    for pattern in (YEAR_MARKER, SET_MARKER):
        for match in pattern.finditer(text):
            line_index = 0
            line_offset = 0
            for line_index, line in enumerate(lines):
                if line_offset <= match.start() <= line_offset + len(line):
                    break
                line_offset += len(line) + 1
            marker_lines.append(line_index)
            if pattern is YEAR_MARKER:
                year_lines.add(line_index)

    previous_markers = [line for line in marker_lines if line < marker_line]
    start = marker_line
    if previous_markers:
        previous_marker = max(previous_markers)
        if (
            include_previous_year
            and previous_marker in year_lines
            and marker_line - previous_marker <= 2
        ):
            start = previous_marker
    return normalize_text("\n".join(lines[start:marker_line + 1]))[:1000]