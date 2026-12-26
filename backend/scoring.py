import re


def rank_ollama_groups(
    records: list[dict],
    analysis: dict,
    limit: int | None = None,
) -> list[dict]:
    if limit is not None and limit < 1:
        raise ValueError("Prediction limit must be positive.")
    records_by_id = {record["id"]: record for record in records}
    total_sets = count_question_sets(records)
    if total_sets == 0:
        return []

    predictions = []
    for group in analysis["groups"]:
        members = [
            records_by_id[question_id]
            for question_id in group["question_ids"]
        ]
        set_ids = {_set_identity(member) for member in members}
        coverage = len(set_ids) / total_sets
        verified_years = analysis["verified_years"]
        support = []
        for member in members:
            identity = _set_identity(member)
            verified = verified_years.get(identity, {})
            candidate_year = _record_year(member)
            year = verified.get("year") or candidate_year
            support.append(
                {
                    "filename": member["filename"],
                    "year": year,
                    "verified_year": verified.get("year"),
                    "year_status": (
                        "verified" if verified.get("verified") else "unverified"
                    ),
                    "set_label": member.get("set_label"),
                    "text": member["text"],
                    "evidence_quote": verified.get("evidence_quote", ""),
                    "question_number": member.get("question_number"),
                }
            )
        support.sort(
            key=lambda item: (
                item["verified_year"] or item["year"] or 0,
                item.get("set_label") or "",
                item["question_number"] or 0,
                item["filename"],
            ),
            reverse=True,
        )
        representative = max(
            members,
            key=lambda member: (
                analysis["verified_years"]
                .get(_set_identity(member), {})
                .get("year")
                or _record_year(member)
                or 0,
                member["text"],
            ),
        )
        predictions.append(
            {
                "question": representative["text"],
                "score": round(coverage * 100),
                "coverage": round(coverage * 100),
                "support_count": len(set_ids),
                "paper_count": len({member["paper_id"] for member in members}),
                "set_count": len(set_ids),
                "occurrence_count": len(members),
                "match_reason": group["match_reason"],
                "support": support,
            }
        )
    predictions.sort(
        key=lambda item: (
            item["occurrence_count"],
            item["set_count"],
            item["score"],
            item["question"].casefold(),
        ),
        reverse=True,
    )
    return predictions if limit is None else predictions[:limit]


def count_question_sets(records: list[dict]) -> int:
    return len({_set_identity(record) for record in records})


def _set_identity(record: dict) -> tuple[int, str | None]:
    set_label = record.get("set_label")
    return record["paper_id"], str(set_label) if set_label else None


def _record_year(record: dict) -> int | None:
    year = record.get("year")
    if year is not None:
        return int(year)
    set_label = record.get("set_label")
    if set_label and re.fullmatch(r"(?:19|20)\d{2}", str(set_label)):
        return int(set_label)
    return None