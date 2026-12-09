import argparse
import copy
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path


def apply_review(
    report: dict,
    case_id: str,
    answer_correct: bool,
    claims_supported: bool | None,
    notes: str,
    repetition: int | None = None,
) -> dict:
    reviewed = copy.deepcopy(report)
    matches = [
        result
        for result in reviewed["results"]
        if result["case_id"] == case_id
        and (repetition is None or result.get("repetition") == repetition)
    ]

    if len(matches) != 1:
        raise ValueError(
            "Select exactly one result; use --repetition for repeated cases."
        )

    result = matches[0]
    response = result.get("response")

    if not response or result.get("error"):
        raise ValueError("The result has no successful response to review.")

    if response["status"] == "answered":
        if claims_supported is None:
            raise ValueError("Answered results require a support judgment.")
    elif response["status"] == "insufficient_evidence":
        if claims_supported is not None:
            raise ValueError("Use not-applicable for abstention support.")
    else:
        raise ValueError("Unsupported response status.")

    if not notes.strip():
        raise ValueError("Review notes must not be blank.")

    result["manual_review"] = {
        "status": "completed",
        "answer_correct": answer_correct,
        "claims_supported": claims_supported,
        "notes": notes.strip(),
        "reviewed_at": datetime.now(UTC).isoformat(),
    }

    reviews = [item.get("manual_review", {}) for item in reviewed["results"]]
    completed = [item for item in reviews if item.get("status") == "completed"]

    reviewed["summary"].update(
        manual_reviews_pending=len(reviews) - len(completed),
        manual_reviews_completed=len(completed),
        manually_correct_answers=sum(
            item["answer_correct"] is True for item in completed
        ),
        manually_incorrect_answers=sum(
            item["answer_correct"] is False for item in completed
        ),
    )
    return reviewed


def main() -> int:
    parser = argparse.ArgumentParser(description="Record a manual evaluation judgment.")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--repetition", type=int)
    parser.add_argument(
        "--answer-correct",
        choices=["yes", "no"],
        required=True,
    )
    parser.add_argument(
        "--claims-supported",
        choices=["yes", "no", "not-applicable"],
        required=True,
    )
    parser.add_argument("--notes", required=True)
    arguments = parser.parse_args()

    try:
        source_bytes = arguments.report.read_bytes()
        support = {
            "yes": True,
            "no": False,
            "not-applicable": None,
        }

        report = apply_review(
            json.loads(source_bytes),
            arguments.case_id,
            arguments.answer_correct == "yes",
            support[arguments.claims_supported],
            arguments.notes,
            arguments.repetition,
        )
        report["review_parent"] = {
            "path": str(arguments.report.resolve()),
            "sha256": hashlib.sha256(source_bytes).hexdigest(),
        }

        directory = arguments.report.parent / "manual-reviews"

        if arguments.report.parent.name == "manual-reviews":
            directory = arguments.report.parent

        directory.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        destination = directory / f"manual-review-{timestamp}.json"

        with destination.open("x", encoding="utf-8") as file:
            json.dump(report, file, ensure_ascii=False, indent=2)

        print(f"Reviewed report: {destination}")
        print(f"Pending reviews: {report['summary']['manual_reviews_pending']}")
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Review failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
