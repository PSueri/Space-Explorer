import argparse
import copy
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from backend.app.schemas.rag import AskSourcesResponse
from evaluations.checks import (
    CHECKS_VERSION,
    EvaluationDataset,
    evaluate_response,
)


def recheck_report(report: dict) -> dict:
    updated = copy.deepcopy(report)
    dataset = EvaluationDataset.model_validate(updated["dataset"])
    cases = {case.case_id: case for case in dataset.cases}

    for result in updated["results"]:
        case = cases[result["case_id"]]

        if result["question"] != case.question:
            raise ValueError(f"Question mismatch for {case.case_id}.")

        result["previous_checks"] = result.get("checks", {})
        result["checks"] = {}
        result["automatic_checks_passed"] = False

        if result.get("response") is None or result.get("error"):
            continue

        response = AskSourcesResponse.model_validate(result["response"])
        checks = evaluate_response(case, response)

        result["checks"] = checks
        result["automatic_checks_passed"] = all(checks.values())

    passed = sum(result["automatic_checks_passed"] for result in updated["results"])

    updated["checks_version"] = CHECKS_VERSION
    updated["summary"].update(
        automatic_checks_passed=passed,
        automatic_checks_failed=len(updated["results"]) - passed,
    )

    return updated


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Recalculate checks without calling a model."
    )
    parser.add_argument("--report", type=Path, required=True)
    arguments = parser.parse_args()

    try:
        source_bytes = arguments.report.read_bytes()
        original = json.loads(source_bytes)
        report = recheck_report(original)

        report["recheck"] = {
            "source_report": str(arguments.report.resolve()),
            "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
            "previous_checks_version": original.get(
                "checks_version",
                "1",
            ),
            "checked_at": datetime.now(UTC).isoformat(),
        }

        directory = arguments.report.parent / "rechecks"

        if arguments.report.parent.name == "rechecks":
            directory = arguments.report.parent

        directory.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        destination = directory / f"rag-recheck-{timestamp}.json"

        with destination.open("x", encoding="utf-8") as file:
            json.dump(report, file, ensure_ascii=False, indent=2)

        summary = report["summary"]
        print(
            "Automatic checks passed: "
            f"{summary['automatic_checks_passed']}/"
            f"{len(report['results'])}"
        )
        print(f"Report: {destination}")
        print("No model requests were made.")
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Recheck failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
