import argparse
import asyncio
import hashlib
import json
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import httpx2

from backend.app.core.exceptions import (
    LLMResponseError,
    LLMTimeoutError,
    LLMUnavailableError,
)
from backend.app.core.settings import PROJECT_ROOT, Settings
from backend.app.integrations.ollama import OllamaClient
from backend.app.models.rag import RagDiagnostics
from backend.app.models.retrieval import RetrievalBatch
from backend.app.schemas.rag import AskSourcesResponse
from backend.app.services.rag import RagService
from evaluations.checks import EvaluationDataset, evaluate_response


class RecordedRetriever:
    def __init__(
        self,
        question: str,
        batch: RetrievalBatch,
        requested_limit: int,
    ) -> None:
        self._question = question
        self._batch = batch
        self._requested_limit = requested_limit

    def search(self, question: str, limit: int) -> RetrievalBatch:
        if question != self._question:
            raise ValueError("The question differs from the recorded question.")

        if limit != self._requested_limit:
            raise ValueError("The retrieval limit differs from the recorded limit.")

        return self._batch.model_copy(deep=True)


def load_cases(report: dict, selected_ids: list[str] | None) -> list:
    dataset = EvaluationDataset.model_validate(report["dataset"])
    selected = set(selected_ids or [case.case_id for case in dataset.cases])
    known = {case.case_id for case in dataset.cases}

    if selected - known:
        raise ValueError(f"Unknown case identifiers: {sorted(selected - known)}")

    recorded_results = {
        result["case_id"]: result
        for result in report["results"]
    }
    cases = []

    for case in dataset.cases:
        if case.case_id not in selected:
            continue

        recorded = recorded_results[case.case_id]

        if recorded["question"] != case.question:
            raise ValueError(f"Question mismatch for {case.case_id}.")

        if recorded.get("diagnostics") is None:
            raise ValueError(f"Missing diagnostics for {case.case_id}.")

        diagnostics = RagDiagnostics.model_validate(recorded["diagnostics"])

        batch = RetrievalBatch(
            results=diagnostics.retrieval.results,
            index_manifest=diagnostics.retrieval.index_manifest,
        )
        cases.append((case, batch, diagnostics.retrieval.requested_limit))

    return cases


async def evaluate(arguments) -> int:
    source_bytes = arguments.report.read_bytes()
    source_report = json.loads(source_bytes)
    cases = load_cases(source_report, arguments.case_id)

    settings = Settings(rag_diagnostics_enabled=True)

    for case, _, requested_limit in cases:
        if settings.rag_retrieval_limit != requested_limit:
            raise ValueError(
                f"{case.case_id}: current retrieval limit differs from the "
                "recorded limit. Restore the original limit before replaying."
            )

    started_at = datetime.now(UTC)
    results = []

    async with httpx2.AsyncClient(
        base_url=str(settings.llm_base_url),
        timeout=settings.llm_timeout_seconds,
        trust_env=False,
    ) as http_client:
        llm = OllamaClient(http_client, settings)

        for case, batch, requested_limit in cases:
            retriever = RecordedRetriever(
                case.question,
                batch,
                requested_limit,
            )
            service = RagService(llm, retriever, settings)

            for repetition in range(1, arguments.repetitions + 1):
                started = perf_counter()
                result = {
                    "case_id": case.case_id,
                    "repetition": repetition,
                    "question": case.question,
                    "expected_status": case.expected_status,
                    "response": None,
                    "checks": {},
                    "automatic_checks_passed": False,
                    "error": None,
                }

                try:
                    answer = await service.answer(case.question)
                    payload = AskSourcesResponse.model_validate(asdict(answer))
                    checks = evaluate_response(case, payload)

                    result["response"] = payload.model_dump(mode="json")
                    result["checks"] = checks
                    result["automatic_checks_passed"] = all(checks.values())
                except (
                    LLMResponseError,
                    LLMTimeoutError,
                    LLMUnavailableError,
                ) as exc:
                    result["error"] = f"{type(exc).__name__}: {exc}"

                result["duration_seconds"] = round(
                    perf_counter() - started,
                    3,
                )
                results.append(result)

                label = (
                    "CHECKS PASS"
                    if result["automatic_checks_passed"]
                    else "CHECKS FAIL"
                )
                print(
                    f"{label}: {case.case_id} "
                    f"(run {repetition}/{arguments.repetitions}, "
                    f"{result['duration_seconds']:.3f}s)",
                    flush=True,
                )

    passed = sum(result["automatic_checks_passed"] for result in results)
    per_case = []

    for case, _, _ in cases:
        runs = [result for result in results if result["case_id"] == case.case_id]
        per_case.append(
            {
                "case_id": case.case_id,
                "total_runs": len(runs),
                "automatic_checks_passed": sum(
                    run["automatic_checks_passed"] for run in runs
                ),
            }
        )

    report = {
        "report_version": "1",
        "evaluation_type": "fixed_passage_selection",
        "source_report": str(arguments.report.resolve()),
        "source_report_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "dataset": source_report["dataset"],
        "started_at": started_at.isoformat(),
        "finished_at": datetime.now(UTC).isoformat(),
        "summary": {
            "total_runs": len(results),
            "automatic_checks_passed": passed,
            "automatic_checks_failed": len(results) - passed,
        },
        "per_case": per_case,
        "results": results,
    }

    directory = PROJECT_ROOT / "data" / "evaluation-reports"
    directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    destination = directory / f"selection-evaluation-{timestamp}.json"

    with destination.open("x", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)

    print(f"\nAutomatic checks passed: {passed}/{len(results)}")
    print(f"Report: {destination}")
    print("Manual review is required to assess relevance and factual support.")

    return 0 if passed == len(results) else 1


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate the current RAG selector using recorded passages."
    )
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--case-id", action="append")
    parser.add_argument(
        "--repetitions",
        type=int,
        choices=range(1, 11),
        default=3,
    )
    arguments = parser.parse_args()

    try:
        return asyncio.run(evaluate(arguments))
    except (OSError, ValueError, KeyError) as exc:
        print(f"Selection evaluation failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())