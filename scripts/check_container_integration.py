import argparse
import json
import sys
from pathlib import Path
from urllib.request import Request, urlopen


def request_json(
    base_url: str,
    path: str,
    payload: dict | None = None,
):
    request = Request(
        base_url.rstrip("/") + path,
        data=(json.dumps(payload).encode("utf-8") if payload is not None else None),
        headers={"Content-Type": "application/json"},
        method="POST" if payload is not None else "GET",
    )

    with urlopen(request, timeout=240) as response:
        return json.load(response)


def main() -> int:
    parser = argparse.ArgumentParser(description="Check container integration.")
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("data/evaluation-reports/container-integration.json"),
    )
    parser.add_argument(
        "--verify-persistence",
        action="store_true",
    )
    arguments = parser.parse_args()

    try:
        configuration = request_json(
            arguments.base_url,
            "/configuration",
        )
        assert configuration["llm_provider"] == "ollama", "Expected local generation."
        assert configuration["llm_model"] == "qwen3:1.7b", "Unexpected model."

        readiness = request_json(
            arguments.base_url,
            "/readiness/retrieval",
        )
        assert readiness["status"] == "ready", "Retrieval is not ready."
        assert readiness["indexed_chunks"] > 0, "The index is empty."

        if arguments.verify_persistence:
            previous = json.loads(arguments.report.read_text(encoding="utf-8"))
            assert readiness["indexed_chunks"] == previous["indexed_chunks"], (
                "The index changed after recreating the backend."
            )

            print("PASS: index persisted after backend recreation.")
            return 0

        chat = request_json(
            arguments.base_url,
            "/chat",
            {
                "message": "What is a spacecraft?",
                "history": [],
            },
        )
        assert isinstance(chat["answer"], str) and chat["answer"].strip()
        print("PASS: local chat generation.")

        answer = request_json(
            arguments.base_url,
            "/ask-sources",
            {"question": "Where did the Huygens probe land?"},
        )
        assert answer["answer_mode"] == "extractive"

        diagnostics = answer["diagnostics"]
        assert diagnostics["configuration"]["provider"] == "ollama"
        assert diagnostics["generation"]["attempted"] is True
        assert diagnostics["generation"]["output_truncated"] is False
        assert not diagnostics["validation_errors"]

        if answer["status"] == "answered":
            assert len(answer["citations"]) == 1
            citation = answer["citations"][0]
            assert citation["quote"] and citation["quote"] in citation["excerpt"]
            assert answer["answer"] == (f"{citation['quote']} [{citation['number']}]")
        else:
            assert answer["status"] == "insufficient_evidence"
            assert answer["citations"] == []
            assert diagnostics["abstention_reason"] == "model_abstained"

        arguments.report.parent.mkdir(parents=True, exist_ok=True)
        arguments.report.write_text(
            json.dumps(
                {"indexed_chunks": readiness["indexed_chunks"]},
                indent=2,
            ),
            encoding="utf-8",
        )
        print("PASS: source retrieval and structured selection.")
        return 0
    except (OSError, ValueError, KeyError, TypeError, AssertionError) as exc:
        print(
            f"Container integration failed: {exc}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
