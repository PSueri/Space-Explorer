import argparse
import subprocess
import sys
from pathlib import Path

from backend.app.core.settings import PROJECT_ROOT
from backend.app.ingestion.registry import load_sources


def prepare_sources(
    project_root: Path,
    refresh: bool = False,
) -> int:
    sources = load_sources(project_root / "data" / "sources.json")

    if not refresh:
        missing = [
            source.source_id
            for source in sources
            if not (
                project_root / "data" / "corpus" / f"{source.source_id}.json"
            ).is_file()
        ]

        if missing:
            raise ValueError(
                f"Missing corpus documents: {', '.join(missing)}. "
                "Run again with --refresh to download the sources."
            )

    steps = []

    if refresh:
        steps.append(("scripts.ingest_sources", []))

    steps.extend(
        [
            ("scripts.chunk_documents", []),
            ("scripts.vector_search", ["index"]),
        ]
    )

    for module, arguments in steps:
        print(f"Running {module}...", flush=True)

        completed = subprocess.run(
            [sys.executable, "-m", module, *arguments],
            cwd=project_root,
            check=False,
        )

        if completed.returncode != 0:
            print(
                f"Source preparation stopped: {module} failed "
                f"with exit code {completed.returncode}.",
                file=sys.stderr,
            )
            return completed.returncode

    print("Source preparation completed.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Prepare source chunks and the local vector index."
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Download current source pages before rebuilding the index.",
    )
    arguments = parser.parse_args()

    try:
        return prepare_sources(
            PROJECT_ROOT,
            refresh=arguments.refresh,
        )
    except (OSError, ValueError) as exc:
        print(f"Source preparation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
