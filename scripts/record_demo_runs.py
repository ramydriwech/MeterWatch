"""Run the full pipeline on the sample meters and record compact results for the app.

    python scripts/record_demo_runs.py --llm-backend ollama --model qwen3:4b-instruct
    GROQ_API_KEY=... python scripts/record_demo_runs.py --llm-backend groq

Any OpenAI-compatible server works with ``--llm-backend groq`` and ``MW_OPENAI_BASE_URL``
(see notebooks/kaggle_record_demo_runs.ipynb: gpt-oss-20b served by Ollama on a Kaggle GPU).

Each run is converted to the app's view model (app/results.py) - no absolute
path, no raw artefact - and written to demo_runs/<meter_id>/report.json.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from app.results import build_view_model  # noqa: E402
from meterwatch.llm import DEFAULT_OLLAMA_MODEL, groq_model  # noqa: E402


def _failed_tool_runs(run_dir: Path) -> list[str]:
    """Names of the tools whose run failed, from the shared-memory journal."""
    journal = run_dir / "shared_memory" / "tool_runs.jsonl"
    if not journal.is_file():
        return []
    failed = []
    for line in journal.read_text(encoding="utf-8").splitlines():
        row = json.loads(line) if line.strip() else {}
        if row.get("record_type") != "started" and row.get("status") not in (None, "success", "running"):
            failed.append(f'{row.get("tool_name")}:{row.get("analysis_unit_id") or ""}')
    return failed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--llm-backend", choices=("ollama", "groq"), default="ollama")
    parser.add_argument("--model", default=None, help="Ollama tag or Groq model id")
    parser.add_argument("--max-log-units", type=int, default=4)
    parser.add_argument("--max-non-log-units", type=int, default=2)
    parser.add_argument("--meter", action="append", help="Only these meter ids (repeatable)")
    parser.add_argument("--output-root", default="runs/demo")
    parser.add_argument("--label", default=None,
                        help='LLM label shown in the app, e.g. "Ollama on Kaggle GPU · gpt-oss-20b"')
    parser.add_argument("--allow-failures", action="store_true",
                        help="Record the run even if some tools failed (default: skip it)")
    args = parser.parse_args()

    truth = json.loads((ROOT / "sample_data" / "ground_truth.json").read_text(encoding="utf-8"))
    for row in truth:
        if args.meter and row["meter_id"] not in args.meter:
            continue
        analysis_id = f"demo_{row['meter_id']}"
        command = [
            sys.executable, "-m", "meterwatch.orchestration", "run",
            "--input-json", str(ROOT / "sample_data" / row["file"]), "--analysis-id", analysis_id,
            "--output-root", args.output_root, "--llm-backend", args.llm_backend,
            "--knowledge-embedding-backend", "sentence-transformers",
            "--knowledge-embedding-model", "sentence-transformers/all-MiniLM-L6-v2",
            "--max-log-units", str(args.max_log_units), "--max-non-log-units", str(args.max_non_log_units),
            "--log-unit-selection", "dl_top", "--dl-preprocess-all-logs", "--dl-device", "cpu",
            "--overwrite-artifacts", "--command-timeout", "1200",
        ]
        if args.model:
            command += ["--rag-model", args.model, "--fusion-model", args.model]
        started = time.time()
        print(f"> {row['meter_id']} ({row['title']})", flush=True)
        completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
        print(f"  exit={completed.returncode} in {time.time() - started:.0f}s", flush=True)
        run_dir = ROOT / args.output_root / analysis_id
        if not (run_dir / "reports" / "detection_report.json").is_file():
            print(completed.stdout[-3000:])
            continue
        failures = _failed_tool_runs(run_dir)
        if failures and not args.allow_failures:
            # e.g. an exhausted LLM quota: the verdicts would not reflect the pipeline.
            print(f"  NOT recorded: {len(failures)} failed tool run(s): {failures[:3]}", flush=True)
            continue
        model = args.model or (groq_model() if args.llm_backend == "groq" else DEFAULT_OLLAMA_MODEL)
        label = args.label or f"{'Groq' if args.llm_backend == 'groq' else 'Ollama (local)'} · {model}"
        view = build_view_model(run_dir, llm_label=label)
        view["analysis_id"] = analysis_id
        out = ROOT / "demo_runs" / row["meter_id"] / "report.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(view, indent=1, ensure_ascii=False), encoding="utf-8")
        labels = [unit["final_label"] for unit in view["units"] if unit["final_label"]]
        print(f"  recorded {out.relative_to(ROOT)}: {len(labels)} verdicts {sorted(set(labels))}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
