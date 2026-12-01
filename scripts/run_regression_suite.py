from __future__ import annotations

import argparse
import io
import json
import sys
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

DEFAULT_MODULES = [
    "tests.test_knowledge_agent",
    "tests.test_v3_semantic_memory",
    "tests.test_v3_1_stabilization",
    "tests.test_v3_1_1_stabilization",
]


def _build_suite(modules: Sequence[str]) -> unittest.TestSuite:
    loader = unittest.defaultTestLoader
    suite = unittest.TestSuite()
    for module in modules:
        suite.addTests(loader.loadTestsFromName(module))
    return suite


def run_suite(modules: Sequence[str]) -> tuple[dict, str]:
    stream = io.StringIO()
    started = time.perf_counter()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(_build_suite(modules))
    duration = time.perf_counter() - started
    failures = [
        {"test": str(test), "traceback": traceback}
        for test, traceback in result.failures
    ]
    errors = [
        {"test": str(test), "traceback": traceback}
        for test, traceback in result.errors
    ]
    payload = {
        "suite": "Knowledge Agent v3.1.1 Stabilization",
        "status": "PASS" if result.wasSuccessful() else "FAIL",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "duration_seconds": round(duration, 3),
        "tests_run": result.testsRun,
        "failures_count": len(failures),
        "errors_count": len(errors),
        "skipped_count": len(result.skipped),
        "expected_failures_count": len(result.expectedFailures),
        "unexpected_successes_count": len(result.unexpectedSuccesses),
        "modules": list(modules),
        "failures": failures,
        "errors": errors,
        "skipped": [{"test": str(test), "reason": reason} for test, reason in result.skipped],
    }
    return payload, stream.getvalue()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the Knowledge Agent v3.1.1 regression suite.")
    parser.add_argument("--module", action="append", dest="modules", help="Test module to run. Repeat as needed.")
    parser.add_argument("--output", default="REGRESSION_REPORT_V3_1_1.json", help="JSON report path.")
    parser.add_argument("--log", default="REGRESSION_REPORT_V3_1_1.log", help="Verbose unittest log path.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    modules = args.modules or DEFAULT_MODULES
    payload, log = run_suite(modules)
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    log_path = Path(args.log).expanduser().resolve()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(log, encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"Detailed log: {log_path}", file=sys.stderr)
    return 0 if payload["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
