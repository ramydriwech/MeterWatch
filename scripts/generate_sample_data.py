"""Generate the public sample dataset in sample_data/.

    python scripts/generate_sample_data.py

Everything is synthetic and deterministic (fixed seeds): four meter exports with
labelled anomalies, a fictional knowledge base and a fictional Jira history.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from meterwatch.demo import demo_meters, write_jira, write_knowledge_base


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default="sample_data")
    args = parser.parse_args()
    root = Path(args.output)

    meters_dir = root / "meters"
    meters_dir.mkdir(parents=True, exist_ok=True)
    truth = []
    for spec, export in demo_meters():
        path = meters_dir / export.filename
        path.write_text(json.dumps(export.payload, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
        truth.append({"file": f"meters/{export.filename}", "title": spec["title"], **export.ground_truth()})
        print(f"meter  {path}  ({len(export.anomalies)} injected anomalies)")
    (root / "ground_truth.json").write_text(json.dumps(truth, indent=2, ensure_ascii=False), encoding="utf-8")

    raw = write_knowledge_base(root / "knowledge_base")
    print(f"kb     {raw}")
    for path in write_jira(root / "jira"):
        print(f"jira   {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
