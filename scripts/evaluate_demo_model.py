"""Measure how well the demo DL model ranks anomalous event windows and calibrate its threshold.

    python scripts/evaluate_demo_model.py

Each 20-event analysis unit of the sample meters is labelled anomalous when it
contains an event of an injected log anomaly (ground truth from
``meterwatch.demo``). The reconstruction error is used as the anomaly score and
ROC-AUC / precision@k are reported.

The decision threshold is calibrated on held-out *healthy* meters (seeds never
used for training): a high percentile of their reconstruction errors. It is
written to models/demo/dl_detection/manifest.json (``decision_threshold``) and
used by the orchestrator, so a healthy meter is not forced to have 5 % of
anomalous sequences as a per-meter percentile would. Results are written to
models/demo/dl_detection/evaluation.json.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from meterwatch.demo.catalog import METER_TYPES
from meterwatch.demo.synthetic import LOG_SCENARIOS, demo_meters, generate_meter
from meterwatch.detection.dl_detection.tool import load_model, predict_reconstruction_errors
from meterwatch.detection.dl_preprocessing.tool import dl_preprocess
from meterwatch.ingestion.canonical_events.tool import main as canonical_main
from meterwatch.ingestion.sequences.tool import main as sequences_main

TS = "%d/%m/%Y %H:%M:%S"
CALIBRATION_SEED = 9000  # training uses 2026..2026+N; keep calibration meters disjoint
INVALID_CLOCK = datetime(2015, 1, 1)


def _quiet(func, argv):
    with contextlib.redirect_stdout(io.StringIO()):
        return func(argv)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _event_is_anomalous(timestamp: str | None, anomalies: list[dict]) -> bool:
    if not timestamp:
        return False
    when = datetime.fromisoformat(timestamp)
    for item in anomalies:
        if item["scenario"] == "clock_rollback" and when < INVALID_CLOCK:
            return True
        if datetime.strptime(item["start"], TS) <= when <= datetime.strptime(item["end"], TS):
            return True
    return False


def _scores(export, analysis_id: str, work: Path, artifacts: Path, model) -> np.ndarray:
    """Reconstruction error of every analysis unit, exactly as the pipeline computes it."""
    raw = work / export.filename
    raw.write_text(json.dumps(export.payload), encoding="utf-8")
    _quiet(canonical_main, ["run", "--input-json", str(raw), "--analysis-id", analysis_id, "--output-root", str(work), "--overwrite"])
    _quiet(sequences_main, ["run", "--analysis-id", analysis_id, "--output-root", str(work), "--overwrite"])
    report = dl_preprocess(analysis_id=analysis_id, output_root=work, artifacts_dir=artifacts,
                           embeddings_file=artifacts / "event_embeddings.csv", overwrite=True)
    sequences = np.load(report["artifacts"]["sequences"])
    _, errors = predict_reconstruction_errors(model, sequences, batch_size=128, device=torch.device("cpu"))
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", default="models/demo")
    parser.add_argument("--calibration-meters", type=int, default=30)
    parser.add_argument("--percentile", type=float, default=99.0)
    args = parser.parse_args()
    models = Path(args.models)
    artifacts = models / "dl_preprocessing"
    model = load_model(models / "dl_detection" / "best_lstm_transformer.pt", torch.device("cpu"))

    work = Path(tempfile.mkdtemp(prefix="meterwatch_eval_"))
    scores, labels, per_meter, healthy = [], [], [], []
    try:
        types = sorted(METER_TYPES)
        for index in range(args.calibration_meters):
            export = generate_meter(f"MTR95000000{index:05d}", types[index % len(types)],
                                    days=14 + index % 15, seed=CALIBRATION_SEED + index)
            healthy.extend(_scores(export, f"calib_{index:03d}", work, artifacts, model).tolist())
        for spec, export in demo_meters():
            analysis_id = spec["meter_id"]
            errors = _scores(export, analysis_id, work, artifacts, model)

            shared = work / analysis_id / "shared"
            events = {row["event_index"]: row for row in _read_jsonl(shared / "canonical_events.jsonl")}
            units = _read_jsonl(shared / "analysis_units.jsonl")
            log_anomalies = [a for a in export.anomalies if a.scenario in LOG_SCENARIOS]
            truth = [
                int(any(_event_is_anomalous(events[i].get("event_timestamp"), [a.as_dict() for a in log_anomalies])
                        for i in unit["event_indices"]))
                for unit in units
            ]
            scores.extend(errors.tolist())
            labels.extend(truth)
            per_meter.append({
                "meter_id": analysis_id, "title": spec["title"], "units": len(units),
                "anomalous_units": int(sum(truth)),
                "mean_score_anomalous": float(np.mean([s for s, t in zip(errors, truth) if t])) if any(truth) else None,
                "mean_score_normal": float(np.mean([s for s, t in zip(errors, truth) if not t])),
            })
    finally:
        shutil.rmtree(work, ignore_errors=True)

    scores_arr, labels_arr = np.asarray(scores), np.asarray(labels)
    k = int(labels_arr.sum())
    top = np.argsort(-scores_arr)[:k]
    healthy_arr = np.asarray(healthy)
    threshold = float(np.percentile(healthy_arr, args.percentile))
    predicted = scores_arr >= threshold
    true_pos = int((predicted & (labels_arr == 1)).sum())
    calibration = {
        "value": threshold,
        "method": f"p{args.percentile:g} of the reconstruction errors of {args.calibration_meters} held-out healthy synthetic meters",
        "percentile": args.percentile,
        "calibration_units": int(len(healthy_arr)),
        "healthy_score_quantiles": {f"p{q}": float(np.percentile(healthy_arr, q)) for q in (50, 90, 95, 99)},
        "on_sample_meters": {
            "precision": true_pos / int(predicted.sum()) if predicted.any() else None,
            "recall": true_pos / k if k else None,
            "flagged_units": int(predicted.sum()),
        },
    }
    result = {
        "units": int(len(labels_arr)),
        "anomalous_units": k,
        "roc_auc": float(roc_auc_score(labels_arr, scores_arr)),
        "average_precision": float(average_precision_score(labels_arr, scores_arr)),
        "precision_at_k": float(labels_arr[top].mean()) if k else None,
        "decision_threshold": calibration,
        "per_meter": per_meter,
    }
    out = models / "dl_detection" / "evaluation.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    manifest_path = models / "dl_detection" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["decision_threshold"] = {key: calibration[key] for key in ("value", "method", "percentile", "calibration_units")}
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "per_meter"}, indent=2))
    for row in per_meter:
        print(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
