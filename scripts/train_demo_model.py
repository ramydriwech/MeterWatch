"""Train the public demo DL model on synthetic healthy meters.

    python scripts/train_demo_model.py            # ~3-5 minutes on a laptop CPU

The production model of the internship was trained on confidential field data and
is not published. This script rebuilds every DL artefact from synthetic data with
the *same* code path the pipeline uses at inference time:

1. generate healthy meters (no injected anomaly) with ``meterwatch.demo``;
2. canonical events + 20-event analysis units (Canonical_Event_Builder, Sequence_Builder);
3. fit the label encoders, the per-field PCA (384 -> 64) and the StandardScaler;
4. build the scaled sequence tensors with ``dl_preprocess`` itself;
5. train the LSTM-Transformer autoencoder on reconstruction error.

Outputs (committed, a few MB):  models/demo/dl_preprocessing/  models/demo/dl_detection/
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import random
import shutil
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder, StandardScaler

from meterwatch.demo.catalog import EVENTS, LOGS, METER_TYPES
from meterwatch.demo.synthetic import generate_meter
from meterwatch.detection.dl_detection.config import MODEL_CONFIG
from meterwatch.detection.dl_detection.model import build_model
from meterwatch.detection.dl_preprocessing.artifacts import ArtifactBundle, sha256_file
from meterwatch.detection.dl_preprocessing.canonical_input import (
    canonical_events_to_dl_rows,
    canonical_paths,
    load_events,
    load_manifest,
)
from meterwatch.detection.dl_preprocessing.config import (
    EMBEDDING_FEATURES,
    NUMERIC_FEATURES,
    PCA_DIM,
    RAW_EMBEDDING_DIM,
    STRIDE,
    WINDOW_SIZE,
)
from meterwatch.detection.dl_preprocessing.feature_engineering import _parse_embedding, build_features
from meterwatch.detection.dl_preprocessing.tool import dl_preprocess
from meterwatch.ingestion.canonical_events.tool import main as canonical_main
from meterwatch.ingestion.sequences.tool import main as sequences_main

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _quiet(func, argv: list[str]) -> int:
    with contextlib.redirect_stdout(io.StringIO()):
        return int(func(argv) or 0)


def build_embedding_reference(path: Path) -> None:
    """Embed the five text fields of every catalogue event (384-d MiniLM)."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMBEDDING_MODEL)
    events = list(EVENTS.values())
    fields = {
        "event_name_embedding": [e.name for e in events],
        "description_embedding": [e.description for e in events],
        "trigger_and_possible_causes_embedding": [e.causes for e in events],
        "impact_and_required_actions_embedding": [e.impact for e in events],
        "configuration_objects_embedding": [e.objects or e.log for e in events],
    }
    frame = pd.DataFrame({"event_name": [e.name for e in events]})
    for column, texts in fields.items():
        vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        frame[column] = [json.dumps([round(float(v), 6) for v in vector]) for vector in vectors]
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def prepare_meters(work: Path, count: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    ids = []
    for index in range(count):
        meter_type = rng.choice(tuple(METER_TYPES))
        meter_id = f"MTR90000000{index:05d}"
        export = generate_meter(meter_id, meter_type, days=rng.randint(14, 28), seed=seed + index)
        raw = work / "raw" / export.filename
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_text(json.dumps(export.payload), encoding="utf-8")
        analysis_id = f"train_{index:03d}"
        out = str(work / "runs")
        if _quiet(canonical_main, ["run", "--input-json", str(raw), "--analysis-id", analysis_id, "--output-root", out, "--overwrite"]):
            raise RuntimeError(f"canonical build failed for {meter_id}")
        if _quiet(sequences_main, ["run", "--analysis-id", analysis_id, "--output-root", out, "--overwrite"]):
            raise RuntimeError(f"sequence build failed for {meter_id}")
        ids.append(analysis_id)
    return ids


def fit_artifacts(work: Path, analysis_ids: list[str], artifacts_dir: Path, embeddings_csv: Path) -> None:
    le_log = LabelEncoder().fit(sorted(LOGS))
    le_meter = LabelEncoder().fit(sorted(METER_TYPES))
    le_event = LabelEncoder().fit(sorted({e.name.strip().lower() for e in EVENTS.values()}))
    placeholder = ArtifactBundle(scaler=None, pca_objects={}, le_event=le_event, le_log=le_log,
                                 le_meter=le_meter, directory=artifacts_dir)

    frames = []
    for analysis_id in analysis_ids:
        paths = canonical_paths(analysis_id=analysis_id, output_root=work / "runs")
        rows, _ = canonical_events_to_dl_rows(
            manifest=load_manifest(paths["manifest"]), events=load_events(paths["events"]), log_encoder=le_log
        )
        features, _ = build_features(rows, placeholder, embeddings_file=embeddings_csv)
        frames.append(features)
    features = pd.concat(frames, ignore_index=True)

    numeric = features[NUMERIC_FEATURES].replace([np.inf, -np.inf], np.nan)
    medians = {column: float(numeric[column].median()) if numeric[column].notna().any() else 0.0
               for column in NUMERIC_FEATURES}
    numeric = numeric.fillna(medians).astype(np.float32).to_numpy()

    pca_objects = {}
    reduced = []
    for column in EMBEDDING_FEATURES:
        raw = np.stack([_parse_embedding(value, RAW_EMBEDDING_DIM) for value in features[column]])
        pca = PCA(n_components=PCA_DIM, random_state=0).fit(raw)
        pca_objects[column] = pca
        reduced.append(pca.transform(raw).astype(np.float32))
    scaler = StandardScaler().fit(np.hstack([numeric, *reduced]))

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    for name, obj in {"scaler.pkl": scaler, "pca_objects.pkl": pca_objects, "le_event.pkl": le_event,
                      "le_log.pkl": le_log, "le_meter.pkl": le_meter}.items():
        joblib.dump(obj, artifacts_dir / name)
    (artifacts_dir / "training_metadata.json").write_text(
        json.dumps({"numeric_medians": medians, "training_rows": len(features)}, indent=2), encoding="utf-8"
    )
    manifest = {
        "schema_version": 2,
        "created_with": "scripts/train_demo_model.py (synthetic VOLTA data)",
        "scaler_features": int(scaler.n_features_in_),
        "numeric_features": len(NUMERIC_FEATURES),
        "embedding_features": len(EMBEDDING_FEATURES),
        "raw_embedding_dimension": RAW_EMBEDDING_DIM,
        "pca_dimension_per_embedding": PCA_DIM,
        "window_size": WINDOW_SIZE,
        "stride": STRIDE,
        "embedding_model": EMBEDDING_MODEL,
        "files": {path.name: {"size_bytes": path.stat().st_size, "sha256": sha256_file(path)}
                  for path in sorted(artifacts_dir.glob("*.pkl"))},
    }
    (artifacts_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def build_sequences(work: Path, analysis_ids: list[str], artifacts_dir: Path, embeddings_csv: Path) -> np.ndarray:
    tensors = []
    for analysis_id in analysis_ids:
        report = dl_preprocess(analysis_id=analysis_id, output_root=work / "runs", artifacts_dir=artifacts_dir,
                               embeddings_file=embeddings_csv, overwrite=True)
        if report.get("status") != "success":
            raise RuntimeError(f"dl_preprocess failed for {analysis_id}: {report}")
        tensors.append(np.load(report["artifacts"]["sequences"]))
    return np.concatenate(tensors).astype(np.float32)


def train(sequences: np.ndarray, out_dir: Path, *, epochs: int, seed: int) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(sequences))
    split = max(1, int(0.9 * len(order)))
    train_x = torch.from_numpy(sequences[order[:split]])
    val_x = torch.from_numpy(sequences[order[split:]])
    model = build_model(MODEL_CONFIG)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.MSELoss()
    best, best_state, history = float("inf"), None, []
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(train_x))
        losses = []
        for start in range(0, len(perm), 64):
            batch = train_x[perm[start:start + 64]]
            optimiser.zero_grad()
            loss = loss_fn(model(batch), batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            val = float(loss_fn(model(val_x), val_x))
        history.append({"epoch": epoch, "train_mse": float(np.mean(losses)), "val_mse": val})
        print(f"epoch {epoch:02d}  train={np.mean(losses):.4f}  val={val:.4f}")
        if val < best:
            best, best_state = val, {k: v.detach().clone() for k, v in model.state_dict().items()}
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, out_dir / "best_lstm_transformer.pt")
    torch.save(model.state_dict(), out_dir / "final_lstm_transformer.pt")
    manifest = {
        "model_config": {**MODEL_CONFIG, "lstm_units": list(MODEL_CONFIG["lstm_units"])},
        "training": {"sequences": int(len(sequences)), "epochs": epochs, "best_val_mse": best, "history": history,
                     "data": "synthetic healthy VOLTA meters (scripts/train_demo_model.py)"},
    }
    for name in ("best_lstm_transformer.pt", "final_lstm_transformer.pt"):
        path = out_dir / name
        manifest[name] = {"sha256": sha256_file(path), "size_bytes": path.stat().st_size}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--meters", type=int, default=40)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", default="models/demo")
    parser.add_argument("--keep-work-dir", action="store_true")
    args = parser.parse_args()

    out = Path(args.output)
    artifacts_dir = out / "dl_preprocessing"
    embeddings_csv = artifacts_dir / "event_embeddings.csv"
    work = Path(tempfile.mkdtemp(prefix="meterwatch_train_"))
    try:
        print("1/5 embedding the event catalogue ...")
        build_embedding_reference(embeddings_csv)
        print(f"2/5 generating {args.meters} healthy meters ...")
        ids = prepare_meters(work, args.meters, args.seed)
        print("3/5 fitting encoders, PCA and scaler ...")
        fit_artifacts(work, ids, artifacts_dir, embeddings_csv)
        print("4/5 building sequence tensors ...")
        sequences = build_sequences(work, ids, artifacts_dir, embeddings_csv)
        print(f"    {sequences.shape[0]} sequences of shape {sequences.shape[1:]}")
        print("5/5 training the LSTM-Transformer autoencoder ...")
        manifest = train(sequences, out / "dl_detection", epochs=args.epochs, seed=args.seed)
        print(f"best validation MSE: {manifest['training']['best_val_mse']:.4f}")
    finally:
        if not args.keep_work_dir:
            shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
