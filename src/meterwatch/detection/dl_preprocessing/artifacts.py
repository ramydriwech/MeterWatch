from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import joblib

from .config import EMBEDDING_FEATURES, NUMERIC_FEATURES, PCA_DIM


@dataclass(frozen=True)
class ArtifactBundle:
    scaler: Any
    pca_objects: Mapping[str, Any]
    le_event: Any
    le_log: Any
    le_meter: Any
    directory: Path


def sha256_file(path: str | Path) -> str:
    source = Path(path)
    digest = hashlib.sha256()
    with source.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_artifacts(artifacts_dir: str | Path) -> ArtifactBundle:
    directory = Path(artifacts_dir).expanduser().resolve()
    required = {
        "scaler": directory / "scaler.pkl",
        "pca_objects": directory / "pca_objects.pkl",
        "le_event": directory / "le_event.pkl",
        "le_log": directory / "le_log.pkl",
        "le_meter": directory / "le_meter.pkl",
    }
    missing = [str(path) for path in required.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing preprocessing artifacts: " + ", ".join(missing))

    return ArtifactBundle(
        scaler=joblib.load(required["scaler"]),
        pca_objects=joblib.load(required["pca_objects"]),
        le_event=joblib.load(required["le_event"]),
        le_log=joblib.load(required["le_log"]),
        le_meter=joblib.load(required["le_meter"]),
        directory=directory,
    )


def validate_artifacts(artifacts_dir: str | Path) -> dict:
    directory = Path(artifacts_dir).expanduser().resolve()
    try:
        bundle = load_artifacts(directory)
    except Exception as exc:
        return {
            "status": "error",
            "error_type": type(exc).__name__,
            "message": str(exc),
            "artifacts_directory": str(directory),
        }

    errors: list[str] = []
    expected_features = len(NUMERIC_FEATURES) + len(EMBEDDING_FEATURES) * PCA_DIM
    scaler_features = int(getattr(bundle.scaler, "n_features_in_", -1))
    if scaler_features != expected_features:
        errors.append(
            f"Scaler expects {scaler_features} features; configuration produces {expected_features}."
        )

    pca_summary = {}
    for name in EMBEDDING_FEATURES:
        pca = bundle.pca_objects.get(name)
        if pca is None:
            errors.append(f"Missing PCA object for {name}.")
            continue
        n_components = int(getattr(pca, "n_components_", -1))
        pca_summary[name] = n_components
        if n_components != PCA_DIM:
            errors.append(f"PCA {name} has {n_components} components; expected {PCA_DIM}.")

    files = {}
    for name in ("scaler.pkl", "pca_objects.pkl", "le_event.pkl", "le_log.pkl", "le_meter.pkl"):
        path = directory / name
        files[name] = {
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }

    return {
        "status": "success" if not errors else "error",
        "artifacts_directory": str(directory),
        "scaler_features": scaler_features,
        "expected_features": expected_features,
        "pca_components": pca_summary,
        "encoder_classes": {
            "event": len(getattr(bundle.le_event, "classes_", [])),
            "log": len(getattr(bundle.le_log, "classes_", [])),
            "meter": len(getattr(bundle.le_meter, "classes_", [])),
        },
        "files": files,
        "errors": errors,
    }
