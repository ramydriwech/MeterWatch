from __future__ import annotations

from pathlib import Path


def _default_state_path(output_root: str | Path, analysis_id: str) -> Path:
    return Path(output_root) / analysis_id / "shared_memory" / "analysis_state.json"


def _state_api(*, required: bool):
    try:
        from meterwatch.memory.analysis_state.store import load_state, state_path
    except ImportError as exc:
        if not required:
            return None
        raise RuntimeError(
            "Analysis_State_Shared_Memory v3.0 is required because a Shared Memory state exists. "
            "Install the validated v3.0 package before running Sequence_Query_Builder."
        ) from exc
    return state_path, load_state


def shared_memory_state_path(output_root: str | Path, analysis_id: str) -> Path:
    api = _state_api(required=False)
    if api is None:
        return _default_state_path(output_root, analysis_id)
    state_path, _ = api
    return Path(state_path(output_root, analysis_id))


def load_v3_state_if_present(output_root: str | Path, analysis_id: str):
    path = shared_memory_state_path(output_root, analysis_id)
    if not path.is_file():
        return None, path
    api = _state_api(required=True)
    assert api is not None
    _, load_state = api
    state = load_state(path)
    if str(state.schema_version) != "3.0":
        raise RuntimeError(
            f"Shared Memory schema mismatch at {path}: expected 3.0, got {state.schema_version!r}."
        )
    if state.analysis_id != analysis_id:
        raise RuntimeError(
            f"Shared Memory analysis_id mismatch: expected {analysis_id!r}, got {state.analysis_id!r}."
        )
    return state, path


def resolve_canonical_input_paths(
    *,
    output_root: str | Path,
    analysis_id: str,
    manifest_fallback: Path,
    log_units_fallback: Path,
) -> tuple[Path, Path]:
    """Prefer canonical input references owned by Shared Memory v3.

    The RAG sequence views and auxiliary catalog remain Query Builder inputs on their
    established paths and are intentionally not changed by this routing-only patch.
    """
    state, _ = load_v3_state_if_present(output_root, analysis_id)
    if state is None:
        return manifest_fallback, log_units_fallback

    manifest = (
        Path(state.canonical_data.manifest_path)
        if state.canonical_data.manifest_path
        else manifest_fallback
    )
    log_units = (
        Path(state.canonical_data.logs_units_path)
        if state.canonical_data.logs_units_path
        else log_units_fallback
    )
    return manifest, log_units
