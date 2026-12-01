from __future__ import annotations

import json
import re
import shutil
import uuid
from collections.abc import Callable
from pathlib import Path

from meterwatch.ingestion.rag_preprocessing.renaming_json_files import (
    _extract_meter_type,
    _extract_product,
    rename_file_with_meter_type,
)

from .models import NormalizedInput


_METER_ID_RE = re.compile(r"(?i)(MTR\d+)")
_METER_CANONICAL_RE = re.compile(
    r"^(?P<identifier>MTR\d+)_(?P<meter_type>[\w.-]+)_(?P<product>[\w.-]+)\.json$",
    re.IGNORECASE,
)
_TMP_CANONICAL_RE = re.compile(
    r"^(?P<identifier>TMP_[A-F0-9]{8})_(?P<meter_type>[\w.-]+)_(?P<product>[\w.-]+)\.json$",
    re.IGNORECASE,
)


def _validated_component(value: object, label: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise ValueError(f"{label} is empty")
    if not re.fullmatch(r"[\w.-]+", text):
        raise ValueError(f"{label} contains unsupported filename characters: {text!r}")
    return text


def parse_canonical_filename(path: str | Path) -> dict[str, str] | None:
    name = Path(path).name
    match = _METER_CANONICAL_RE.fullmatch(name) or _TMP_CANONICAL_RE.fullmatch(name)
    if match is None:
        return None
    identifier = match.group("identifier").upper()
    return {
        "identifier": identifier,
        "identifier_kind": "technical" if identifier.startswith("TMP_") else "meter",
        "meter_type": _validated_component(match.group("meter_type"), "meter_type"),
        "product": _validated_component(match.group("product"), "product"),
    }


def _validate_json_or_ndjson(path: Path) -> None:
    text = path.read_text(encoding="utf-8-sig").strip()
    if not text:
        raise ValueError(f"Input JSON is empty: {path}")
    try:
        json.loads(text)
        return
    except json.JSONDecodeError:
        pass
    records = 0
    for line_number, raw in enumerate(text.splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON/NDJSON at line {line_number} in {path}: {exc}"
            ) from exc
        records += 1
    if records == 0:
        raise ValueError(f"Input contains no JSON records: {path}")


def _technical_id(factory: Callable[[], str] | None) -> str:
    token = (factory() if factory else uuid.uuid4().hex[:8]).strip().upper()
    token = re.sub(r"[^A-F0-9]", "", token)[:8]
    if len(token) != 8:
        raise ValueError("technical id factory must provide at least 8 hexadecimal characters")
    return f"TMP_{token}"


def normalize_json_input(
    *,
    raw_json_path: str | Path,
    staging_dir: str | Path,
    known_meter_id: str | None = None,
    technical_id_factory: Callable[[], str] | None = None,
    overwrite: bool = False,
) -> NormalizedInput:
    source = Path(raw_json_path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Input JSON not found: {source}")
    _validate_json_or_ndjson(source)

    already_canonical = parse_canonical_filename(source)
    if already_canonical is not None:
        identifier = already_canonical["identifier"]
        return NormalizedInput(
            source_path=source,
            normalized_path=source,
            identifier=identifier,
            identifier_kind=already_canonical["identifier_kind"],
            meter_type=already_canonical["meter_type"],
            product=already_canonical["product"],
            renamed=False,
            technical_input_id=identifier if identifier.startswith("TMP_") else None,
            meter_id=identifier if identifier.startswith("MTR") else None,
        )

    explicit_meter = str(known_meter_id or "").strip().upper() or None
    if explicit_meter is not None and not re.fullmatch(r"MTR\d+", explicit_meter):
        raise ValueError("known_meter_id must match the project MTR<number> convention")
    filename_match = _METER_ID_RE.search(source.stem)
    identifier = explicit_meter or (
        filename_match.group(1).upper() if filename_match is not None else None
    )
    if identifier is None:
        identifier = _technical_id(technical_id_factory)

    meter_type = _extract_meter_type(str(source))
    if meter_type is None:
        raise ValueError("MeterType not found anywhere in the input JSON/NDJSON.")
    product = _extract_product(str(source))
    if product is None:
        raise ValueError("Product not found anywhere in the input JSON/NDJSON.")
    _validated_component(meter_type, "meter_type")
    _validated_component(product, "product")

    work_dir = Path(staging_dir).expanduser().resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    staged = work_dir / f"{identifier}.json"
    if staged.exists():
        if not overwrite:
            raise FileExistsError(f"Normalized input staging file already exists: {staged}")
        staged.unlink()
    canonical_target = work_dir / f"{identifier}_{meter_type}_{product}.json"
    if canonical_target.exists():
        if not overwrite:
            raise FileExistsError(f"Normalized input staging file already exists: {canonical_target}")
        canonical_target.unlink()
    shutil.copy2(source, staged)

    # The supplied renamer remains the source of truth for fuzzy MeterType/Product
    # extraction and filename sanitization. The orchestrator only prepares its prefix.
    renamed_path = Path(rename_file_with_meter_type(str(staged))).resolve()
    canonical = parse_canonical_filename(renamed_path)
    if canonical is None:
        raise RuntimeError(
            f"renaming_json_files produced a non-canonical filename: {renamed_path.name}"
        )
    return NormalizedInput(
        source_path=source,
        normalized_path=renamed_path,
        identifier=canonical["identifier"],
        identifier_kind=canonical["identifier_kind"],
        meter_type=canonical["meter_type"],
        product=canonical["product"],
        renamed=True,
        technical_input_id=(
            canonical["identifier"]
            if canonical["identifier_kind"] == "technical"
            else None
        ),
        meter_id=(
            canonical["identifier"] if canonical["identifier_kind"] == "meter" else None
        ),
    )
