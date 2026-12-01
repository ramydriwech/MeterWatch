from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable, Mapping
from datetime import datetime

from meterwatch.memory.analysis_state.external_journal import ExternalToolJournal

TOOL_NAME = "Auxiliary_Detector_Adapter"
TOOL_VERSION = "1.2.1"

_LP_LABELS = {
    7: ("PDN", "Power down (total outage during capture period)"),
    6: ("RES", "Reserved (should be 0)"),
    5: ("CAD", "Clock adjusted (> sync limit)"),
    4: ("CDI", "Net-metering/consumer mode reprogramming"),
    3: ("DST", "Daylight saving active"),
    2: ("DNV", "Data not valid (billing needs validation)"),
    1: ("CIV", "Clock invalid"),
    0: ("ERR", "Critical error"),
}


def stable_hash(*parts: Any, length: int = 12) -> str:
    raw = "\x1f".join(str(x) for x in parts)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:length]


def decode_lp_status(value: Any) -> dict[str, Any] | None:
    try:
        s = str(value).strip()
        n = int(s, 16) if s.lower().startswith("0x") else int(float(s))
    except Exception:
        return None
    if not 0 <= n <= 255:
        return None
    bits = [{"bit": bit, "code": code, "description": desc} for bit, (code, desc) in _LP_LABELS.items() if n & (1 << bit)]
    return {"value": n, "bits": bits}


def _iter_rows(obj: Any) -> Iterable[dict[str, Any]]:
    if isinstance(obj, dict):
        for key in ("data", "rows", "items", "records", "values"):
            if key in obj:
                yield from _iter_rows(obj[key])
                return
        # Treat a scalar-ish dict as one row; otherwise recursively walk nested containers.
        if obj and all(not isinstance(v, (dict, list, tuple)) for v in obj.values()):
            yield dict(obj)
            return
        emitted = False
        for value in obj.values():
            if isinstance(value, (dict, list, tuple)):
                for row in _iter_rows(value):
                    emitted = True
                    yield row
        if not emitted and obj:
            yield dict(obj)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            if isinstance(item, dict):
                yield from _iter_rows(item)
            elif isinstance(item, (list, tuple)):
                yield from _iter_rows(item)


def load_rows(path: str | Path) -> tuple[str, list[dict[str, Any]]]:
    p = Path(path).expanduser().resolve()
    payload = json.loads(p.read_text(encoding="utf-8-sig"))
    block_name = p.stem
    if isinstance(payload, dict) and payload.get("block_name"):
        block_name = str(payload["block_name"])
    rows = list(_iter_rows(payload))
    return block_name, rows


def _key_rank(key: str) -> tuple[int, str]:
    k = key.casefold().replace("_", " ")
    if k.strip() in {"clock", "timestamp", "datetime", "date", "time"}:
        return (0, key)
    if "lp" in k and "status" in k:
        return (1, key)
    return (2, key)


def row_to_line(row: Mapping[str, Any]) -> str:
    return " | ".join(f"{k}={row.get(k)}" for k in sorted(row.keys(), key=_key_rank))


def _lp_decode_from_rows(rows: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        timestamp = next((row.get(k) for k in row if str(k).casefold() in {"clock", "timestamp", "datetime", "date", "time"}), None)
        for k, v in row.items():
            nk = re.sub(r"[ _]", "", str(k).casefold())
            if nk not in {"lp1status", "lp2status", "lp3status"}:
                continue
            decoded = decode_lp_status(v)
            if decoded and decoded["bits"]:
                out.append({"timestamp": timestamp, "field": str(k), "raw": str(v), "value": decoded["value"], "bits": decoded["bits"]})
    return out[-12:]



def _parse_dt(value: Any) -> datetime | None:
    """Best-effort equivalent of the legacy parse_dt for auxiliary ISO/day-first timestamps."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    # Current rag_preprocessing emits ISO timestamps; keep legacy day-first forms too.
    candidates = [text]
    if text.endswith("Z"):
        candidates.append(text[:-1] + "+00:00")
    for candidate in candidates:
        try:
            return datetime.fromisoformat(candidate)
        except Exception:
            pass
    for fmt in ("%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(text, fmt)
        except Exception:
            pass
    return None


def _row_timestamp(row: Mapping[str, Any]) -> Any:
    for key in row:
        if str(key).casefold() in {"clock", "timestamp", "datetime", "date", "time"}:
            value = row.get(key)
            if value not in (None, ""):
                return value
    return None


def preload_profile_status_rows(folder: str | Path) -> list[dict[str, Any]]:
    """
    Reproduce the legacy hybrid_detect_all profile-status preload for non-log JSON:
    scan JSON files in filename order, keep only non-zero decoded LP1/LP2/LP3 status rows,
    and preserve scan order (the historical implementation did not sort the final list).
    """
    root = Path(folder).expanduser().resolve()
    items: list[dict[str, Any]] = []
    if not root.exists():
        return items
    for source in sorted(root.rglob("*.json")):
        if "log" in source.name.casefold():
            continue
        try:
            _, rows = load_rows(source)
        except Exception:
            continue
        for row in rows:
            ts_raw = _row_timestamp(row)
            ts_dt = _parse_dt(ts_raw)
            if ts_dt is None:
                continue
            for field, raw in row.items():
                normalized = re.sub(r"[ _]", "", str(field).casefold())
                if normalized not in {"lp1status", "lp2status", "lp3status"}:
                    continue
                decoded = decode_lp_status(raw)
                if not decoded or not decoded["bits"]:
                    continue
                canonical_field = {
                    "lp1status": "LP1Status",
                    "lp2status": "LP2Status",
                    "lp3status": "LP3Status",
                }[normalized]
                items.append({
                    "timestamp": ts_raw,
                    "field": canonical_field,
                    "raw": str(raw),
                    "value": decoded["value"],
                    "bits": decoded["bits"],
                    "__source_file": source.name,
                    "_ts_dt": ts_dt,
                })
    return items


def _last_n_status_before(status_rows: list[dict[str, Any]], timestamp: Any, n: int) -> list[dict[str, Any]]:
    t = _parse_dt(timestamp)
    if t is None or n <= 0:
        return []
    selected: list[dict[str, Any]] = []
    for row in status_rows:
        ts = row.get("_ts_dt")
        if ts is not None and ts <= t:
            selected.append({k: v for k, v in row.items() if k != "_ts_dt"})
    return selected[-n:]


def _attach_lp_status_from_status_rows(context: dict[str, Any]) -> None:
    status_rows = context.get("status_rows") or []
    decoded: list[dict[str, Any]] = []
    for row in status_rows:
        field = str(row.get("field") or "")
        normalized = field.casefold().replace(" ", "")
        if normalized not in {"lp1status", "lp2status", "lp3status"}:
            continue
        decoded.append({
            "timestamp": row.get("timestamp"),
            "field": field,
            "raw": row.get("raw"),
            "value": row.get("value"),
            "bits": row.get("bits"),
            "source_file": row.get("__source_file"),
        })
    # Historical behavior: when backfilled statuses exist, they replace the chunk-level LP decode.
    if decoded:
        context["lp_status_decode"] = decoded[-12:]


def _neutral_knowledge_request(block_name: str, rows: list[Mapping[str, Any]], product: str | None, meter_type: str | None) -> tuple[str, str]:
    fields: list[str] = []
    for row in rows[:20]:
        for key in row.keys():
            key = str(key)
            if key not in fields:
                fields.append(key)
            if len(fields) >= 20:
                break
        if len(fields) >= 20:
            break
    identity = ""
    if product or meter_type:
        identity = f" for product {product or 'unspecified'} and meter type {meter_type or 'unspecified'}"
    field_text = ", ".join(fields) if fields else "the observed fields"
    question = (
        f"What product-defined specifications, rules, Jira issues, and field semantics apply to the non-log block '{block_name}'{identity}, "
        f"especially for these observed fields: {field_text}?"
    )
    goal = (
        "Obtain documentary context needed to interpret this non-log/Load Profile data block without deciding whether it is anomalous."
    )
    return question, goal


def adapt_file(
    *, path: str | Path, analysis_id: str, meter_id: str, product: str | None, meter_type: str | None,
    chunk_rows: int = 20, lookback_rows: int = 5, chunk_max_chars: int = 6000,
    profile_status_rows: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    p = Path(path).expanduser().resolve()
    block_name, rows = load_rows(p)
    lines = [row_to_line(row) for row in rows if row]
    requests: list[dict[str, Any]] = []
    start = 0
    chunk_index = 0
    while start < len(lines):
        end = min(len(lines), start + max(1, int(chunk_rows)))
        while end > start + 1 and len("\n".join(lines[start:end])) > int(chunk_max_chars):
            end -= 1
        chunk_lines = lines[start:end]
        prev_start = max(0, start - max(0, int(lookback_rows)))
        prev_lines = lines[prev_start:start]
        chunk_raw_rows = rows[start:end]
        lp_status = _lp_decode_from_rows(chunk_raw_rows)
        context: dict[str, Any] = {"lookback_rows": len(prev_lines), "prev_lines": prev_lines}
        if lp_status:
            context["lp_status_decode"] = lp_status

        # Legacy hybrid_detect_all enrichment order:
        # 1) decode LP status in the current chunk;
        # 2) backfill up to lookback_rows historical LP-status rows at/before the chunk hint timestamp;
        # 3) if backfill exists, promote it to lp_status_decode (historically replacing step 1).
        timestamp_hint = _row_timestamp(chunk_raw_rows[0]) if chunk_raw_rows else None
        if profile_status_rows is not None and timestamp_hint is not None:
            status_rows = _last_n_status_before(profile_status_rows, timestamp_hint, int(lookback_rows))
            if status_rows:
                context["status_rows"] = status_rows
                _attach_lp_status_from_status_rows(context)

        question, goal = _neutral_knowledge_request(block_name, chunk_raw_rows, product, meter_type)
        unit_id = f"aux_{stable_hash(analysis_id, p.name, start, end)}_{chunk_index:04d}"
        requests.append({
            "schema_version": "1.0", "status": "success", "tool": TOOL_NAME, "tool_version": TOOL_VERSION,
            "analysis_id": analysis_id, "analysis_unit_id": unit_id, "iteration": 1,
            "source_kind": "auxiliary_non_log", "meter_id": meter_id, "product": product, "meter_type": meter_type,
            "block_name": block_name,
            "chunk": {"file_name": p.name, "chunk_index": chunk_index, "start_row": start, "end_row_exclusive": end,
                      "chunk_text": "\n".join(chunk_lines), "context_chunk": context, "is_toon": False},
            "question": question,
            "goal": goal,
            "source_refs": {"input_path": str(p)},
            "shared_memory": {
                "register_as_sequence_unit": False,
                "register_as_non_log_unit": True,
                "unit_type": "non_log",
                "route": f"non_logs.{unit_id}.iterations[1].rag.query_builder",
                "reason": "Auxiliary blocks are first-class non-log units in Shared Memory v3.",
            },
        })
        start = end
        chunk_index += 1
    return requests


def _collect_inputs(explicit: list[str], directory: str | None) -> list[Path]:
    paths = [Path(x).expanduser().resolve() for x in explicit]
    if directory:
        root = Path(directory).expanduser().resolve()
        paths.extend(sorted(root.rglob("*.json")))
    unique: list[Path] = []
    for p in paths:
        if p.is_file() and p not in unique and "log" not in p.name.casefold():
            unique.append(p)
    return unique

def _execute(args: argparse.Namespace) -> tuple[Path, dict[str, Path]]:
    inputs = _collect_inputs(args.input, args.auxiliary_dir)
    if not inputs:
        raise SystemExit("No non-log JSON input found.")
    # Reproduce the historical preload_profile_status_rows() stage.
    if args.profile_status_dir:
        profile_status_root = Path(args.profile_status_dir).expanduser().resolve()
    elif args.auxiliary_dir:
        profile_status_root = Path(args.auxiliary_dir).expanduser().resolve()
    else:
        # In the current architecture, explicit auxiliary block inputs live together under rag/auxiliary/blocks.
        profile_status_root = inputs[0].parent
    profile_status_rows = preload_profile_status_rows(profile_status_root)

    all_requests: list[dict[str, Any]] = []
    for path in inputs:
        all_requests.extend(adapt_file(path=path, analysis_id=args.analysis_id, meter_id=args.meter_id, product=args.product, meter_type=args.meter_type, chunk_rows=args.chunk_rows, lookback_rows=args.lookback_rows, chunk_max_chars=args.chunk_max_chars, profile_status_rows=profile_status_rows))
    out = Path(args.output_root).expanduser().resolve() / args.analysis_id / "rag" / "auxiliary_detector" / "requests.jsonl"
    if out.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {out}; pass --overwrite")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in all_requests), encoding="utf-8")
    chunks_dir = out.parent / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    chunk_paths: dict[str, Path] = {}
    for request in all_requests:
        unit_id = str(request["analysis_unit_id"])
        chunk_path = chunks_dir / f"{unit_id}.json"
        chunk_path.write_text(json.dumps(request, ensure_ascii=False, indent=2), encoding="utf-8")
        chunk_paths[unit_id] = chunk_path
    return out, chunk_paths


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Adapt current/legacy non-log JSON blocks to the historical detector chunk contract.")
    ap.add_argument("--analysis-id", required=True)
    ap.add_argument("--meter-id", required=True)
    ap.add_argument("--product", default=None)
    ap.add_argument("--meter-type", default=None)
    ap.add_argument("--input", action="append", default=[])
    ap.add_argument("--auxiliary-dir", default=None)
    ap.add_argument("--output-root", default="data/processed")
    ap.add_argument("--chunk-rows", type=int, default=20)
    ap.add_argument("--lookback-rows", type=int, default=5)
    ap.add_argument("--chunk-max-chars", type=int, default=6000)
    ap.add_argument("--profile-status-dir", default=None, help="Directory to scan for legacy profile_status_sorted enrichment. Defaults to --auxiliary-dir or the input file parent.")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no-shared-memory", action="store_true", help="Backward-compatible no-op; the adapter never writes to Shared Memory.")
    args = ap.parse_args(argv)
    journal = ExternalToolJournal(
        output_root=args.output_root,
        analysis_id=args.analysis_id,
        tool_name=TOOL_NAME,
    )
    journal.start(inputs={"meter_id": args.meter_id, "product": args.product, "input_count": len(args.input)})
    try:
        out, chunk_paths = _execute(args)
        journal.artifact(out, kind="auxiliary_detector_requests")
        for unit_id, chunk_path in chunk_paths.items():
            journal.artifact(
                chunk_path,
                kind="auxiliary_detector_input",
                analysis_unit_id=unit_id,
                unit_type="non_log",
                iteration=1,
            )
        journal.finish("success")
    except BaseException as exc:
        journal.finish("failed", error=f"{type(exc).__name__}: {exc}")
        raise
    print(str(out))
    return 0


if __name__ == "__main__": raise SystemExit(main())
