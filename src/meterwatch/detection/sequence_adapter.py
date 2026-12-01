from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

TOOL_NAME = "Sequence_Detector_Adapter"
TOOL_VERSION = "1.1.0"


def _read_json(path: str | Path) -> dict[str, Any]:
    p = Path(path).expanduser().resolve()
    payload = json.loads(p.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {p}")
    return payload


def _shared_memory_api():
    try:
        from meterwatch.memory.analysis_state.store import load_state_for_analysis
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Analysis_State_Shared_Memory v3 is required for shared-memory mode."
        ) from exc
    return load_state_for_analysis


def _find_iteration(unit: Any, iteration: int | None) -> tuple[Any, int]:
    target = int(iteration or getattr(unit, "current_iteration", 0) or 1)
    rows = list(getattr(unit, "iterations", []) or [])
    row = next((r for r in rows if int(getattr(r, "iteration", 0)) == target), None)
    if row is None:
        row = next(
            (
                r for r in sorted(
                    rows,
                    key=lambda value: int(getattr(value, "iteration", 0)),
                    reverse=True,
                )
                if int(getattr(r, "iteration", 0)) <= target
            ),
            None,
        )
    if row is None:
        raise ValueError(f"Analysis unit has no iteration at or before {target}")
    return row, target


def _latest_query_ref(unit: Any, iteration: int) -> str | None:
    rows = sorted(
        (
            row for row in (getattr(unit, "iterations", []) or [])
            if int(getattr(row, "iteration", 0)) <= int(iteration)
        ),
        key=lambda row: int(getattr(row, "iteration", 0)),
        reverse=True,
    )
    for row in rows:
        stage = row.rag.query_builder
        ref = getattr(stage, "output_ref", None)
        if getattr(stage, "status", None) == "completed" and ref:
            path = Path(ref).expanduser().resolve()
            if path.is_file():
                return str(path)
    return None


def _candidate_sequence_paths(state: Any, analysis_id: str, output_root: str | Path, explicit: str | Path | None) -> list[Path]:
    out: list[Path] = []
    def add(value: str | Path | None) -> None:
        if value is None or not str(value).strip():
            return
        p = Path(value).expanduser().resolve()
        if p not in out:
            out.append(p)
    add(explicit)
    # Shared Memory v3 keeps preprocessing lightweight. For logs, output_ref may
    # point either directly to sequence_views.jsonl or to a preprocessing report.
    preprocessing_logs = getattr(getattr(state, "preprocessing", None), "logs", None)
    preprocessing_ref = getattr(preprocessing_logs, "output_ref", None)
    if preprocessing_ref:
        ref_path = Path(preprocessing_ref).expanduser().resolve()
        if ref_path.suffix.lower() == ".jsonl":
            add(ref_path)
        elif ref_path.is_file():
            try:
                report = _read_json(ref_path)
                outputs = report.get("outputs") if isinstance(report.get("outputs"), Mapping) else {}
                for key in ("sequence_views", "sequence_views_path", "sequence_views_jsonl", "output_jsonl"):
                    add(outputs.get(key)); add(report.get(key))
            except Exception:
                pass
    root = Path(output_root).expanduser().resolve() / analysis_id / "rag"
    add(root / "sequence_views.jsonl")
    add(root / "preprocessing" / "sequence_views.jsonl")
    return out


def _resolve_sequence_path(state: Any, analysis_id: str, output_root: str | Path, explicit: str | Path | None) -> Path:
    candidates = _candidate_sequence_paths(state, analysis_id, output_root, explicit)
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError("Could not resolve sequence_views.jsonl. Searched: " + ", ".join(map(str, candidates)))


def _load_sequence_view(path: Path, analysis_id: str, analysis_unit_id: str) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as f:
        for line_no, raw in enumerate(f, start=1):
            if not raw.strip():
                continue
            row = json.loads(raw)
            if not isinstance(row, dict) or str(row.get("analysis_unit_id") or "") != analysis_unit_id:
                continue
            row_analysis = str(row.get("analysis_id") or "")
            if row_analysis and row_analysis != analysis_id:
                raise ValueError(f"analysis_id mismatch in {path}:{line_no}")
            return row
    raise KeyError(f"{analysis_unit_id} not found in {path}")


def _event_line(event: Mapping[str, Any]) -> str:
    idx = event.get("event_index")
    ts = event.get("event_timestamp", event.get("timestamp"))
    log_type = event.get("log_type", event.get("log_name"))
    event_id = event.get("event_id")
    event_name = event.get("event_name", event.get("description"))
    parts = [f"[event_index={idx}]", f"timestamp={ts}"]
    if log_type not in (None, ""):
        parts.append(f"log_type={log_type}")
    if event_id not in (None, ""):
        parts.append(f"event_id={event_id}")
    if event_name not in (None, ""):
        parts.append(f"event_name={event_name}")
    details = event.get("details")
    if details not in (None, ""):
        parts.append(f"details={details}")
    return " | ".join(parts)


def _representation(view: Mapping[str, Any], key: str, events: list[Mapping[str, Any]]) -> str:
    reps = view.get("representations") if isinstance(view.get("representations"), Mapping) else {}
    value = reps.get(key)
    if isinstance(value, str) and value.strip():
        return value.strip()
    return "\n".join(_event_line(e) for e in events)


def _query_context(query_payload: Mapping[str, Any] | None) -> tuple[dict[str, Any], list[str]]:
    if not query_payload:
        return {}, []
    facts = query_payload.get("context_facts") if isinstance(query_payload.get("context_facts"), Mapping) else {}
    device_context = dict(facts.get("device_context") or {}) if isinstance(facts.get("device_context"), Mapping) else {}
    refs = [str(x) for x in (facts.get("auxiliary_context_refs") or []) if str(x).strip()]
    return device_context, refs


_LP_LABELS = {7:("PDN","Power down (total outage during capture period)"),6:("RES","Reserved (should be 0)"),5:("CAD","Clock adjusted (> sync limit)"),4:("CDI","Net-metering/consumer mode reprogramming"),3:("DST","Daylight saving active"),2:("DNV","Data not valid (billing needs validation)"),1:("CIV","Clock invalid"),0:("ERR","Critical error")}

def _parse_dt(value: Any) -> datetime | None:
    if value is None: return None
    text=str(value).strip().replace("Z","+00:00")
    try: return datetime.fromisoformat(text)
    except Exception: pass
    for fmt in ("%d/%m/%Y %H:%M:%S","%Y-%m-%d %H:%M:%S"):
        try: return datetime.strptime(text,fmt)
        except Exception: pass
    return None

def _iter_aux_rows(obj: Any):
    if isinstance(obj, Mapping):
        for key in ("data","rows","items","records","values"):
            if key in obj:
                yield from _iter_aux_rows(obj[key]); return
        if obj and all(not isinstance(v,(dict,list,tuple)) for v in obj.values()):
            yield dict(obj); return
        for v in obj.values():
            if isinstance(v,(dict,list,tuple)): yield from _iter_aux_rows(v)
    elif isinstance(obj,(list,tuple)):
        for x in obj: yield from _iter_aux_rows(x)

def _decode_lp_value(value: Any) -> dict[str, Any] | None:
    try:
        text=str(value).strip(); n=int(text,16) if text.lower().startswith("0x") else int(float(text))
    except Exception: return None
    if not 0 <= n <= 255: return None
    bits=[{"bit":b,"code":code,"description":desc} for b,(code,desc) in _LP_LABELS.items() if n & (1<<b)]
    return {"value":n,"bits":bits}

def _load_lp_status_from_refs(refs: list[str], before_timestamp: str | None, max_rows: int = 12) -> list[dict[str, Any]]:
    target=_parse_dt(before_timestamp); found=[]
    for ref in refs:
        path=Path(ref).expanduser()
        if not path.is_absolute(): path=path.resolve()
        if not path.is_file() or path.suffix.lower() != ".json": continue
        try: payload=json.loads(path.read_text(encoding="utf-8-sig"))
        except Exception: continue
        for row in _iter_aux_rows(payload):
            ts_value=next((row.get(k) for k in row if str(k).casefold() in {"clock","timestamp","datetime","date","time"}),None)
            row_dt=_parse_dt(ts_value)
            if target is not None and row_dt is not None:
                try:
                    if row_dt > target: continue
                except TypeError:
                    # timezone-aware vs naive: compare after stripping tz only for ordering fallback
                    if row_dt.replace(tzinfo=None) > target.replace(tzinfo=None): continue
            for key,value in row.items():
                nk=str(key).casefold().replace(" ","").replace("_","")
                if nk not in {"lp1status","lp2status","lp3status"}: continue
                dec=_decode_lp_value(value)
                if dec and dec["bits"]:
                    found.append({"timestamp":ts_value,"field":str(key),"raw":str(value),"value":dec["value"],"bits":dec["bits"],"source_file":path.name,"_dt":row_dt})
    found.sort(key=lambda x: (x.get("_dt") is None, x.get("_dt") or datetime.min))
    out=found[-max_rows:]
    for x in out: x.pop("_dt",None)
    return out


def build_adapter_payload(
    *,
    analysis_id: str,
    analysis_unit_id: str,
    iteration: int,
    sequence_index: int,
    meter_id: str,
    product: str | None,
    meter_type: str | None,
    view: Mapping[str, Any],
    sequence_view_path: str | Path,
    query_payload: Mapping[str, Any] | None = None,
    query_output_ref: str | None = None,
) -> dict[str, Any]:
    core = view.get("core") if isinstance(view.get("core"), Mapping) else {}
    context = view.get("context") if isinstance(view.get("context"), Mapping) else {}
    events = [dict(x) for x in (core.get("events") or []) if isinstance(x, Mapping)]
    before = [dict(x) for x in (context.get("before_events") or []) if isinstance(x, Mapping)]
    after = [dict(x) for x in (context.get("after_events") or []) if isinstance(x, Mapping)]
    if not events:
        raise ValueError("Sequence view contains no core events")

    start = int(core.get("start_event_index", events[0].get("event_index", 0)))
    end = int(core.get("end_event_index", events[-1].get("event_index", start)))
    core_text = _representation(view, "core_text", events)
    before_text = _representation(view, "context_before_text", before)
    after_text = _representation(view, "context_after_text", after)
    device_context, auxiliary_refs = _query_context(query_payload)

    context_chunk: dict[str, Any] = {
        "lookback_rows": len(before),
        "prev_lines": [line for line in before_text.splitlines() if line.strip()],
    }
    if device_context:
        context_chunk["device_context"] = device_context
    start_timestamp = None
    if events:
        start_timestamp = events[0].get("event_timestamp", events[0].get("timestamp"))
    lp_status_decode = _load_lp_status_from_refs(auxiliary_refs, str(start_timestamp) if start_timestamp else None)
    if lp_status_decode:
        # Recreates the historical event-log status backfill from non-log/profile data.
        context_chunk["lp_status_decode"] = lp_status_decode

    return {
        "schema_version": "1.0",
        "status": "success",
        "tool": TOOL_NAME,
        "tool_version": TOOL_VERSION,
        "analysis_id": analysis_id,
        "analysis_unit_id": analysis_unit_id,
        "iteration": int(iteration),
        "sequence_index": int(sequence_index),
        "source_kind": "event_sequence",
        "meter_id": meter_id,
        "product": product,
        "meter_type": meter_type,
        "chunk": {
            "file_name": "canonical_event_stream",
            "chunk_index": int(sequence_index),
            "start_row": start,
            "end_row_exclusive": end + 1,
            "chunk_text": core_text,
            "context_chunk": context_chunk,
            "is_toon": False,
        },
        "source_refs": {
            "sequence_view_path": str(Path(sequence_view_path).expanduser().resolve()),
            "query_builder_output_ref": query_output_ref,
            "auxiliary_context_refs": auxiliary_refs,
        },
        "compatibility": {
            "historical_chunk_rows": len(events),
            "historical_lookback_rows": len(before),
            "context_after_preserved_as_metadata_only": after_text,
        },
    }


def build_one_from_shared_memory(*, analysis_id: str, analysis_unit_id: str, analysis_iteration: int | None, output_root: str | Path, sequence_views_path: str | Path | None) -> dict[str, Any]:
    load_state = _shared_memory_api()
    state = load_state(output_root, analysis_id)
    if str(getattr(state, "schema_version", "")) != "3.0":
        raise ValueError("Sequence_Detector_Adapter v1.1 requires Shared Memory schema_version 3.0")
    if analysis_unit_id not in state.logs:
        if analysis_unit_id in state.non_logs:
            raise ValueError(
                f"{analysis_unit_id} is a non-log unit; Sequence_Detector_Adapter only accepts log sequences"
            )
        raise KeyError(f"Unknown log analysis_unit_id: {analysis_unit_id}")
    unit = state.logs[analysis_unit_id]
    row, iteration = _find_iteration(unit, analysis_iteration)
    sequence_path = _resolve_sequence_path(state, analysis_id, output_root, sequence_views_path)
    view = _load_sequence_view(sequence_path, analysis_id, analysis_unit_id)

    state_start = int(unit.sequence.start_event_index)
    state_end = int(unit.sequence.end_event_index)
    core = view.get("core") or {}
    if (int(core.get("start_event_index", state_start)), int(core.get("end_event_index", state_end))) != (state_start, state_end):
        raise ValueError("Shared Memory bounds do not match sequence view bounds")

    query_ref = _latest_query_ref(unit, iteration)
    query_payload = _read_json(query_ref) if query_ref else None
    request = state.request
    meter_id = getattr(request, "meter_id", None) or (list(getattr(request, "meter_ids", []) or [None])[0]) or view.get("meter_id")
    if not meter_id:
        raise ValueError("meter_id not available in Shared Memory or sequence view")

    return build_adapter_payload(
        analysis_id=analysis_id,
        analysis_unit_id=analysis_unit_id,
        iteration=iteration,
        sequence_index=int(unit.sequence.sequence_index),
        meter_id=str(meter_id),
        product=getattr(request, "product", None),
        meter_type=getattr(request, "meter_type", None),
        view=view,
        sequence_view_path=sequence_path,
        query_payload=query_payload,
        query_output_ref=str(query_ref) if query_ref else None,
    )


def _output_path(output_root: str | Path, analysis_id: str, analysis_unit_id: str, iteration: int) -> Path:
    return Path(output_root).expanduser().resolve() / analysis_id / "rag" / "detector_adapter" / analysis_unit_id / f"detector_input_i{iteration}.json"


def _write(path: Path, payload: Mapping[str, Any], overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Output exists: {path}; pass --overwrite")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Adapt current RAG event sequences to the validated historical detector input contract.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build-one")
    p.add_argument("--analysis-id", required=True)
    p.add_argument("--analysis-unit-id", required=True)
    p.add_argument("--analysis-iteration", type=int, default=None)
    p.add_argument("--output-root", default="data/processed")
    p.add_argument("--sequence-views-path", default=None)
    p.add_argument("--write-output", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    payload = build_one_from_shared_memory(
        analysis_id=args.analysis_id,
        analysis_unit_id=args.analysis_unit_id,
        analysis_iteration=args.analysis_iteration,
        output_root=args.output_root,
        sequence_views_path=args.sequence_views_path,
    )
    if args.write_output:
        path = _output_path(args.output_root, args.analysis_id, args.analysis_unit_id, int(payload["iteration"]))
        _write(path, payload, args.overwrite)
        print(str(path))
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
