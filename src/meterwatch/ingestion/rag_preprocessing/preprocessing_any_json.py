import os
import re
import json
from typing import Any, Dict, Iterable, List, Tuple, Optional

import pandas as pd

from toon import encode as toon_encode


def _read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()


def _json_loads_maybe(text: str) -> Any:
    return json.loads(text)


def _unwrap_es(obj: Any) -> Any:

    if isinstance(obj, dict) and "_source" in obj and isinstance(obj["_source"], (dict, list)):
        return obj["_source"]
    return obj


def load_any_json_or_ndjson(path: str) -> List[Dict[str, Any]]:

    text = _read_text(path)
    docs: List[Dict[str, Any]] = []
    try:
        obj = _json_loads_maybe(text)
        obj = _unwrap_es(obj)
        if isinstance(obj, dict):
            docs = [obj]
        elif isinstance(obj, list):
            for it in obj:
                it = _unwrap_es(it)
                if isinstance(it, dict):
                    docs.append(it)
        else:
            docs = []
        if docs:
            return docs
    except json.JSONDecodeError:
        pass

    for line in text.splitlines():
        ln = line.strip()
        if not ln:
            continue
        try:
            it = _json_loads_maybe(ln)
        except json.JSONDecodeError:
            continue
        it = _unwrap_es(it)
        if isinstance(it, dict):
            docs.append(it)

    return docs


TS_KEYS = {"Timestamp", "Time", "DateTime", "Clock",
           "timestamp", "time", "datetime", "clock"}
TEXT_KEYS = {"Event", "Description", "Text", "Event Text", "Status",
             "event", "description", "text", "status"}
ID_KEYS = {"Event ID", "EventID", "Code", "Event Code",
           "event_id", "Error Code", "id", "code"}


def safe_name(s: Any, maxlen: int = 160) -> str:
    s = str(s)
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s[:maxlen] if maxlen else s


def split_event_text(text: Any) -> Tuple[Optional[int], str]:

    s = "" if text is None else str(text).strip()
    m = re.match(r"^\s*(\d+)\s*:\s*(.*)$", s)
    if m:
        try:
            return int(m.group(1)), m.group(2).strip()
        except Exception:
            return None, s
    return None, s


def _is_event_like_list(lst: list) -> bool:
    if not lst:
        return False
    sample = lst[:5]
    for item in sample:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            if isinstance(item[0], str) and isinstance(item[1], str):
                return True
        if isinstance(item, dict):
            if (any(k in item for k in TS_KEYS) and
                    (any(k in item for k in TEXT_KEYS) or any(k in item for k in ID_KEYS))):
                return True
    return False


def _is_multicolumn_list(lst: list) -> bool:

    dicts = [x for x in lst if isinstance(x, dict)]
    if not dicts:
        return False
    kcounts = [len(d.keys()) for d in dicts[:20]]
    avgk = sum(kcounts) / len(kcounts) if kcounts else 0
    return avgk >= 3


def detect_event_log_block(path_key: str, val: Any, forced_event_paths: set) -> bool:
    if path_key in forced_event_paths:
        return True

    k = path_key.lower()
    if ("event log" in k) or ("events" in k) or k.endswith(" log") or k.endswith(" logs") or k.endswith("log") or k.endswith("logs"):
        if isinstance(val, list) and val:
            return _is_event_like_list(val)
        return isinstance(val, (list, dict))

    if isinstance(val, list) and val:
        return _is_event_like_list(val)

    return False


def detect_multicolumn_block(path_key: str, val: Any, forced_multi_paths: set) -> bool:

    if path_key in forced_multi_paths:
        return True
    if isinstance(val, list) and val:
        return _is_multicolumn_list(val)
    return False


# =========================
# Device metadata extraction
# =========================

COSEM_KEYS_LOWER = {
    "cosem logical device name",
    "cosem_logical_device_name",
    "cosem logical name",
    "logical device name",
}

METER_TYPE_KEYS_LOWER = {
    "metertype",
    "meter type",
    "meter_type",
    "meter model",
    "metertype_volta",
}

PRODUCT_KEYS_LOWER = {
    "product",
    "product name",
    "product_name",
}

def _search_first_value(obj: Any, target_keys_lower: set) -> Optional[Any]:

    if isinstance(obj, dict):
        for k, v in obj.items():
            k_lower = str(k).lower()
            if k_lower in target_keys_lower:
                return v
            found = _search_first_value(v, target_keys_lower)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for item in obj:
            found = _search_first_value(item, target_keys_lower)
            if found is not None:
                return found
    return None


def extract_cosem_meter_type_and_product(
    docs: List[Dict[str, Any]], filename: str
) -> Tuple[str, str, str]:
    cosem_name = None
    meter_type = None
    product = None

    for d in docs:
        if cosem_name is None:
            cosem_name = _search_first_value(d, COSEM_KEYS_LOWER)
        if meter_type is None:
            meter_type = _search_first_value(d, METER_TYPE_KEYS_LOWER)
        if product is None:
            product = _search_first_value(d, PRODUCT_KEYS_LOWER)

        if cosem_name is not None and meter_type is not None and product is not None:
            break

    if cosem_name is None:
        cosem_name = os.path.splitext(os.path.basename(filename))[0]
    if meter_type is None:
        meter_type = "UNKNOWN"
    if product is None:
        product = "UNKNOWN"

    return str(cosem_name), str(meter_type), str(product)


def normalize_event_log_block(block_name: str, val: Any) -> pd.DataFrame:

    rows: List[Dict[str, Any]] = []

    def add_row(ts, ev_id, desc, raw):
        ev_id2: Optional[int] = None
        if isinstance(ev_id, int):
            ev_id2 = ev_id
        elif isinstance(ev_id, str) and ev_id.isdigit():
            ev_id2 = int(ev_id)

        rows.append({
            "log_name": block_name,
            "timestamp": ts,
            "event_id": ev_id2,
            "description": desc,
            "raw": raw,
        })

    def handle_list(lst):
        for item in lst:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                ts = item[0]
                ev_text = item[1]
                ev_id, desc = split_event_text(ev_text)
                add_row(ts, ev_id, desc, ev_text)
            elif isinstance(item, dict):
                ts = None
                for k in TS_KEYS:
                    if k in item:
                        ts = item.get(k)
                        break
                ev_text = None
                for k in TEXT_KEYS:
                    if k in item:
                        ev_text = item.get(k)
                        break
                ev_id = None
                for k in ID_KEYS:
                    if k in item:
                        ev_id = item.get(k)
                        break
                if ev_id is None and ev_text:
                    ev_id, _ = split_event_text(ev_text)
                _, desc = split_event_text(ev_text)
                add_row(ts, ev_id, desc, ev_text)
            else:
                add_row(None, None, str(item), item)

    if isinstance(val, list):
        handle_list(val)
    elif isinstance(val, dict):

        for _, subv in val.items():
            if isinstance(subv, list):
                handle_list(subv)
            else:
                ev_id, desc = split_event_text(subv)
                add_row(None, ev_id, desc, subv)
    else:
        add_row(None, None, str(val), val)

    df = pd.DataFrame(rows, columns=["log_name", "timestamp", "event_id", "description", "raw"])

    if not df.empty and "timestamp" in df.columns:
        ts_parsed = pd.to_datetime(df["timestamp"], errors="coerce", dayfirst=True, utc=False)
        df["_ts_parsed"] = ts_parsed
        df.drop(columns=["_ts_parsed"], inplace=True)

    return df


def normalize_multicolumn_block(block_name: str, val: Any) -> pd.DataFrame:

    if not isinstance(val, list):
        return pd.DataFrame(columns=["block_name"])
    dicts = [x for x in val if isinstance(x, dict)]
    if not dicts:
        return pd.DataFrame(columns=["block_name"])
    df = pd.DataFrame(dicts)
    df.insert(0, "block_name", block_name)
    return df


def iter_candidate_blocks(obj: Any, base_path: str = "") -> Iterable[Tuple[str, Any]]:

    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{base_path} > {k}" if base_path else str(k)
            if isinstance(v, list):
                yield (p, v)
            elif isinstance(v, dict):
                # dict of lists = grouped table
                if any(isinstance(x, list) for x in v.values()):
                    yield (p, v)
                # walk deeper
                yield from iter_candidate_blocks(v, p)
    elif isinstance(obj, list):
        for i, it in enumerate(obj):
            p = f"{base_path} > [{i}]" if base_path else f"[{i}]"
            if isinstance(it, (dict, list)):
                yield from iter_candidate_blocks(it, p)



def load_forced_sets(summary_csv: Optional[str]) -> Tuple[set, set]:

    if not summary_csv or not os.path.isfile(summary_csv):
        return set(), set()

    df = pd.read_csv(summary_csv)
    ev, mc = set(), set()

    if "Event log blocks" in df.columns:
        for v in df["Event log blocks"].dropna().tolist():
            for k in str(v).split(","):
                k = k.strip()
                if k and k != "(none)":
                    ev.add(k)

    if "Multi-column blocks" in df.columns:
        for v in df["Multi-column blocks"].dropna().tolist():
            for k in str(v).split(","):
                k = k.strip()
                if k and k != "(none)":
                    mc.add(k)

    return ev, mc


def extract_and_save(
    json_path: str,
    summary_csv: Optional[str] = None,
    out_dir_root: Optional[str] = None,
    verbose: bool = True,
) -> str:

    docs = load_any_json_or_ndjson(json_path)
    if not docs:
        raise ValueError("No JSON documents found in the file.")

    filename = os.path.basename(json_path)
    meter_id = os.path.splitext(filename)[0]
    meter_id_safe = safe_name(meter_id)

    cosem_name, meter_type, product = extract_cosem_meter_type_and_product(docs, filename)
    base_name = f"extracted_data_{safe_name(cosem_name)}_{safe_name(meter_type)}_{safe_name(product)}"


    parent_dir = out_dir_root or "."
    out_dir = os.path.join(parent_dir, base_name)
    csv_dir = os.path.join(out_dir, "csv_files")
    toon_dir = os.path.join(out_dir, "toon_files")
    json_dir = os.path.join(out_dir, "json_files")

    os.makedirs(csv_dir, exist_ok=True)
    os.makedirs(toon_dir, exist_ok=True)
    os.makedirs(json_dir, exist_ok=True)

    forced_event, forced_multi = load_forced_sets(summary_csv)

    combined_blocks: Dict[str, Dict[str, Any]] = {}

    for doc_idx, d in enumerate(docs):
        if verbose:
            print(f"[scan] doc {doc_idx} / {len(docs) - 1}")

        for path, val in iter_candidate_blocks(d):
            is_event = detect_event_log_block(path, val, forced_event_paths=forced_event)
            is_multi = detect_multicolumn_block(path, val, forced_multi_paths=forced_multi)

            if not (is_event or is_multi):
                continue

            if path not in combined_blocks:
                combined_blocks[path] = {
                    "path": path,
                    "is_event": is_event,
                    "is_multi": is_multi,
                    "vals": [],
                    "dfs": [],
                }
            blk = combined_blocks[path]

            blk["is_event"] = blk["is_event"] or is_event
            blk["is_multi"] = blk["is_multi"] or is_multi

            try:
                if is_event:
                    df_part = normalize_event_log_block(path, val)
                else:
                    df_part = normalize_multicolumn_block(path, val)
            except Exception as e:
                if verbose:
                    print(f"[warn] normalization failed for doc={doc_idx} path='{path}': {e}")
                continue

            if df_part.empty:
                if verbose:
                    print(f"[skip] empty block for doc={doc_idx} path='{path}'")
                continue

            blk["dfs"].append(df_part)
            blk["vals"].append(val)

    for path, blk in combined_blocks.items():
        dfs = blk["dfs"]
        if not dfs:
            if verbose:
                print(f"[skip] no rows for block '{path}'")
            continue

        # Concatenate in discovery order
        df = pd.concat(dfs, ignore_index=True)

        # Drop exact duplicates but keep first occurrence (preserves order, no sorting)
        df = df.drop_duplicates(keep="first")

        safe_path = safe_name(path)
        name_base = f"{meter_id_safe}__{safe_path}"

        # ---- JSON output ----
        try:
            vals = blk["vals"]
            data_for_json = vals[0] if len(vals) == 1 else vals
            wrapped = {"block_name": path, "data": data_for_json}
            json_fname = name_base + ".json"
            json_fpath = os.path.join(json_dir, json_fname)
            with open(json_fpath, "w", encoding="utf-8") as f:
                json.dump(wrapped, f, ensure_ascii=False, indent=2)
            if verbose:
                print(f"[json] wrote: {json_fpath}")
        except Exception as e:
            if verbose:
                print(f"[warn] failed to write JSON for block='{path}': {e}")

        # ---- CSV output ----
        try:
            csv_fname = name_base + ".csv"
            csv_fpath = os.path.join(csv_dir, csv_fname)
            df.to_csv(csv_fpath, index=False, encoding="utf-8")
            if verbose:
                print(f"[csv] wrote: {csv_fpath} ({len(df)} rows)")
        except Exception as e:
            if verbose:
                print(f"[warn] failed to write CSV for block='{path}': {e}")

        # ---- TOON output ----
        try:
            records = df.to_dict(orient="records")
            toon_str = toon_encode(records)
            toon_fname = name_base + ".toon"
            toon_fpath = os.path.join(toon_dir, toon_fname)
            with open(toon_fpath, "w", encoding="utf-8") as f:
                f.write(toon_str)
            if verbose:
                print(f"[toon] wrote: {toon_fpath}")
        except Exception as e:
            if verbose:
                print(f"[warn] failed to write TOON for block='{path}': {e}")

    if verbose:
        print("\n=== Extraction complete (combined by block) ===")
        print(f"Base dir: {out_dir}")
        print(f"  CSV files : {csv_dir}")
        print(f"  TOON files: {toon_dir}")
        print(f"  JSON files: {json_dir}")

    return out_dir


# meter_json = input("meter json path: ")
# extract_and_save(json_path= meter_json)