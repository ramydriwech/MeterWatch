# preprocessing_json_dumps.py
import os, re, json

# ---------- helpers ----------
def _norm_key(k: str) -> str:
    return re.sub(r"[ _\-]+", "", k).casefold()

def _find_key_fuzzy(obj, target_norm="metertype"):
    """Recursive search for key ~ target anywhere (dicts/lists)."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str) and _norm_key(k) == target_norm:
                return v
            found = _find_key_fuzzy(v, target_norm)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for it in obj:
            found = _find_key_fuzzy(it, target_norm)
            if found is not None:
                return found
    return None

def _extract_meter_type(file_path: str):
    # 1) Try full-file JSON
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            all_text = f.read().strip()
        if all_text:
            data = json.loads(all_text)
            mt = _find_key_fuzzy(data, "metertype")
            if mt is not None:
                return mt
    except json.JSONDecodeError:
        pass  # fall back to NDJSON

    # 2) NDJSON fallback
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            mt = _find_key_fuzzy(rec, "metertype")
            if mt is not None:
                return mt
    return None

def _extract_product(file_path: str):
    # 1) Try full-file JSON
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            all_text = f.read().strip()
        if all_text:
            data = json.loads(all_text)
            product = _find_key_fuzzy(data, "product")
            if product is not None:
                return str(product).strip()
    except json.JSONDecodeError:
        pass  # fall back to NDJSON

    # 2) Try NDJSON
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue

                product = _find_key_fuzzy(obj, "product")
                if product is not None:
                    return str(product).strip()
    except Exception:
        pass

    return None

def rename_file_with_meter_type(file_path):
    """Rename to MTR<number>_{MeterType}_{Product}{ext}. Handles SEL_ prefix."""
    dir_name, original_name = os.path.split(file_path)
    base_name, ext = os.path.splitext(original_name)

    base_clean = base_name[4:] if base_name.upper().startswith("SEL_") else base_name
    m = re.match(r"^(MTR\d+)", base_clean, flags=re.IGNORECASE)
    meter_serial = m.group(1).upper() if m else base_clean

    meter_type = _extract_meter_type(file_path)
    if meter_type is None:
        raise ValueError("MeterType not found anywhere in the file.")

    product = _extract_product(file_path)
    if product is None:
        raise ValueError("Product not found anywhere in the file.")

    meter_type_str = re.sub(r"[^\w.-]+", "", str(meter_type).strip())
    product_str = re.sub(r"[^\w.-]+", "", str(product).strip())

    target_base = f"{meter_serial}_{meter_type_str}_{product_str}"
    new_path = os.path.join(dir_name, f"{target_base}{ext}")

    # Avoid overwriting
    if os.path.exists(new_path):
        i = 1
        while True:
            candidate = os.path.join(dir_name, f"{target_base}.{i}{ext}")
            if not os.path.exists(candidate):
                new_path = candidate
                break
            i += 1

    os.rename(file_path, new_path)
    return new_path

# ---------- debug helper ----------
def probe(file_path):
    """Print what we detect without renaming."""
    if not os.path.exists(file_path):
        print("File not found:", file_path)
        return

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            t = f.read().strip()
        json.loads(t)
        print("Single JSON file detected.")
    except json.JSONDecodeError:
        print("NDJSON (line-delimited) file detected.")

    mt = _extract_meter_type(file_path)
    product = _extract_product(file_path)

    print("MeterType found:", repr(mt))
    print("Product found:", repr(product))