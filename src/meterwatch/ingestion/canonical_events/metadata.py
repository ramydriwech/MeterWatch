from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional


COSEM_KEYS = {
    'cosem logical device name',
    'cosem_logical_device_name',
    'cosem logical name',
    'logical device name',
}
METER_TYPE_KEYS = {
    'metertype',
    'meter type',
    'meter_type',
    'meter model',
    'metertype_volta',
}
PRODUCT_KEYS = {'product', 'product name', 'product_name'}
SNAPSHOT_TS_KEYS = ('@timestamp', 'snapshot_timestamp', 'ingestion_timestamp')


def _search_first_value(obj: Any, target_keys: set[str]) -> Optional[Any]:
    if isinstance(obj, dict):
        for key, value in obj.items():
            if str(key).strip().lower() in target_keys:
                return value
            nested = _search_first_value(value, target_keys)
            if nested is not None:
                return nested
    elif isinstance(obj, list):
        for item in obj:
            nested = _search_first_value(item, target_keys)
            if nested is not None:
                return nested
    return None


def extract_snapshot_timestamp(doc: dict[str, Any]) -> Optional[str]:
    for key in SNAPSHOT_TS_KEYS:
        value = doc.get(key)
        if value not in (None, ''):
            return str(value).strip()
    return None


@dataclass
class MetadataAccumulator:
    raw_file: str
    meter_id: Optional[str] = None
    meter_type: Optional[str] = None
    product: Optional[str] = None
    warnings: list[str] = field(default_factory=list)

    def observe(self, doc: dict[str, Any]) -> None:
        values = {
            'meter_id': _search_first_value(doc, COSEM_KEYS),
            'meter_type': _search_first_value(doc, METER_TYPE_KEYS),
            'product': _search_first_value(doc, PRODUCT_KEYS),
        }
        for field_name, value in values.items():
            if value in (None, ''):
                continue
            text = str(value).strip()
            current = getattr(self, field_name)
            if current is None:
                setattr(self, field_name, text)
            elif current != text:
                warning = (
                    f'Conflicting {field_name}: kept {current!r}, observed {text!r}.'
                )
                if warning not in self.warnings:
                    self.warnings.append(warning)

    def finalized(self) -> tuple[str, str, str]:
        fallback_id = Path(self.raw_file).stem
        return (
            self.meter_id or fallback_id,
            self.meter_type or 'UNKNOWN',
            self.product or 'UNKNOWN',
        )
