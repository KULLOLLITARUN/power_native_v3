"""
Step 5 — Canonicalize targets to CanonicalVisual schema.
python step_5.py --run_id <run_id>
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path("/teamspace/studios/this_studio/power_native_v3")
if not PROJECT_ROOT.exists():
    PROJECT_ROOT = Path(__file__).resolve().parent

SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def _write_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(content)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Canonicalization logic
# ---------------------------------------------------------------------------

def _dedup_ordered(items: List[str]) -> List[str]:
    """Deduplicate list preserving first-seen order."""
    seen = set()
    out = []
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def _extract_from_query_fields(target_raw: Any) -> dict:
    """
    Extract structured fields from queryFields array (most common format).
    Returns partial canonical dict.
    """
    # Handle both dict and list targets
    if isinstance(target_raw, list):
        # list of query fields directly
        qf = target_raw
        raw_dict = {}
    elif isinstance(target_raw, dict):
        raw_dict = target_raw
        qf = raw_dict.get("queryFields", []) or []
        # Also check alternative keys
        if not qf:
            qf = raw_dict.get("fields", []) or []
        if not qf:
            qf = raw_dict.get("dataFields", []) or []
    else:
        return {}

    tables = []
    columns = []
    measures = []
    roles: Dict[str, List[str]] = {}

    for field in qf:
        if not isinstance(field, dict):
            continue

        table = field.get("table", "") or ""
        role = field.get("role", "") or ""
        is_measure = "measure" in field or ("expression" in field and "column" not in field)

        if is_measure:
            mname = field.get("measure") or field.get("name") or ""
            expr = field.get("expression", None)
            if mname:
                measures.append({"name": mname, "expression": expr})
                if table and table not in tables:
                    tables.append(table)
                if role:
                    ref = f"{table}.{mname}" if table else mname
                    roles.setdefault(role, [])
                    if ref not in roles[role]:
                        roles[role].append(ref)
        else:
            col_name = field.get("column") or field.get("name") or ""
            if col_name and table:
                columns.append({"table": table, "name": col_name, "role": role})
                if table not in tables:
                    tables.append(table)
                if role:
                    ref = f"{table}.{col_name}"
                    roles.setdefault(role, [])
                    if ref not in roles[role]:
                        roles[role].append(ref)
            elif table and table not in tables:
                tables.append(table)

    return {
        "tables": _dedup_ordered(tables),
        "columns": columns,
        "measures": measures,
        "roles": roles,
    }


def _extract_filters(raw_filters: Any) -> List[dict]:
    """Extract and normalize filters list."""
    if not isinstance(raw_filters, list):
        return []
    result = []
    for f in raw_filters:
        if not isinstance(f, dict):
            continue
        field = f.get("field", "") or ""
        ftype = f.get("type", "") or ""
        # values: use direct values list, or extract from conditions
        values = f.get("values", [])
        if not values and "conditions" in f:
            conditions = f.get("conditions", [])
            values = [c.get("value") for c in conditions if isinstance(c, dict) and "value" in c]
        if isinstance(values, list):
            result.append({"field": field, "type": ftype, "values": values})
    return result


def _extract_style(raw: dict) -> dict:
    """Extract style/formatting info from raw dict."""
    style = {}
    # Common style key patterns
    for key in ["formatSettings", "slicerSettings", "style", "formatting"]:
        val = raw.get(key)
        if isinstance(val, dict):
            style.update(val)
    # Also preserve slicerSettings separately merged
    slicer = raw.get("slicerSettings")
    if isinstance(slicer, dict):
        # Map slicerSettings.style → slicerStyle to avoid key collision
        if "style" in slicer:
            style["slicerStyle"] = slicer["style"]
        for k, v in slicer.items():
            if k != "style":
                style[k] = v
    return style


def canonicalize(sample_id: str, visual_record: dict, target_raw: Any) -> dict:
    """
    Map target_raw to CanonicalVisual dict.
    For any unextractable field, use correct empty value. Never omit keys.
    """
    # Attempt to determine visual_type from multiple sources
    visual_type = ""
    if isinstance(target_raw, dict):
        visual_type = (
            target_raw.get("visual_type")
            or target_raw.get("visualType")
            or target_raw.get("type")
            or ""
        )
    if not visual_type:
        visual_type = (
            visual_record.get("visualType")
            or visual_record.get("visual_type")
            or "unknown"
        )

    # title
    title = ""
    if isinstance(target_raw, dict):
        title = target_raw.get("title", "") or ""
    if not title:
        title = visual_record.get("title", "") or ""

    # Extract structured fields
    extracted = _extract_from_query_fields(target_raw)
    tables = extracted.get("tables", [])
    columns = extracted.get("columns", [])
    measures = extracted.get("measures", [])
    roles = extracted.get("roles", {})

    # If target_raw is already in canonical format, prefer its values
    if isinstance(target_raw, dict):
        if "tables" in target_raw and isinstance(target_raw["tables"], list):
            tables = _dedup_ordered(target_raw["tables"])
        if "columns" in target_raw and isinstance(target_raw["columns"], list):
            columns = target_raw["columns"]
        if "measures" in target_raw and isinstance(target_raw["measures"], list):
            measures = target_raw["measures"]
        if "roles" in target_raw and isinstance(target_raw["roles"], dict):
            roles = target_raw["roles"]

    # Filters
    filters_raw = []
    if isinstance(target_raw, dict):
        filters_raw = target_raw.get("filters", []) or visual_record.get("filters", [])
    else:
        filters_raw = visual_record.get("filters", [])
    filters = _extract_filters(filters_raw)

    # Style (diagnostic only, C-26)
    if isinstance(target_raw, dict) and "style" in target_raw:
        style = target_raw["style"] if isinstance(target_raw["style"], dict) else {}
    else:
        style = _extract_style(visual_record) if isinstance(visual_record, dict) else {}

    return {
        "visual_type": str(visual_type),
        "title": str(title),
        "tables": [str(t) for t in tables],
        "columns": [
            {"table": str(c.get("table", "")), "name": str(c.get("name", "")), "role": str(c.get("role", ""))}
            for c in columns if isinstance(c, dict)
        ],
        "measures": [
            {"name": str(m.get("name", "")), "expression": m.get("expression")}
            for m in measures if isinstance(m, dict)
        ],
        "roles": {str(k): [str(v) for v in vs] for k, vs in roles.items() if isinstance(vs, list)},
        "filters": filters,
        "style": style if isinstance(style, dict) else {},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 5: Canonicalize targets")
    parser.add_argument("--run_id", type=str, default=None)
    args = parser.parse_args()

    run_id = args.run_id or datetime.now().strftime("run_%Y%m%d_%H%M%S")

    from monitor import log_stage_start, log_stage_end
    from schema import CanonicalVisual

    log_stage_start("step_5")
    t0 = time.perf_counter()

    input_path = PROJECT_ROOT / "data" / "processed" / "visuals_supervised_master.jsonl"
    if not input_path.exists():
        raise FileNotFoundError(f"[step_5] Missing: {input_path}. Run step_4 first.")

    canon_errors_path = PROJECT_ROOT / "logs" / "canonicalization_errors.txt"
    canon_errors_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    output_rows = []
    success_count = 0
    fail_count = 0

    for row in rows:
        sample_id = row["sample_id"]
        visual_record = row.get("visual_record", {})
        target_raw = row.get("target_raw", {})

        try:
            canonical_dict = canonicalize(sample_id, visual_record, target_raw)
            # Validate against schema
            CanonicalVisual.model_validate(canonical_dict)
            out_row = dict(row)
            out_row["target_canonical"] = canonical_dict
            output_rows.append(out_row)
            success_count += 1
        except Exception as exc:
            fail_count += 1
            err_entry = json.dumps({
                "sample_id": sample_id,
                "error": str(exc),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }, ensure_ascii=False)
            with open(canon_errors_path, "a", encoding="utf-8") as ef:
                ef.write(err_entry + "\n")
            logging.warning(f"[step_5] Canonicalization failed for {sample_id}: {exc}")
            # Still include with best-effort empty values
            try:
                fallback = {
                    "visual_type": str(visual_record.get("visualType", "unknown")),
                    "title": str(visual_record.get("title", "")),
                    "tables": [], "columns": [], "measures": [],
                    "roles": {}, "filters": [], "style": {},
                }
                CanonicalVisual.model_validate(fallback)
                out_row = dict(row)
                out_row["target_canonical"] = fallback
                out_row["_canonicalization_fallback"] = True
                output_rows.append(out_row)
            except Exception:
                pass  # truly unrecoverable — skip

    out_path = PROJECT_ROOT / "data" / "processed" / "visuals_canonical.jsonl"
    lines = [json.dumps(r, ensure_ascii=False) for r in output_rows]
    _write_atomic(out_path, "\n".join(lines) + "\n")

    # Summary report
    summary_lines = [
        f"Canonicalization Summary — {datetime.now(timezone.utc).isoformat()}",
        f"run_id: {run_id}",
        f"Total input rows:    {len(rows)}",
        f"Success:             {success_count}",
        f"Failed (fallback):   {fail_count}",
        f"Output rows:         {len(output_rows)}",
    ]
    summary_path = PROJECT_ROOT / "reports" / "canonicalization_summary.txt"
    _write_atomic(summary_path, "\n".join(summary_lines) + "\n")

    duration = time.perf_counter() - t0
    log_stage_end("step_5", "success", duration)
    logging.info(
        f"[step_5] success={success_count} failed={fail_count} "
        f"output={len(output_rows)} in {duration:.2f}s"
    )


if __name__ == "__main__":
    main()
