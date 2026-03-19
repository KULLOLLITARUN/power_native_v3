"""
Step 2 — Scan and inventory sample folders.
python step_2.py --run_id <run_id>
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

PROJECT_ROOT = Path("/teamspace/studios/this_studio/power_native_v3")
if not PROJECT_ROOT.exists():
    PROJECT_ROOT = Path(__file__).resolve().parent

SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

DATA_ROOTS = [
    Path("/teamspace/studios/this_studio/powerBi_Visuals/core"),
    Path("/teamspace/studios/this_studio/powerBi_Visuals/custom"),
]

TARGET_FILES_PRIORITY = ["source_visuals.json", "source_ref.json", "source_summary.json"]


def _write_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(content)
    os.replace(tmp, path)


def _append_error(errors_path: Path, sample_id: str, folder: str, reason: str) -> None:
    entry = json.dumps({
        "sample_id": sample_id,
        "folder": str(folder),
        "reason": reason,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }, ensure_ascii=False)
    with open(errors_path, "a", encoding="utf-8") as f:
        f.write(entry + "\n")


def try_parse_json(path: Path):
    """Return parsed JSON or None on any failure."""
    try:
        text = path.read_text(encoding="utf-8")
        return json.loads(text)
    except Exception:
        return None


def scan_folder(folder: Path, category: str, errors_path: Path) -> dict:
    """
    Scan a single sample folder.
    Returns a row dict with usable=True/False and details.
    """
    sample_id = folder.name
    row = {
        "sample_id": sample_id,
        "folder": str(folder),
        "category": category,
        "usable": False,
        "visual_record_exists": False,
        "visual_record_valid": False,
        "target_file_found": None,
        "issues": [],
    }

    # Check visual_record.json
    vr_path = folder / "visual_record.json"
    if not vr_path.exists():
        row["issues"].append("missing_visual_record")
        _append_error(errors_path, sample_id, str(folder), "missing_visual_record")
        return row

    row["visual_record_exists"] = True
    vr = try_parse_json(vr_path)
    if vr is None:
        row["issues"].append("visual_record_parse_error")
        _append_error(errors_path, sample_id, str(folder), "visual_record_parse_error")
        return row

    if not isinstance(vr, dict) or len(vr) == 0:
        row["issues"].append("visual_record_empty_or_non_dict")
        _append_error(errors_path, sample_id, str(folder), "visual_record_empty_or_non_dict")
        return row

    row["visual_record_valid"] = True

    # Check for at least one valid target file
    target_found = False
    for tf_name in TARGET_FILES_PRIORITY:
        tf_path = folder / tf_name
        if not tf_path.exists():
            continue
        parsed = try_parse_json(tf_path)
        if parsed is None:
            continue
        # source_summary.json rejected if plain string
        if tf_name == "source_summary.json" and isinstance(parsed, str):
            _append_error(errors_path, sample_id, str(folder), "target_is_string")
            continue
        # Accept only dict or list
        if isinstance(parsed, (dict, list)):
            row["target_file_found"] = tf_name
            target_found = True
            break

    if not target_found:
        row["issues"].append("no_valid_target_file")
        _append_error(errors_path, sample_id, str(folder), "no_valid_target_file")
        return row

    row["usable"] = True
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 2: Scan and inventory sample folders")
    parser.add_argument("--run_id", type=str, default=None)
    args = parser.parse_args()

    run_id = args.run_id or datetime.now().strftime("run_%Y%m%d_%H%M%S")

    from monitor import log_stage_start, log_stage_end
    log_stage_start("step_2")
    t0 = time.perf_counter()

    errors_path = PROJECT_ROOT / "logs" / "inventory_errors.txt"
    errors_path.parent.mkdir(parents=True, exist_ok=True)
    # Don't truncate — append mode; initialize if first call
    if not errors_path.exists():
        errors_path.touch()

    inventory = []
    total_scanned = 0

    for data_root in DATA_ROOTS:
        category = data_root.name  # "core" or "custom"
        if not data_root.exists():
            logging.warning(f"[step_2] Data root not found: {data_root}")
            continue

        # Recursively find all directories containing visual_record.json
        for folder in sorted(data_root.rglob("*")):
            if not folder.is_dir():
                continue
            if not (folder / "visual_record.json").exists():
                continue
            total_scanned += 1
            row = scan_folder(folder, category, errors_path)
            inventory.append(row)

    usable = [r for r in inventory if r["usable"]]
    unusable = [r for r in inventory if not r["usable"]]

    logging.info(
        f"[step_2] Scanned={total_scanned} usable={len(usable)} "
        f"unusable={len(unusable)}"
    )

    # Write reports/dataset_inventory.json
    inv_json_path = PROJECT_ROOT / "reports" / "dataset_inventory.json"
    _write_atomic(inv_json_path, json.dumps(inventory, indent=2, ensure_ascii=False))

    # Write reports/dataset_inventory.txt (human-readable)
    lines = [
        f"Dataset Inventory — {datetime.now(timezone.utc).isoformat()}",
        f"run_id: {run_id}",
        f"",
        f"Total folders scanned: {total_scanned}",
        f"Usable samples:        {len(usable)}",
        f"Unusable samples:      {len(unusable)}",
        f"",
        "=== USABLE SAMPLES ===",
    ]
    for r in usable:
        lines.append(f"  {r['sample_id']} | {r['category']} | target={r['target_file_found']}")

    if unusable:
        lines.append("")
        lines.append("=== UNUSABLE SAMPLES ===")
        for r in unusable:
            lines.append(f"  {r['sample_id']} | {r['category']} | issues={r['issues']}")

    inv_txt_path = PROJECT_ROOT / "reports" / "dataset_inventory.txt"
    _write_atomic(inv_txt_path, "\n".join(lines) + "\n")

    duration = time.perf_counter() - t0
    log_stage_end("step_2", "success", duration)
    logging.info(f"[step_2] Complete in {duration:.2f}s. Usable={len(usable)}")


if __name__ == "__main__":
    main()
