"""
Step 3 — Build input master JSONL.
python step_3.py --run_id <run_id>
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

DATA_ROOTS = {
    "core": Path("/teamspace/studios/this_studio/powerBi_Visuals/core"),
    "custom": Path("/teamspace/studios/this_studio/powerBi_Visuals/custom"),
}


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


def extract_visual_type(vr: dict, folder: Path) -> str:
    """
    Extract visual_type: visual_record["visualType"] → folder name → "unknown".
    """
    vt = vr.get("visualType")
    if vt and isinstance(vt, str) and vt.strip():
        return vt.strip()
    # Fallback to folder name
    name = folder.name.strip()
    if name:
        return name
    return "unknown"


def extract_project_page(folder: Path, data_root: Path) -> tuple[str, str]:
    """
    Derive project_name and page_name from folder hierarchy.
    Structure assumed: <data_root>/<project_name>/<page_name>/<visual_folder>
    or simpler; take what we can.
    """
    try:
        rel = folder.relative_to(data_root)
        parts = rel.parts
        if len(parts) >= 3:
            # <project>/<page>/<visual>
            return parts[0], parts[1]
        elif len(parts) == 2:
            return parts[0], "default_page"
        elif len(parts) == 1:
            return parts[0], "default_page"
        else:
            return "unknown_project", "unknown_page"
    except ValueError:
        return "unknown_project", "unknown_page"


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 3: Build input master JSONL")
    parser.add_argument("--run_id", type=str, default=None)
    args = parser.parse_args()

    run_id = args.run_id or datetime.now().strftime("run_%Y%m%d_%H%M%S")

    from monitor import log_stage_start, log_stage_end
    log_stage_start("step_3")
    t0 = time.perf_counter()

    # Load usable samples from inventory
    inv_path = PROJECT_ROOT / "reports" / "dataset_inventory.json"
    if not inv_path.exists():
        raise FileNotFoundError(f"[step_3] Missing inventory: {inv_path}. Run step_2 first.")

    with open(inv_path, "r", encoding="utf-8") as f:
        inventory = json.load(f)

    usable = [r for r in inventory if r.get("usable")]
    logging.info(f"[step_3] Processing {len(usable)} usable samples")

    errors_path = PROJECT_ROOT / "logs" / "inventory_errors.txt"

    output_rows = []
    for row in usable:
        folder = Path(row["folder"])
        category = row["category"]
        sample_id = row["sample_id"]

        # Load visual_record
        vr_path = folder / "visual_record.json"
        try:
            vr = json.loads(vr_path.read_text(encoding="utf-8"))
        except Exception as exc:
            _append_error(errors_path, sample_id, str(folder), f"vr_reload_error: {exc}")
            continue

        # Determine data root for this category
        data_root = DATA_ROOTS.get(category, folder.parent.parent)

        # Extract fields
        visual_type = extract_visual_type(vr, folder)
        project_name, page_name = extract_project_page(folder, data_root)
        visual_title = vr.get("title", "") or ""

        output_rows.append({
            "sample_id": sample_id,
            "category": category,
            "visual_type": visual_type,
            "project_name": project_name,
            "page_name": page_name,
            "visual_title": visual_title,
            "source_folder": str(folder),
            "visual_record": vr,
        })

    # Write atomically
    out_path = PROJECT_ROOT / "data" / "processed" / "visuals_input_master.jsonl"
    lines = [json.dumps(r, ensure_ascii=False) for r in output_rows]
    _write_atomic(out_path, "\n".join(lines) + "\n")

    duration = time.perf_counter() - t0
    log_stage_end("step_3", "success", duration)
    logging.info(f"[step_3] Written {len(output_rows)} rows → {out_path} in {duration:.2f}s")


if __name__ == "__main__":
    main()
