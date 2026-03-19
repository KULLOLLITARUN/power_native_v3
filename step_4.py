"""
Step 4 — Attach targets to input master JSONL.
Priority: source_visuals.json → source_ref.json → source_summary.json
python step_4.py --run_id <run_id>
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

TARGET_PRIORITY = ["source_visuals.json", "source_ref.json", "source_summary.json"]


def _write_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(content)
    os.replace(tmp, path)


def _append_error(errors_path: Path, sample_id: str, folder: str, reason: str) -> None:
    entry = json.dumps({
        "sample_id": sample_id,
        "folder": folder,
        "reason": reason,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }, ensure_ascii=False)
    with open(errors_path, "a", encoding="utf-8") as f:
        f.write(entry + "\n")


def find_target(folder: Path, sample_id: str, errors_path: Path):
    """
    Find the highest-priority valid target file.
    Returns (target_file_name, parsed_content) or (None, None).
    """
    for tf_name in TARGET_PRIORITY:
        tf_path = folder / tf_name
        if not tf_path.exists():
            continue
        try:
            parsed = json.loads(tf_path.read_text(encoding="utf-8"))
        except Exception:
            continue

        # source_summary.json rejected if it parses as plain string
        if tf_name == "source_summary.json" and isinstance(parsed, str):
            _append_error(errors_path, sample_id, str(folder), "target_is_string")
            continue

        if isinstance(parsed, (dict, list)):
            return tf_name, parsed

    return None, None


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 4: Attach targets")
    parser.add_argument("--run_id", type=str, default=None)
    args = parser.parse_args()

    run_id = args.run_id or datetime.now().strftime("run_%Y%m%d_%H%M%S")

    from monitor import log_stage_start, log_stage_end
    log_stage_start("step_4")
    t0 = time.perf_counter()

    input_path = PROJECT_ROOT / "data" / "processed" / "visuals_input_master.jsonl"
    if not input_path.exists():
        raise FileNotFoundError(f"[step_4] Missing: {input_path}. Run step_3 first.")

    errors_path = PROJECT_ROOT / "logs" / "inventory_errors.txt"

    rows = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    output_rows = []
    attached = 0
    skipped = 0

    for row in rows:
        folder = Path(row["source_folder"])
        sample_id = row["sample_id"]

        tf_name, target_raw = find_target(folder, sample_id, errors_path)
        if tf_name is None:
            _append_error(errors_path, sample_id, str(folder), "no_valid_target_after_priority_check")
            skipped += 1
            continue

        out_row = dict(row)
        out_row["target_file_used"] = tf_name
        out_row["target_raw"] = target_raw
        output_rows.append(out_row)
        attached += 1

    out_path = PROJECT_ROOT / "data" / "processed" / "visuals_supervised_master.jsonl"
    lines = [json.dumps(r, ensure_ascii=False) for r in output_rows]
    _write_atomic(out_path, "\n".join(lines) + "\n")

    duration = time.perf_counter() - t0
    log_stage_end("step_4", "success", duration)
    logging.info(
        f"[step_4] attached={attached} skipped={skipped} "
        f"→ {out_path} in {duration:.2f}s"
    )


if __name__ == "__main__":
    main()
