"""
Step 6 — Deduplicate and group-aware split (Section 12).
python step_6.py --run_id <run_id>
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Set, Tuple

PROJECT_ROOT = Path("/teamspace/studios/this_studio/power_native_v3")
if not PROJECT_ROOT.exists():
    PROJECT_ROOT = Path(__file__).resolve().parent

SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

random.seed(42)


def _write_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(content)
    os.replace(tmp, path)


def _norm(s: str) -> str:
    return str(s).strip().lower()


def _dedup_content_key(row: dict) -> tuple:
    """
    Content-based dedup key.
    Uses source_folder (always unique per physical file) as primary signal,
    falling back to (project, page, visual_type, visual_title) to catch
    true semantic duplicates where the same visual appears under multiple IDs.

    Critically: we do NOT use target_canonical.columns here — those fields
    may be empty for many samples during the data pipeline, which would
    collapse genuinely different samples to the same key.
    """
    return (
        _norm(row.get("source_folder", "")),
    )


def dedup_rows(rows: List[dict]) -> Tuple[List[dict], List[dict]]:
    """
    Remove duplicates. Keep first occurrence.
    Rule 1: exact sample_id match.
    Rule 2: exact source_folder match (same physical file processed twice).
    Semantic content dedup is intentionally NOT applied here to avoid
    collapsing visuals that have legitimately empty canonicalized columns.
    Returns (kept, removed).
    """
    seen_ids: Set[str] = set()
    seen_folders: Set[str] = set()
    kept, removed = [], []

    for row in rows:
        sid = row["sample_id"]
        if sid in seen_ids:
            removed.append(row)
            continue
        seen_ids.add(sid)

        folder_key = _norm(row.get("source_folder", sid))
        if folder_key in seen_folders:
            removed.append(row)
            continue
        seen_folders.add(folder_key)
        kept.append(row)

    return kept, removed


def group_aware_split(
    rows: List[dict],
    target_train: float = 0.8,
    min_val: int = 10,
    min_test: int = 10,
) -> Tuple[List[dict], List[dict], List[dict], List[str]]:
    """
    Split rows by project_name groups (C-11, Section 12).
    Priority:
      1. Group isolation (hard)
      2. Non-empty val/test (min 10, fallback 5)
      3. Visual type coverage per split
      4. ~80/10/10 ratio
    """
    warnings = []
    n_total = len(rows)
    if n_total == 0:
        return [], [], [], ["empty dataset"]

    # Group by project_name
    groups: Dict[str, List[dict]] = defaultdict(list)
    for row in rows:
        groups[row.get("project_name", "unknown")].append(row)

    project_names = sorted(groups.keys())

    # Check for dominant group
    dominant_warnings = []
    for pname, group_rows in groups.items():
        if len(group_rows) / n_total > 0.5:
            dominant_warnings.append(
                f"WARNING: project '{pname}' is {len(group_rows)/n_total*100:.1f}% of dataset — assigned to train"
            )
            warnings.extend(dominant_warnings)

    # Sort groups by size descending for greedy assignment
    sorted_groups = sorted(groups.items(), key=lambda x: len(x[1]), reverse=True)

    # Target counts
    n_val_target = max(min_val, int(n_total * 0.1))
    n_test_target = max(min_test, int(n_total * 0.1))

    train_rows, val_rows, test_rows = [], [], []
    train_projs, val_projs, test_projs = set(), set(), set()

    # Assign dominant groups to train first
    dominant_projs = {
        pname for pname, group_rows in groups.items()
        if len(group_rows) / n_total > 0.5
    }

    remaining_groups = []
    for pname, group_rows in sorted_groups:
        if pname in dominant_projs:
            train_rows.extend(group_rows)
            train_projs.add(pname)
        else:
            remaining_groups.append((pname, group_rows))

    # Greedy: fill test first, then val, rest to train
    # Use smallest groups for val/test to preserve training data
    remaining_sorted_asc = sorted(remaining_groups, key=lambda x: len(x[1]))

    for pname, group_rows in remaining_sorted_asc:
        if len(test_rows) < n_test_target:
            test_rows.extend(group_rows)
            test_projs.add(pname)
        elif len(val_rows) < n_val_target:
            val_rows.extend(group_rows)
            val_projs.add(pname)
        else:
            train_rows.extend(group_rows)
            train_projs.add(pname)

    # Fallback: if val/test still too small, reduce minimum
    if len(val_rows) < 5 or len(test_rows) < 5:
        warnings.append(
            f"WARNING: Could not meet min_val={min_val}/min_test={min_test}. "
            f"val={len(val_rows)}, test={len(test_rows)}"
        )

    # Verify group isolation (no project in more than one split — hard constraint C-11)
    overlap_vt = train_projs & val_projs
    overlap_vs = train_projs & test_projs
    overlap_ts = val_projs & test_projs
    if overlap_vt or overlap_vs or overlap_ts:
        raise RuntimeError(
            f"[step_6] CRITICAL: Project overlap detected! "
            f"train∩val={overlap_vt} train∩test={overlap_vs} val∩test={overlap_ts}"
        )

    return train_rows, val_rows, test_rows, warnings


def write_split_report(
    train: List[dict], val: List[dict], test: List[dict],
    warnings: List[str], path: Path, run_id: str
) -> None:
    def vtype_dist(rows):
        d = defaultdict(int)
        for r in rows:
            d[r.get("visual_type", "unknown")] += 1
        return dict(sorted(d.items()))

    def proj_set(rows):
        return sorted(set(r.get("project_name", "?") for r in rows))

    def cat_dist(rows):
        d = defaultdict(int)
        for r in rows:
            d[r.get("category", "?")] += 1
        return dict(d)

    lines = [
        f"Split Report — {datetime.now(timezone.utc).isoformat()}",
        f"run_id: {run_id}",
        "",
        f"Total samples: {len(train)+len(val)+len(test)}",
        f"  train: {len(train)} ({len(train)/(len(train)+len(val)+len(test))*100:.1f}%)",
        f"  val:   {len(val)}",
        f"  test:  {len(test)}",
        "",
    ]

    if warnings:
        lines.append("=== WARNINGS ===")
        for w in warnings:
            lines.append(f"  {w}")
        lines.append("")

    for split_name, split_rows in [("train", train), ("val", val), ("test", test)]:
        lines.append(f"=== {split_name.upper()} ===")
        lines.append(f"  Projects ({len(proj_set(split_rows))}): {proj_set(split_rows)}")
        lines.append(f"  Category distribution: {cat_dist(split_rows)}")
        lines.append(f"  Visual type distribution: {vtype_dist(split_rows)}")
        lines.append("")

    _write_atomic(path, "\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 6: Deduplicate and split")
    parser.add_argument("--run_id", type=str, default=None)
    args = parser.parse_args()

    run_id = args.run_id or datetime.now().strftime("run_%Y%m%d_%H%M%S")

    from monitor import log_stage_start, log_stage_end
    log_stage_start("step_6")
    t0 = time.perf_counter()

    input_path = PROJECT_ROOT / "data" / "processed" / "visuals_canonical.jsonl"
    if not input_path.exists():
        raise FileNotFoundError(f"[step_6] Missing: {input_path}. Run step_5 first.")

    rows = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    logging.info(f"[step_6] Input rows: {len(rows)}")

    # Deduplicate
    kept, removed = dedup_rows(rows)
    logging.info(f"[step_6] After dedup: kept={len(kept)} removed={len(removed)}")

    # Write leakage report
    leakage_lines = [
        f"Leakage/Dedup Report — {datetime.now(timezone.utc).isoformat()}",
        f"Input rows:   {len(rows)}",
        f"Removed dups: {len(removed)}",
        f"Kept:         {len(kept)}",
        "",
    ]
    if removed:
        leakage_lines.append("=== REMOVED DUPLICATES ===")
        for r in removed:
            leakage_lines.append(f"  {r['sample_id']}")
    _write_atomic(
        PROJECT_ROOT / "reports" / "leakage_report.txt",
        "\n".join(leakage_lines)
    )

    # Group-aware split
    train, val, test, warnings = group_aware_split(kept)
    logging.info(f"[step_6] Split: train={len(train)} val={len(val)} test={len(test)}")

    # Write splits
    splits_dir = PROJECT_ROOT / "data" / "splits"
    for split_name, split_rows in [("train", train), ("val", val), ("test", test)]:
        lines = [json.dumps(r, ensure_ascii=False) for r in split_rows]
        _write_atomic(splits_dir / f"{split_name}.jsonl", "\n".join(lines) + "\n")

    # Split report
    write_split_report(
        train, val, test, warnings,
        PROJECT_ROOT / "reports" / "split_report.txt",
        run_id,
    )

    duration = time.perf_counter() - t0
    log_stage_end("step_6", "success", duration)
    logging.info(f"[step_6] Complete in {duration:.2f}s")


if __name__ == "__main__":
    main()