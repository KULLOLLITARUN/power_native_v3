"""
Step 19 — Error review and structured findings report.
python step_19.py --run_id <run_id>
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path("/teamspace/studios/this_studio/power_native_v3")
if not PROJECT_ROOT.exists():
    PROJECT_ROOT = Path(__file__).resolve().parent

SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

VALID_CATEGORIES = {
    "malformed_target", "schema_mismatch", "token_overflow",
    "prompt_weakness", "custom_visual_difficulty",
    "repeated_failure_pattern", "few_shot_regression",
    "epoch_plateau", "zero_shot_gap",
}


def _write_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(content)
    os.replace(tmp, path)


def load_jsonl(path: Path) -> list:
    if not path.exists():
        return []
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    return rows


def count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for line in open(path, encoding="utf-8") if line.strip())


def load_per_sample_failures(eval_root: Path) -> list:
    failures = []
    for results_file in sorted(eval_root.rglob("failed_cases.jsonl")):
        mode_dir = results_file.parent
        label_dir = mode_dir.parent
        rows = load_jsonl(results_file)
        for r in rows:
            r["_label"] = label_dir.name
            r["_mode"] = mode_dir.name
        failures.extend(rows)
    return failures


def load_agg(eval_root: Path, label: str, mode: str) -> dict:
    p = eval_root / label / mode / "aggregate_scores.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {}


def find_epoch_labels(eval_root: Path):
    if not eval_root.exists():
        return []
    return sorted(
        [d.name for d in eval_root.iterdir() if d.is_dir() and d.name.startswith("epoch_")],
        key=lambda x: int(x.split("_")[1]) if x.split("_")[1].isdigit() else 0,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 19: Error review")
    parser.add_argument("--run_id", type=str, default=None)
    args = parser.parse_args()

    run_id = args.run_id or datetime.now().strftime("run_%Y%m%d_%H%M%S")

    from datetime import datetime, timezone
    from monitor import log_stage_start, log_stage_end
    log_stage_start("step_19")
    t0 = time.perf_counter()

    eval_root = PROJECT_ROOT / "artifacts" / run_id / "evaluation"
    findings = []

    # ── Canonicalization errors ───────────────────────────────────────────
    canon_errors = load_jsonl(PROJECT_ROOT / "logs" / "canonicalization_errors.txt")
    n_canon = len(canon_errors)
    if n_canon > 0:
        findings.append({
            "category": "malformed_target",
            "description": f"{n_canon} samples failed canonicalization. Common causes: missing visualType, unparseable queryFields structure, or non-dict target_raw.",
            "impact": f"{n_canon} samples",
            "recommendation": "Review logs/canonicalization_errors.txt. Add more robust field extraction in step_5.py canonicalize() for edge-case visual types.",
        })

    # ── Inventory errors ──────────────────────────────────────────────────
    inv_errors = load_jsonl(PROJECT_ROOT / "logs" / "inventory_errors.txt")
    n_inv = len(inv_errors)
    if n_inv > 0:
        findings.append({
            "category": "malformed_target",
            "description": f"{n_inv} inventory error entries. Top reasons: {_top_reasons(inv_errors, 3)}",
            "impact": f"{n_inv} samples excluded from dataset",
            "recommendation": "Inspect logs/inventory_errors.txt. Ensure data pipeline generates complete visual_record.json and at least one valid target file per sample.",
        })

    # ── Token overflow ────────────────────────────────────────────────────
    overflow = load_jsonl(PROJECT_ROOT / "data" / "processed" / "excluded_token_overflow.jsonl")
    n_overflow = len(overflow)
    if n_overflow > 0:
        by_vtype = defaultdict(int)
        for r in overflow:
            by_vtype[r.get("visual_type", "unknown")] += 1
        top3_vtypes = sorted(by_vtype.items(), key=lambda x: -x[1])[:3]
        top3_str = ", ".join(f"{vt}({cnt})" for vt, cnt in top3_vtypes)
        findings.append({
            "category": "token_overflow",
            "description": f"{n_overflow} samples excluded due to token overflow (>{2048} tokens). Top 3 visual types by overflow count: {top3_str}.",
            "impact": f"{n_overflow} samples excluded",
            "recommendation": "Reduce FEW_SHOT_METADATA_TOKEN_LIMIT or ZERO_SHOT_METADATA_TOKEN_LIMIT in prompt_builder.py. Consider truncating formatSettings/style fields first before queryFields.",
        })

    # ── Schema mismatch failures in eval ─────────────────────────────────
    all_failures = load_per_sample_failures(eval_root)
    schema_mismatch = [f for f in all_failures if f.get("failure_type") == "schema_mismatch"]
    if schema_mismatch:
        n_sm = len(schema_mismatch)
        findings.append({
            "category": "schema_mismatch",
            "description": f"{n_sm} schema_mismatch failures across all eval runs. Model is generating valid JSON but missing required keys or null visual_type.",
            "impact": f"{n_sm} failed predictions",
            "recommendation": "Strengthen system prompt. Add more examples in few_shot_examples.txt showing required key structure. Ensure training targets always have all 8 required keys.",
        })

    # ── Repeated failure patterns by visual type ──────────────────────────
    fail_by_vtype = defaultdict(int)
    for f in all_failures:
        if f.get("failure_type") not in ("none",):
            fail_by_vtype[f.get("visual_type", "unknown")] += 1
    worst_vtypes = sorted(fail_by_vtype.items(), key=lambda x: -x[1])[:3]
    if worst_vtypes:
        worst_str = ", ".join(f"{vt}({cnt})" for vt, cnt in worst_vtypes)
        findings.append({
            "category": "repeated_failure_pattern",
            "description": f"Highest failure counts by visual type: {worst_str}",
            "impact": f"Top 3 problematic visual types collectively account for {sum(c for _, c in worst_vtypes)} failures",
            "recommendation": "Add targeted training examples for the worst-performing visual types. Check canonicalization logic for these types specifically.",
        })

    # ── Few-shot regression detection ────────────────────────────────────
    base_zs = load_agg(eval_root, "base", "zero_shot")
    base_fs = load_agg(eval_root, "base", "few_shot")
    tuned_zs = load_agg(eval_root, "finetuned", "zero_shot")
    tuned_fs = load_agg(eval_root, "finetuned", "few_shot")

    tz = tuned_zs.get("partial_match_score", 0) or 0
    tf = tuned_fs.get("partial_match_score", 0) or 0
    bf = base_fs.get("partial_match_score", 0) or 0
    bz = base_zs.get("partial_match_score", 0) or 0

    if bf > tz:
        findings.append({
            "category": "zero_shot_gap",
            "description": f"base_few ({bf:.4f}) > tuned_zero ({tz:.4f}). Fine-tuning underperformed in-context learning.",
            "impact": f"Model should not be deployed as-is. Gap = {bf-tz:.4f}",
            "recommendation": "Investigate training data quality and canonicalization accuracy. Re-run from Step 6 with improved target extraction. Check for train/test contamination.",
        })

    if tf - tz > 0.10:
        findings.append({
            "category": "few_shot_regression",
            "description": f"tuned_few ({tf:.4f}) - tuned_zero ({tz:.4f}) = {tf-tz:.4f} > 0.10. Model still heavily relies on examples.",
            "impact": f"Production use requires examples in every request (adds latency and tokens)",
            "recommendation": "Train for more epochs or increase training data diversity. Verify training examples include all visual types uniformly.",
        })

    # ── Epoch plateau detection ───────────────────────────────────────────
    epoch_labels = find_epoch_labels(eval_root)
    if len(epoch_labels) >= 2:
        epoch_scores = []
        for el in epoch_labels:
            ez = load_agg(eval_root, el, "zero_shot").get("partial_match_score")
            if ez is not None:
                epoch_scores.append(ez)
        if len(epoch_scores) >= 2:
            last_delta = epoch_scores[-1] - epoch_scores[-2]
            if abs(last_delta) < 0.005:
                findings.append({
                    "category": "epoch_plateau",
                    "description": f"Training plateaued between last two epochs: delta={last_delta:.4f}. Epoch scores: {epoch_scores}",
                    "impact": "Further training likely to provide diminishing returns",
                    "recommendation": "Consider reducing learning rate, increasing data diversity, or stopping at current checkpoint.",
                })

    # ── Custom visual difficulty ──────────────────────────────────────────
    custom_failures = [f for f in all_failures
                       if f.get("_label") == "finetuned" and f.get("_mode") == "zero_shot"
                       and f.get("failure_type") not in ("none",)]
    # This requires category info - approximate by checking for known custom types
    custom_vtypes = {"chicletSlicer", "decompositionTree", "kpiVisual", "infographic"}
    custom_hard = [f for f in custom_failures if f.get("visual_type", "") in custom_vtypes]
    if custom_hard:
        findings.append({
            "category": "custom_visual_difficulty",
            "description": f"{len(custom_hard)} failures on custom/complex visual types: {set(f.get('visual_type') for f in custom_hard)}",
            "impact": f"{len(custom_hard)} failures in fine-tuned zero_shot eval",
            "recommendation": "Add more training examples for custom visual types. Verify customVisualGuid handling in canonicalization.",
        })

    # ── Assemble report ───────────────────────────────────────────────────
    from datetime import datetime, timezone
    report_lines = [
        f"Error Review Report — {datetime.now(timezone.utc).isoformat()}",
        f"run_id: {run_id}",
        f"Total findings: {len(findings)}",
        "=" * 80,
        "",
    ]

    for i, f in enumerate(findings, 1):
        report_lines += [
            f"[FINDING] {f['category']}: {f['description']}",
            f"[IMPACT] {f['impact']}",
            f"[RECOMMENDATION] {f['recommendation']}",
            "",
        ]

    if not findings:
        report_lines.append("[FINDING] No significant error patterns detected in this run.")

    report_path = PROJECT_ROOT / "reports" / f"error_review_{run_id}.txt"
    _write_atomic(report_path, "\n".join(report_lines) + "\n")

    duration = time.perf_counter() - t0
    log_stage_end("step_19", "success", duration)
    logging.info(f"[step_19] {len(findings)} findings written to {report_path} in {duration:.2f}s")


def _top_reasons(errors: list, n: int) -> str:
    counts = defaultdict(int)
    for e in errors:
        counts[e.get("reason", "unknown")] += 1
    top = sorted(counts.items(), key=lambda x: -x[1])[:n]
    return ", ".join(f"{r}({c})" for r, c in top)


if __name__ == "__main__":
    main()
