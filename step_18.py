"""
Step 18 — Final comparison report (Sections A-G).
python step_18.py --run_id <run_id>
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
from typing import Dict, List, Optional

PROJECT_ROOT = Path("/teamspace/studios/this_studio/power_native_v3")
if not PROJECT_ROOT.exists():
    PROJECT_ROOT = Path(__file__).resolve().parent

SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

PRIMARY_METRICS = [
    "valid_json_rate", "schema_match_rate", "visual_type_accuracy",
    "table_match_f1", "column_match_f1", "measure_match_accuracy",
    "role_match_f1", "filter_match_jaccard",
    "exact_match_rate", "partial_match_score",
]
FAILURE_TYPES = ["empty", "refused", "truncated", "invalid_json",
                 "schema_mismatch", "wrong_visual_type", "none"]


def _write_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(content)
    os.replace(tmp, path)


def load_agg(eval_root: Path, label: str, mode: str) -> dict:
    p = eval_root / label / mode / "aggregate_scores.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {}


def load_per_sample(eval_root: Path, label: str, mode: str) -> List[dict]:
    p = eval_root / label / mode / "per_sample_results.jsonl"
    if not p.exists():
        return []
    rows = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def find_epoch_labels(eval_root: Path) -> List[str]:
    return sorted(
        [d.name for d in eval_root.iterdir() if d.is_dir() and d.name.startswith("epoch_")],
        key=lambda x: int(x.split("_")[1]) if x.split("_")[1].isdigit() else 0,
    )


def fmt(v, digits=4):
    if v is None:
        return "N/A"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def interpret_results(base_zs, base_fs, tuned_zs, tuned_fs) -> List[str]:
    """Apply Section 15 interpretation rules."""
    lines = []
    bz = base_zs.get("partial_match_score", 0)
    bf = base_fs.get("partial_match_score", 0)
    tz = tuned_zs.get("partial_match_score", 0)
    tf = tuned_fs.get("partial_match_score", 0)

    lines.append(f"  base_zero_shot partial_match:   {fmt(bz)}")
    lines.append(f"  base_few_shot  partial_match:   {fmt(bf)}")
    lines.append(f"  tuned_zero_shot partial_match:  {fmt(tz)}")
    lines.append(f"  tuned_few_shot  partial_match:  {fmt(tf)}")
    lines.append("")

    if tz > bf:
        lines.append("  CONCLUSION [tuned_zero > base_few]: Fine-tuning SUCCEEDED. Model learned task from training data alone. Examples are now redundant. Pipeline is production-ready.")
    elif bf > tz:
        lines.append("  CONCLUSION [base_few > tuned_zero]: Fine-tuning UNDERPERFORMED. Investigate data quality, canonicalization errors, token overflow, training instability. Do NOT deploy. Fix and re-run from Step 6 or Step 12.")

    gap = tf - tz
    if gap > 0.10:
        lines.append(f"  CONCLUSION [tuned_few - tuned_zero = {gap:.4f} > 0.10]: Fine-tuning PARTIALLY succeeded. Model still benefits from examples. Consider more epochs or higher quality training data.")
    else:
        lines.append(f"  CONCLUSION [tuned_few - tuned_zero = {gap:.4f} <= 0.10]: Few-shot adds marginal gain only. Model has internalized the task format well.")

    best = max(bz, bf, tz, tf)
    if tf == best:
        lines.append("  CONCLUSION [tuned_few is best overall]: Expected outcome. Fine-tuning improved baseline; few-shot adds marginal gain.")

    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 18: Final comparison report")
    parser.add_argument("--run_id", type=str, default=None)
    parser.add_argument("--parent_mlflow_run_id", type=str, default=None)
    args = parser.parse_args()

    run_id = args.run_id or datetime.now().strftime("run_%Y%m%d_%H%M%S")

    from monitor import log_stage_start, log_stage_end
    log_stage_start("step_18")
    t0 = time.perf_counter()

    eval_root = PROJECT_ROOT / "artifacts" / run_id / "evaluation"

    base_zs = load_agg(eval_root, "base", "zero_shot")
    base_fs = load_agg(eval_root, "base", "few_shot")
    tuned_zs = load_agg(eval_root, "finetuned", "zero_shot")
    tuned_fs = load_agg(eval_root, "finetuned", "few_shot")

    epoch_labels = find_epoch_labels(eval_root)

    # ── SECTION A: Four-way metric table ──────────────────────────────────
    col_w = 12
    header = f"{'Metric':<32} {'base/zero':>{col_w}} {'base/few':>{col_w}} {'tuned/zero':>{col_w}} {'tuned/few':>{col_w}} {'Δzero':>{col_w}} {'Δfew':>{col_w}}"
    sep = "-" * len(header)
    section_a = [header, sep]
    for m in PRIMARY_METRICS:
        bz = base_zs.get(m, 0) or 0
        bf = base_fs.get(m, 0) or 0
        tz = tuned_zs.get(m, 0) or 0
        tf = tuned_fs.get(m, 0) or 0
        dz = tz - bz
        df = tf - bf
        section_a.append(
            f"{m:<32} {fmt(bz):>{col_w}} {fmt(bf):>{col_w}} "
            f"{fmt(tz):>{col_w}} {fmt(tf):>{col_w}} "
            f"{fmt(dz):>{col_w}} {fmt(df):>{col_w}}"
        )

    # ── SECTION B: Interpretation ─────────────────────────────────────────
    section_b = interpret_results(base_zs, base_fs, tuned_zs, tuned_fs)

    # ── SECTION C: Per visual type breakdown ──────────────────────────────
    def per_vtype_partial(label, mode):
        rows = load_per_sample(eval_root, label, mode)
        by_type = defaultdict(list)
        for r in rows:
            by_type[r.get("visual_type", "unknown")].append(r.get("partial_match_score", 0))
        return {vt: sum(scores)/len(scores) for vt, scores in by_type.items()}

    vt_bz = per_vtype_partial("base", "zero_shot")
    vt_bf = per_vtype_partial("base", "few_shot")
    vt_tz = per_vtype_partial("finetuned", "zero_shot")
    vt_tf = per_vtype_partial("finetuned", "few_shot")
    all_vtypes = sorted(set(list(vt_bz) + list(vt_bf) + list(vt_tz) + list(vt_tf)))

    vt_header = f"{'Visual Type':<30} {'base/zero':>10} {'base/few':>10} {'tuned/zero':>10} {'tuned/few':>10}"
    section_c = [vt_header, "-" * len(vt_header)]
    for vt in all_vtypes:
        section_c.append(
            f"{vt:<30} {fmt(vt_bz.get(vt)):>10} {fmt(vt_bf.get(vt)):>10} "
            f"{fmt(vt_tz.get(vt)):>10} {fmt(vt_tf.get(vt)):>10}"
        )

    # ── SECTION D: Per-epoch learning curves ──────────────────────────────
    section_d = [f"{'Epoch':<8} {'ZS partial':>12} {'FS partial':>12} {'ZS-FS gap':>12} {'Trend'}"]
    section_d.append("-" * 60)
    prev_gap = None
    for el in epoch_labels:
        ez = load_agg(eval_root, el, "zero_shot").get("partial_match_score", None)
        ef = load_agg(eval_root, el, "few_shot").get("partial_match_score", None)
        gap = (ef - ez) if (ez is not None and ef is not None) else None
        if gap is not None and prev_gap is not None:
            trend = "closing" if gap < prev_gap else ("stable" if abs(gap - prev_gap) < 0.01 else "widening")
        else:
            trend = "—"
        prev_gap = gap
        section_d.append(
            f"{el:<8} {fmt(ez):>12} {fmt(ef):>12} {fmt(gap):>12} {trend}"
        )
    if not epoch_labels:
        section_d.append("  (no per-epoch data available)")

    # Gap trend summary
    if len(epoch_labels) >= 2:
        last_gap = None
        first_gap = None
        for el in epoch_labels:
            ez = load_agg(eval_root, el, "zero_shot").get("partial_match_score")
            ef = load_agg(eval_root, el, "few_shot").get("partial_match_score")
            if ez is not None and ef is not None:
                g = ef - ez
                if first_gap is None:
                    first_gap = g
                last_gap = g
        if first_gap is not None and last_gap is not None:
            overall_trend = "closing" if last_gap < first_gap else ("widening" if last_gap > first_gap else "stable")
            section_d.append(f"\n  Overall few-shot gap trend across epochs: {overall_trend}")

    # ── SECTION E: Failure type comparison ───────────────────────────────
    def failure_row(agg, ft):
        frd = agg.get("failure_rate_by_type", {})
        entry = frd.get(ft, {"count": 0, "pct": 0.0})
        return f"{entry.get('count',0):>6} ({entry.get('pct',0.0):>5.1f}%)"

    ft_header = f"{'Failure Type':<20} {'base/zero':>14} {'base/few':>14} {'tuned/zero':>14} {'tuned/few':>14}"
    section_e = [ft_header, "-" * len(ft_header)]
    for ft in FAILURE_TYPES:
        section_e.append(
            f"{ft:<20} {failure_row(base_zs,ft):>14} {failure_row(base_fs,ft):>14} "
            f"{failure_row(tuned_zs,ft):>14} {failure_row(tuned_fs,ft):>14}"
        )

    # ── SECTION F: Top 10 improvements ────────────────────────────────────
    base_zs_rows = {r["sample_id"]: r for r in load_per_sample(eval_root, "base", "zero_shot")}
    tuned_zs_rows = {r["sample_id"]: r for r in load_per_sample(eval_root, "finetuned", "zero_shot")}

    improvements = []
    for sid, tr in tuned_zs_rows.items():
        br = base_zs_rows.get(sid)
        if br:
            delta = tr.get("partial_match_score", 0) - br.get("partial_match_score", 0)
            improvements.append({
                "sample_id": sid,
                "visual_type": tr.get("visual_type", ""),
                "base_partial": br.get("partial_match_score", 0),
                "tuned_partial": tr.get("partial_match_score", 0),
                "delta": delta,
            })
    improvements.sort(key=lambda x: -x["delta"])
    top10_improvements = improvements[:10]

    section_f = [f"{'sample_id':<30} {'visual_type':<20} {'base':>8} {'tuned':>8} {'delta':>8}"]
    section_f.append("-" * 80)
    for r in top10_improvements:
        section_f.append(
            f"{r['sample_id']:<30} {r['visual_type']:<20} "
            f"{fmt(r['base_partial']):>8} {fmt(r['tuned_partial']):>8} {fmt(r['delta']):>8}"
        )

    # ── SECTION G: Top 10 regressions ────────────────────────────────────
    regressions = [r for r in improvements if r["delta"] < 0]
    regressions.sort(key=lambda x: x["delta"])
    top10_regressions = regressions[:10]

    section_g = [f"{'sample_id':<30} {'visual_type':<20} {'base':>8} {'tuned':>8} {'delta':>8}"]
    section_g.append("-" * 80)
    for r in top10_regressions:
        section_g.append(
            f"{r['sample_id']:<30} {r['visual_type']:<20} "
            f"{fmt(r['base_partial']):>8} {fmt(r['tuned_partial']):>8} {fmt(r['delta']):>8}"
        )
    if not top10_regressions:
        section_g.append("  (no regressions detected)")

    # ── Assemble full report ──────────────────────────────────────────────
    from datetime import datetime, timezone
    report_lines = [
        f"=" * 80,
        f"COMPARISON REPORT — run_id: {run_id}",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        f"=" * 80,
        "",
        "SECTION A — Four-way metric table",
        "-" * 80,
        *section_a,
        "",
        "SECTION B — Interpretation (Section 15 rules)",
        "-" * 80,
        *section_b,
        "",
        "SECTION C — Per visual type breakdown (partial_match_score)",
        "-" * 80,
        *section_c,
        "",
        "SECTION D — Per-epoch learning curves",
        "-" * 80,
        *section_d,
        "",
        "SECTION E — Failure type comparison",
        "-" * 80,
        *section_e,
        "",
        "SECTION F — Top 10 best improvements (tuned_zero - base_zero)",
        "-" * 80,
        *section_f,
        "",
        "SECTION G — Top 10 regressions",
        "-" * 80,
        *section_g,
    ]

    report_txt = "\n".join(report_lines) + "\n"
    txt_path = PROJECT_ROOT / "reports" / f"comparison_report_{run_id}.txt"
    _write_atomic(txt_path, report_txt)

    # JSON report
    report_json = {
        "run_id": run_id,
        "base_zero_shot": base_zs,
        "base_few_shot": base_fs,
        "tuned_zero_shot": tuned_zs,
        "tuned_few_shot": tuned_fs,
        "deltas_zero_shot": {m: (tuned_zs.get(m,0) or 0) - (base_zs.get(m,0) or 0) for m in PRIMARY_METRICS},
        "deltas_few_shot": {m: (tuned_fs.get(m,0) or 0) - (base_fs.get(m,0) or 0) for m in PRIMARY_METRICS},
        "per_visual_type": {
            "base_zero_shot": vt_bz, "base_few_shot": vt_bf,
            "tuned_zero_shot": vt_tz, "tuned_few_shot": vt_tf,
        },
    }
    json_path = PROJECT_ROOT / "reports" / f"comparison_report_{run_id}.json"
    _write_atomic(json_path, json.dumps(report_json, indent=2, ensure_ascii=False))

    # Best improvements and failure cases JSONL
    impr_path = PROJECT_ROOT / "reports" / f"best_improvements_{run_id}.jsonl"
    _write_atomic(impr_path, "\n".join(json.dumps(r) for r in top10_improvements) + "\n")

    fail_path = PROJECT_ROOT / "reports" / f"failure_cases_{run_id}.jsonl"
    all_failures = []
    for label, mode in [("base","zero_shot"),("base","few_shot"),
                        ("finetuned","zero_shot"),("finetuned","few_shot")]:
        rows = load_per_sample(eval_root, label, mode)
        for r in rows:
            if r.get("failure_type", "none") != "none":
                r["_eval_label"] = label
                r["_eval_mode"] = mode
                all_failures.append(r)
    _write_atomic(fail_path, "\n".join(json.dumps(r, ensure_ascii=False) for r in all_failures) + "\n")

    # Log to MLflow
    try:
        import mlflow
        mlflow.set_tracking_uri(f"file://{PROJECT_ROOT / 'artifacts' / 'mlruns'}")
        mlflow.set_experiment(f"power_native_v3_{run_id}")
        parent_run_id = args.parent_mlflow_run_id
        ctx = (mlflow.start_run(run_id=parent_run_id) if parent_run_id
               else mlflow.start_run(run_name=f"pipeline_{run_id}"))
        with ctx:
            for m in PRIMARY_METRICS:
                for label, agg in [("base_zs", base_zs), ("base_fs", base_fs),
                                    ("tuned_zs", tuned_zs), ("tuned_fs", tuned_fs)]:
                    v = agg.get(m)
                    if v is not None:
                        mlflow.log_metric(f"final/{label}/{m}", v)
    except Exception as exc:
        logging.warning(f"[step_18] MLflow log failed: {exc}")

    duration = time.perf_counter() - t0
    log_stage_end("step_18", "success", duration)
    logging.info(f"[step_18] Report written to {txt_path} in {duration:.2f}s")


if __name__ == "__main__":
    main()
