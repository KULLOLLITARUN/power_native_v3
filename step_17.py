"""
Step 17 — Score all evaluation outputs using scorer.py score_file().
python step_17.py --run_id <run_id>
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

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


def find_result_dirs(eval_root: Path):
    """
    Find all per_sample_results.jsonl files under eval_root.
    Returns list of (label, mode, results_path).
    """
    found = []
    if not eval_root.exists():
        return found

    for results_file in sorted(eval_root.rglob("per_sample_results.jsonl")):
        mode_dir = results_file.parent      # zero_shot / few_shot
        label_dir = mode_dir.parent         # base / finetuned / epoch_N
        label = label_dir.name
        mode = mode_dir.name
        found.append((label, mode, results_file))

    return found


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 17: Score all outputs")
    parser.add_argument("--run_id", type=str, default=None)
    args = parser.parse_args()

    run_id = args.run_id or datetime.now().strftime("run_%Y%m%d_%H%M%S")

    from monitor import log_stage_start, log_stage_end
    from scorer import score_file

    log_stage_start("step_17")
    t0 = time.perf_counter()

    eval_root = PROJECT_ROOT / "artifacts" / run_id / "evaluation"
    result_dirs = find_result_dirs(eval_root)

    if not result_dirs:
        logging.warning(f"[step_17] No per_sample_results.jsonl files found under {eval_root}")

    scored_count = 0
    all_scores = {}

    for label, mode, results_path in result_dirs:
        logging.info(f"[step_17] Scoring: {label}/{mode} — {results_path}")
        try:
            agg = score_file(results_path)
            # Write aggregate_scores.json atomically to same directory
            agg_path = results_path.parent / "aggregate_scores.json"
            _write_atomic(agg_path, json.dumps(agg, indent=2, ensure_ascii=False))
            all_scores[f"{label}/{mode}"] = agg
            scored_count += 1
            logging.info(
                f"[step_17] {label}/{mode}: "
                f"partial={agg.get('partial_match_score',0):.4f} "
                f"exact={agg.get('exact_match_rate',0):.4f} "
                f"valid_json={agg.get('valid_json_rate',0):.4f}"
            )
        except Exception as exc:
            logging.error(f"[step_17] score_file failed for {results_path}: {exc}")

    # Write summary
    summary_path = eval_root / "scoring_summary.json"
    _write_atomic(summary_path, json.dumps(all_scores, indent=2, ensure_ascii=False))

    duration = time.perf_counter() - t0
    log_stage_end("step_17", "success", duration)
    logging.info(f"[step_17] Scored {scored_count} result sets in {duration:.2f}s")


if __name__ == "__main__":
    main()
