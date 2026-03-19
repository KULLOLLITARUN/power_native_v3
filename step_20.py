"""
Step 20 — Freeze workflow: write freeze_manifest_<run_id>.json.
python step_20.py --run_id <run_id>
"""
from __future__ import annotations

import argparse
import hashlib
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

MANIFEST_FILES = [
    "src/prompts/system.txt",
    "src/prompts/visual_gen_zero_shot.txt",
    "src/prompts/visual_gen_few_shot.txt",
    "src/prompts/few_shot_examples.txt",
    "src/prompts/prompt_builder.py",
    "src/schema.py",
    "src/scorer.py",
    "src/eval_runner.py",
    "data/prompt_banks/checksums.txt",
    "configs/smoke_qlora.yaml",
    "configs/full_qlora.yaml",
    "requirements.txt",
]


def _sha256_file(path: Path) -> str:
    if not path.exists():
        return "FILE_NOT_FOUND"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 20: Freeze workflow")
    parser.add_argument("--run_id", type=str, default=None)
    parser.add_argument("--parent_mlflow_run_id", type=str, default=None)
    args = parser.parse_args()

    run_id = args.run_id or datetime.now().strftime("run_%Y%m%d_%H%M%S")

    from monitor import log_stage_start, log_stage_end
    log_stage_start("step_20")
    t0 = time.perf_counter()

    eval_root = PROJECT_ROOT / "artifacts" / run_id / "evaluation"

    # Load final metrics
    base_zs = load_agg(eval_root, "base", "zero_shot")
    base_fs = load_agg(eval_root, "base", "few_shot")
    tuned_zs = load_agg(eval_root, "finetuned", "zero_shot")
    tuned_fs = load_agg(eval_root, "finetuned", "few_shot")

    # Load system_info for tokenizer fields (C-27)
    sysinfo_path = PROJECT_ROOT / "logs" / f"system_info_{run_id}.json"
    tokenizer_name = "Qwen/Qwen2.5-Coder-7B-Instruct"
    tokenizer_revision = "unknown"
    git_commit = "unknown"
    if sysinfo_path.exists():
        try:
            si = json.loads(sysinfo_path.read_text(encoding="utf-8"))
            tokenizer_name = si.get("tokenizer_name", tokenizer_name)
            tokenizer_revision = si.get("tokenizer_revision", tokenizer_revision)
            git_commit = si.get("git_commit", git_commit)
        except Exception:
            pass

    # Compute file checksums
    file_checksums = {}
    for rel_path in MANIFEST_FILES:
        full_path = PROJECT_ROOT / rel_path
        checksum = _sha256_file(full_path)
        file_checksums[rel_path] = checksum
        if checksum == "FILE_NOT_FOUND":
            logging.warning(f"[step_20] File not found for checksum: {rel_path}")
        else:
            logging.info(f"[step_20] {rel_path}: {checksum}")

    manifest = {
        "run_id": run_id,
        "frozen_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit,
        "environment_file": f"artifacts/{run_id}/environment.txt",
        "tokenizer": {
            "name": tokenizer_name,
            "revision": tokenizer_revision,
        },
        "file_checksums": file_checksums,
        "final_metrics": {
            "base_zero_shot": base_zs,
            "base_few_shot": base_fs,
            "tuned_zero_shot": tuned_zs,
            "tuned_few_shot": tuned_fs,
        },
        "note": (
            "All future experiments must change exactly one variable at a time. "
            "Re-run from Step 10 if prompts change. "
            "Re-run from Step 6 if data changes. "
            "Re-run from Step 12 if training config changes. "
            "Re-run from Step 1 if library versions change."
        ),
    }

    manifest_path = PROJECT_ROOT / "reports" / f"freeze_manifest_{run_id}.json"
    _write_atomic(manifest_path, json.dumps(manifest, indent=2, ensure_ascii=False))
    logging.info(f"[step_20] Manifest written to {manifest_path}")

    # Log to MLflow parent run
    try:
        import mlflow
        mlflow.set_tracking_uri(f"file://{PROJECT_ROOT / 'artifacts' / 'mlruns'}")
        mlflow.set_experiment(f"power_native_v3_{run_id}")
        parent_run_id = args.parent_mlflow_run_id
        ctx = (mlflow.start_run(run_id=parent_run_id) if parent_run_id
               else mlflow.start_run(run_name=f"pipeline_{run_id}"))
        with ctx:
            mlflow.log_param("freeze_manifest_path", str(manifest_path))
            mlflow.log_artifact(str(manifest_path))
            # Log final metrics
            for label, agg in [("base_zs", base_zs), ("base_fs", base_fs),
                                ("tuned_zs", tuned_zs), ("tuned_fs", tuned_fs)]:
                for m in ["partial_match_score", "exact_match_rate", "valid_json_rate"]:
                    v = agg.get(m)
                    if v is not None:
                        mlflow.log_metric(f"final/{label}/{m}", v)
    except Exception as exc:
        logging.warning(f"[step_20] MLflow log failed: {exc}")

    duration = time.perf_counter() - t0
    log_stage_end("step_20", "success", duration)
    logging.info(f"[step_20] Pipeline freeze complete in {duration:.2f}s")
    logging.info(
        f"[step_20] Final metrics summary:\n"
        f"  base_zero  partial={base_zs.get('partial_match_score',0):.4f}\n"
        f"  base_few   partial={base_fs.get('partial_match_score',0):.4f}\n"
        f"  tuned_zero partial={tuned_zs.get('partial_match_score',0):.4f}\n"
        f"  tuned_few  partial={tuned_fs.get('partial_match_score',0):.4f}"
    )


if __name__ == "__main__":
    main()
