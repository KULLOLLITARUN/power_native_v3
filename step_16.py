"""
Step 16 — Fine-tuned model benchmark.
python step_16.py --run_id <run_id>
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

PROJECT_ROOT = Path("/teamspace/studios/this_studio/power_native_v3")
if not PROJECT_ROOT.exists():
    PROJECT_ROOT = Path(__file__).resolve().parent

SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def load_aggregate(result_dir: Path) -> dict:
    """Load aggregate_scores.json from an eval dir."""
    p = result_dir / "aggregate_scores.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {}


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 16: Fine-tuned model benchmark")
    parser.add_argument("--run_id", type=str, default=None)
    parser.add_argument("--parent_mlflow_run_id", type=str, default=None)
    args = parser.parse_args()

    run_id = args.run_id or datetime.now().strftime("run_%Y%m%d_%H%M%S")

    from monitor import log_stage_start, log_stage_end
    log_stage_start("step_16")
    t0 = time.perf_counter()

    from eval_runner import run_eval, verify_prompt_bank_checksum
    from prompts.prompt_builder import PromptMode

    full_bank = PROJECT_ROOT / "data" / "prompt_banks" / "full_test_prompts.jsonl"
    checksums_path = PROJECT_ROOT / "data" / "prompt_banks" / "checksums.txt"
    final_ckpt = PROJECT_ROOT / "artifacts" / run_id / "checkpoints" / "final"

    # C-14: verify checksums FIRST before any model load
    verify_prompt_bank_checksum(full_bank)
    logging.info("[step_16] Prompt bank checksum verified.")

    if not final_ckpt.exists():
        raise FileNotFoundError(f"[step_16] Final checkpoint not found: {final_ckpt}. Run step_14/15 first.")

    # MLflow child run
    mlflow_child_run_id = None
    try:
        import mlflow
        mlflow.set_tracking_uri(f"file://{PROJECT_ROOT / 'artifacts' / 'mlruns'}")
        mlflow.set_experiment(f"power_native_v3_{run_id}")
        parent_run_id = args.parent_mlflow_run_id
        ctx = (mlflow.start_run(run_id=parent_run_id) if parent_run_id
               else mlflow.start_run(run_name=f"pipeline_{run_id}"))
        with ctx:
            with mlflow.start_run(run_name="finetuned_benchmark", nested=True) as child:
                mlflow_child_run_id = child.info.run_id
    except Exception as exc:
        logging.warning(f"[step_16] MLflow setup failed: {exc}")

    # Section 2.4: load fine-tuned model via exact adapter path (C-10)
    from unsloth import FastLanguageModel
    logging.info(f"[step_16] Loading fine-tuned model from {final_ckpt}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(final_ckpt),
        max_seq_length=2048,
        dtype=torch.bfloat16,
        load_in_4bit=True,
    )
    FastLanguageModel.for_inference(model)  # C-06
    logging.info("[step_16] Fine-tuned model loaded for inference.")

    finetuned_eval_dir = PROJECT_ROOT / "artifacts" / run_id / "evaluation" / "finetuned"

    # Run zero-shot eval
    logging.info("[step_16] Running zero-shot eval (fine-tuned)...")
    zs_results = run_eval(
        model=model,
        tokenizer=tokenizer,
        prompt_bank_path=full_bank,
        output_dir=finetuned_eval_dir,
        run_id=run_id,
        mode=PromptMode.ZERO_SHOT,
        eval_label="finetuned",
        mlflow_run_id=mlflow_child_run_id,
    )

    # Run few-shot eval
    logging.info("[step_16] Running few-shot eval (fine-tuned)...")
    fs_results = run_eval(
        model=model,
        tokenizer=tokenizer,
        prompt_bank_path=full_bank,
        output_dir=finetuned_eval_dir,
        run_id=run_id,
        mode=PromptMode.FEW_SHOT,
        eval_label="finetuned",
        mlflow_run_id=mlflow_child_run_id,
    )

    # Compute delta vs base
    base_eval_dir = PROJECT_ROOT / "artifacts" / run_id / "evaluation" / "base"
    base_zs = load_aggregate(base_eval_dir / "zero_shot")
    base_fs = load_aggregate(base_eval_dir / "few_shot")

    primary_metrics = [
        "valid_json_rate", "schema_match_rate", "visual_type_accuracy",
        "table_match_f1", "column_match_f1", "measure_match_accuracy",
        "exact_match_rate", "partial_match_score",
    ]

    try:
        import mlflow
        if mlflow_child_run_id:
            with mlflow.start_run(run_id=mlflow_child_run_id):
                for metric in primary_metrics:
                    # delta zero_shot
                    if metric in zs_results and metric in base_zs:
                        delta_zs = zs_results[metric] - base_zs[metric]
                        mlflow.log_metric(f"delta/zero_shot/{metric}", delta_zs)
                    # delta few_shot
                    if metric in fs_results and metric in base_fs:
                        delta_fs = fs_results[metric] - base_fs[metric]
                        mlflow.log_metric(f"delta/few_shot/{metric}", delta_fs)
    except Exception as exc:
        logging.warning(f"[step_16] MLflow delta log failed: {exc}")

    logging.info(
        f"[step_16] Fine-tuned benchmark complete. "
        f"ZS partial={zs_results.get('partial_match_score',0):.4f} "
        f"FS partial={fs_results.get('partial_match_score',0):.4f}"
    )

    duration = time.perf_counter() - t0
    log_stage_end("step_16", "success", duration)


if __name__ == "__main__":
    main()
