"""
Step 10 — Base model benchmark (no adapter).
python step_10.py --run_id <run_id>
"""
from __future__ import annotations

import argparse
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 10: Base model benchmark")
    parser.add_argument("--run_id", type=str, default=None)
    parser.add_argument("--parent_mlflow_run_id", type=str, default=None)
    args = parser.parse_args()

    run_id = args.run_id or datetime.now().strftime("run_%Y%m%d_%H%M%S")

    # C-15: setup_monitoring() FIRST, before any model load
    from monitor import setup_monitoring, log_stage_start, log_stage_end
    setup_monitoring(
        run_id=run_id,
        logs_dir=PROJECT_ROOT / "logs",
        artifacts_dir=PROJECT_ROOT / "artifacts",
        base_dir=PROJECT_ROOT,
    )
    log_stage_start("step_10")
    t0 = time.perf_counter()

    from eval_runner import run_eval
    from prompts.prompt_builder import PromptMode

    full_bank = PROJECT_ROOT / "data" / "prompt_banks" / "full_test_prompts.jsonl"
    if not full_bank.exists():
        raise FileNotFoundError(f"[step_10] Missing full bank: {full_bank}. Run step_9 first.")

    # Set up MLflow parent + child run
    mlflow_child_run_id = None
    try:
        import mlflow
        mlflow.set_tracking_uri(f"file://{PROJECT_ROOT / 'artifacts' / 'mlruns'}")
        mlflow.set_experiment(f"power_native_v3_{run_id}")

        parent_run_id = args.parent_mlflow_run_id
        if parent_run_id:
            with mlflow.start_run(run_id=parent_run_id):
                with mlflow.start_run(run_name="base_benchmark", nested=True) as child_run:
                    mlflow_child_run_id = child_run.info.run_id
        else:
            with mlflow.start_run(run_name=f"pipeline_{run_id}") as parent_run:
                with mlflow.start_run(run_name="base_benchmark", nested=True) as child_run:
                    mlflow_child_run_id = child_run.info.run_id
    except Exception as exc:
        logging.warning(f"[step_10] MLflow setup failed: {exc}")

    # Section 2.4: load base model — NO adapter
    from unsloth import FastLanguageModel
    logging.info("[step_10] Loading base model (no adapter)...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name="Qwen/Qwen2.5-Coder-7B-Instruct",
        max_seq_length=2048,
        dtype=torch.bfloat16,
        load_in_4bit=True,
    )
    # C-06: for_inference before any generation
    FastLanguageModel.for_inference(model)
    logging.info("[step_10] Base model loaded and set for inference.")

    base_eval_dir = PROJECT_ROOT / "artifacts" / run_id / "evaluation" / "base"

    # Run zero-shot eval
    logging.info("[step_10] Running zero-shot eval...")
    zs_results = run_eval(
        model=model,
        tokenizer=tokenizer,
        prompt_bank_path=full_bank,
        output_dir=base_eval_dir,
        run_id=run_id,
        mode=PromptMode.ZERO_SHOT,
        eval_label="base",
        mlflow_run_id=mlflow_child_run_id,
    )

    # Run few-shot eval
    logging.info("[step_10] Running few-shot eval...")
    fs_results = run_eval(
        model=model,
        tokenizer=tokenizer,
        prompt_bank_path=full_bank,
        output_dir=base_eval_dir,
        run_id=run_id,
        mode=PromptMode.FEW_SHOT,
        eval_label="base",
        mlflow_run_id=mlflow_child_run_id,
    )

    logging.info(
        f"[step_10] Base benchmark complete. "
        f"ZS partial={zs_results.get('partial_match_score', 0):.4f} "
        f"FS partial={fs_results.get('partial_match_score', 0):.4f}"
    )

    duration = time.perf_counter() - t0
    log_stage_end("step_10", "success", duration)


if __name__ == "__main__":
    main()
