"""
run_pipeline.py — Execute all 20 steps in order with one shared run_id.
Any step failure halts with step name + error (C-20, R-08).
python run_pipeline.py [--run_id <run_id>]
"""
from __future__ import annotations

import argparse
import importlib
import logging
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path("/teamspace/studios/this_studio/power_native_v3")
if not PROJECT_ROOT.exists():
    PROJECT_ROOT = Path(__file__).resolve().parent

SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)

STEPS = [
    "step_1",
    "step_2",
    "step_3",
    "step_4",
    "step_5",
    "step_6",
    "step_7",
    "step_8",
    "step_9",
    "step_10",
    "step_11",
    "step_12",
    "step_13",
    "step_14",
    "step_15",
    "step_16",
    "step_17",
    "step_18",
    "step_19",
    "step_20",
]


def run_step(module_name: str, run_id: str, parent_mlflow_run_id: str = None) -> None:
    """Import and run a step module's main() function with the shared run_id."""
    # Add project root to path for step imports
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    mod = importlib.import_module(module_name)
    # Patch sys.argv so each step's argparse sees --run_id
    original_argv = sys.argv[:]
    sys.argv = [f"{module_name}.py", "--run_id", run_id]
    if parent_mlflow_run_id:
        sys.argv += ["--parent_mlflow_run_id", parent_mlflow_run_id]
    try:
        mod.main()
    finally:
        sys.argv = original_argv


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full QLoRA pipeline (all 20 steps)")
    parser.add_argument("--run_id", type=str, default=None,
                        help="Unique run ID. Auto-generated if not provided.")
    parser.add_argument("--start_step", type=int, default=1,
                        help="Start from this step number (1-20). Default: 1")
    parser.add_argument("--end_step", type=int, default=20,
                        help="Stop after this step number (1-20). Default: 20")
    args = parser.parse_args()

    # C-16: generate run_id from datetime if not provided
    run_id = args.run_id or datetime.now().strftime("run_%Y%m%d_%H%M%S")
    logging.info(f"[pipeline] Starting pipeline. run_id={run_id}")
    logging.info(f"[pipeline] Steps: {args.start_step}–{args.end_step}")

    # Set up MLflow parent run.
    # Key design: start the run WITHOUT a context manager so it stays open
    # across all 20 steps. Each step reads MLFLOW_TRACKING_URI from the
    # environment so they all write to the same store.
    parent_mlflow_run_id = None
    mlruns_uri = f"file://{PROJECT_ROOT / 'artifacts' / 'mlruns'}"
    os.environ["MLFLOW_TRACKING_URI"] = mlruns_uri

    try:
        import mlflow
        mlflow.set_tracking_uri(mlruns_uri)
        mlflow.set_experiment(f"power_native_v3_{run_id}")
        parent_run = mlflow.start_run(run_name=f"pipeline_{run_id}")
        parent_mlflow_run_id = parent_run.info.run_id
        logging.info(f"[pipeline] MLflow parent run opened: {parent_mlflow_run_id}")
    except Exception as exc:
        logging.warning(f"[pipeline] MLflow parent run setup failed (non-fatal): {exc}")

    pipeline_start = time.perf_counter()
    results = {}

    steps_to_run = STEPS[args.start_step - 1 : args.end_step]

    for step_name in steps_to_run:
        step_num = int(step_name.split("_")[1])
        logging.info(f"\n{'='*60}")
        logging.info(f"[pipeline] Starting {step_name} (step {step_num}/20)")
        logging.info(f"{'='*60}")
        t0 = time.perf_counter()

        try:
            run_step(step_name, run_id, parent_mlflow_run_id)
            duration = time.perf_counter() - t0
            results[step_name] = {"status": "SUCCESS", "duration_s": round(duration, 2)}
            logging.info(f"[pipeline] {step_name} SUCCESS in {duration:.2f}s")
        except Exception as exc:
            duration = time.perf_counter() - t0
            results[step_name] = {
                "status": "FAILED",
                "error": str(exc),
                "duration_s": round(duration, 2),
            }
            tb = traceback.format_exc()
            logging.error(
                f"\n{'!'*60}\n"
                f"[pipeline] STEP FAILED: {step_name}\n"
                f"Error: {exc}\n"
                f"Traceback:\n{tb}"
                f"{'!'*60}"
            )
            # C-20: any step failure halts with clear message
            _write_pipeline_summary(run_id, results, failed_at=step_name)
            if parent_mlflow_run_id:
                try:
                    import mlflow
                    with mlflow.start_run(run_id=parent_mlflow_run_id):
                        mlflow.log_param("pipeline_status", f"FAILED at {step_name}")
                        mlflow.log_param("failed_step", step_name)
                except Exception:
                    pass
                try:
                    mlflow.end_run("FAILED")
                except Exception:
                    pass
            sys.exit(1)

    total_time = time.perf_counter() - pipeline_start
    logging.info(
        f"\n{'='*60}\n"
        f"[pipeline] ALL STEPS COMPLETE. run_id={run_id} "
        f"total_time={total_time:.2f}s\n"
        f"{'='*60}"
    )

    _write_pipeline_summary(run_id, results, failed_at=None)

    if parent_mlflow_run_id:
        try:
            import mlflow
            with mlflow.start_run(run_id=parent_mlflow_run_id):
                mlflow.log_param("pipeline_status", "SUCCESS")
                mlflow.log_metric("total_pipeline_time_seconds", total_time)
        except Exception as exc:
            logging.warning(f"[pipeline] MLflow final log failed: {exc}")
        try:
            mlflow.end_run("FINISHED")
        except Exception:
            pass


def _write_pipeline_summary(run_id: str, results: dict, failed_at: str = None) -> None:
    """Write pipeline execution summary."""
    import os
    summary_lines = [
        f"Pipeline Summary — {datetime.now(timezone.utc).isoformat()}",
        f"run_id: {run_id}",
        f"status: {'FAILED at ' + failed_at if failed_at else 'SUCCESS'}",
        "",
        "Step Results:",
    ]
    for step, info in results.items():
        status = info["status"]
        dur = info["duration_s"]
        err = info.get("error", "")
        summary_lines.append(f"  {step}: {status} ({dur}s){' — ' + err if err else ''}")

    summary_path = PROJECT_ROOT / "reports" / f"pipeline_summary_{run_id}.txt"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(summary_path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines) + "\n")
    os.replace(tmp, summary_path)
    logging.info(f"[pipeline] Summary written to {summary_path}")


if __name__ == "__main__":
    main()