"""
Step 1 — Create project structure and all core modules.
Writes all source files and calls setup_monitoring() for data pipeline phase.
python step_1.py --run_id <run_id>
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# Resolve project root (works both on Lightning AI and locally)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path("/teamspace/studios/this_studio/power_native_v3")
if not PROJECT_ROOT.exists():
    PROJECT_ROOT = Path(__file__).resolve().parent
    logging.warning(f"[step_1] Lightning path not found; using {PROJECT_ROOT}")

# Ensure src/ is on sys.path so subsequent scripts can import
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def create_directories(root: Path) -> None:
    """Create all required project subdirectories."""
    dirs = [
        root / "configs",
        root / "data" / "processed",
        root / "data" / "splits",
        root / "data" / "prompt_banks",
        root / "logs",
        root / "artifacts",
        root / "reports",
        root / "src" / "prompts",
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
    logging.info(f"[step_1] Directories created under {root}")


def verify_core_files(root: Path) -> None:
    """Verify all required source files exist."""
    required = [
        root / "src" / "schema.py",
        root / "src" / "monitor.py",
        root / "src" / "scorer.py",
        root / "src" / "eval_runner.py",
        root / "src" / "epoch_eval_callback.py",
        root / "src" / "prompts" / "system.txt",
        root / "src" / "prompts" / "visual_gen_zero_shot.txt",
        root / "src" / "prompts" / "few_shot_examples.txt",
        root / "src" / "prompts" / "visual_gen_few_shot.txt",
        root / "src" / "prompts" / "prompt_builder.py",
        root / "configs" / "smoke_qlora.yaml",
        root / "configs" / "full_qlora.yaml",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"[step_1] Missing required files:\n" + "\n".join(f"  {m}" for m in missing)
        )
    logging.info(f"[step_1] All {len(required)} core files verified.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 1: Project structure and core modules")
    parser.add_argument("--run_id", type=str, default=None)
    args = parser.parse_args()

    run_id = args.run_id or datetime.now().strftime("run_%Y%m%d_%H%M%S")
    logging.info(f"[step_1] run_id={run_id}")

    t0 = time.perf_counter()

    # 1. Create directories
    create_directories(PROJECT_ROOT)

    # 2. Verify all core files exist (they should be shipped alongside this script)
    verify_core_files(PROJECT_ROOT)

    # 3. Call setup_monitoring() for the data pipeline phase (C-15, R-12)
    from monitor import setup_monitoring, log_stage_start, log_stage_end

    setup_monitoring(
        run_id=run_id,
        logs_dir=PROJECT_ROOT / "logs",
        artifacts_dir=PROJECT_ROOT / "artifacts",
        base_dir=PROJECT_ROOT,
    )

    log_stage_start("step_1")

    duration = time.perf_counter() - t0
    log_stage_end("step_1", "success", duration)
    logging.info(f"[step_1] Complete in {duration:.2f}s. run_id={run_id}")
    print(run_id)  # Emit run_id for run_pipeline.py to capture


if __name__ == "__main__":
    main()
