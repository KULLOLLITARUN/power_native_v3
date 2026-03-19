"""
Step 7 — Freeze prompt files by computing and writing SHA256 checksums.
python step_7.py --run_id <run_id>
"""
from __future__ import annotations

import argparse
import hashlib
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

PROMPT_FILES = [
    "system.txt",
    "visual_gen_zero_shot.txt",
    "few_shot_examples.txt",
    "visual_gen_few_shot.txt",
    "prompt_builder.py",
]


def _sha256_file(path: Path) -> str:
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 7: Freeze prompt files")
    parser.add_argument("--run_id", type=str, default=None)
    args = parser.parse_args()

    run_id = args.run_id or datetime.now().strftime("run_%Y%m%d_%H%M%S")

    from monitor import log_stage_start, log_stage_end
    log_stage_start("step_7")
    t0 = time.perf_counter()

    prompts_dir = PROJECT_ROOT / "src" / "prompts"
    checksums_path = prompts_dir / "prompt_checksums.txt"

    lines = [
        f"# Prompt file checksums — frozen at {datetime.now(timezone.utc).isoformat()}",
        f"# run_id: {run_id}",
        f"# These files are FROZEN. Do not modify after Step 7.",
        "",
    ]

    for fname in PROMPT_FILES:
        fpath = prompts_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(
                f"[step_7] Required prompt file missing: {fpath}\n"
                f"Ensure step_1.py wrote all prompt files."
            )
        checksum = _sha256_file(fpath)
        lines.append(f"{fname}  {checksum}")
        logging.info(f"[step_7] {fname}: {checksum}")

    _write_atomic(checksums_path, "\n".join(lines) + "\n")

    duration = time.perf_counter() - t0
    log_stage_end("step_7", "success", duration)
    logging.info(
        f"[step_7] Frozen {len(PROMPT_FILES)} prompt files → "
        f"{checksums_path} in {duration:.2f}s"
    )


if __name__ == "__main__":
    main()
