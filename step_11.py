"""
Step 11 — Monitoring verification.
python step_11.py --run_id <run_id>
"""
from __future__ import annotations

import argparse
import json
import logging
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

REQUIRED_SYSINFO_FIELDS = [
    "gpu_name", "vram_total_gb", "cpu_count", "ram_total_gb",
    "python_version", "torch_version", "unsloth_version", "trl_version",
    "peft_version", "transformers_version", "run_id", "started_at",
    "git_commit", "tokenizer_name", "tokenizer_revision", "requirements_file",
]


def _append_to_stage_log(run_id: str, message: str) -> None:
    stage_log = PROJECT_ROOT / "logs" / f"pipeline_run_{run_id}.txt"
    ts = datetime.now(timezone.utc).isoformat()
    try:
        with open(stage_log, "a", encoding="utf-8") as f:
            f.write(f"{ts} | monitoring_verification | {message}\n")
    except Exception:
        pass


def check_system_info(run_id: str) -> tuple[bool, str]:
    sysinfo_path = PROJECT_ROOT / "logs" / f"system_info_{run_id}.json"
    if not sysinfo_path.exists():
        return False, f"system_info_{run_id}.json not found"
    try:
        data = json.loads(sysinfo_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"system_info parse error: {exc}"

    missing = [f for f in REQUIRED_SYSINFO_FIELDS if f not in data]
    if missing:
        return False, f"Missing fields in system_info: {missing}"

    if "tokenizer_name" not in data or "tokenizer_revision" not in data:
        return False, "tokenizer_name or tokenizer_revision missing (C-27)"

    if "git_commit" not in data:
        return False, "git_commit field missing (C-24)"

    return True, "OK"


def check_gpu_csv(run_id: str) -> tuple[bool, str]:
    csv_path = PROJECT_ROOT / "logs" / f"gpu_usage_{run_id}.csv"
    if not csv_path.exists():
        return False, f"gpu_usage_{run_id}.csv not found"
    lines = csv_path.read_text(encoding="utf-8").strip().splitlines()
    if len(lines) < 2:  # header + at least one data row
        return False, "gpu_usage CSV has no data rows (only header or empty)"
    return True, "OK"


def check_environment_txt(run_id: str) -> tuple[bool, str]:
    env_path = PROJECT_ROOT / "artifacts" / run_id / "environment.txt"
    if not env_path.exists():
        return False, f"environment.txt not found at {env_path}"
    content = env_path.read_text(encoding="utf-8").strip()
    if not content:
        return False, "environment.txt is empty"
    return True, "OK"


def check_requirements_txt() -> tuple[bool, str]:
    req_path = PROJECT_ROOT / "requirements.txt"
    if not req_path.exists():
        return False, "requirements.txt not found at project root"
    content = req_path.read_text(encoding="utf-8")
    if "==" not in content:
        return False, "requirements.txt does not contain == pins (C-28)"
    return True, "OK"


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 11: Monitoring verification")
    parser.add_argument("--run_id", type=str, default=None)
    args = parser.parse_args()

    run_id = args.run_id or datetime.now().strftime("run_%Y%m%d_%H%M%S")

    from monitor import log_stage_start, log_stage_end
    log_stage_start("step_11")
    t0 = time.perf_counter()

    checks = [
        ("system_info_fields_C27", check_system_info(run_id)),
        ("gpu_csv_has_data", check_gpu_csv(run_id)),
        ("environment_txt_exists_C23", check_environment_txt(run_id)),
        ("requirements_txt_pinned_C28", check_requirements_txt()),
    ]

    all_passed = True
    result_lines = []
    for check_name, (passed, reason) in checks:
        status = "PASS" if passed else "FAIL"
        result_lines.append(f"{status}: {check_name} — {reason}")
        if not passed:
            all_passed = False
            logging.warning(f"[step_11] {status}: {check_name} — {reason}")
        else:
            logging.info(f"[step_11] {status}: {check_name}")

    overall = "PASSED" if all_passed else "FAILED"
    summary = f"monitoring_verification: {overall}"
    if not all_passed:
        summary += " | " + "; ".join(r for r in result_lines if r.startswith("FAIL"))

    # Append to pipeline run log (non-halting per spec)
    _append_to_stage_log(run_id, summary)

    if not all_passed:
        logging.warning(
            f"[step_11] Monitoring verification FAILED — pipeline continues (C-02 pattern). "
            f"Details: {result_lines}"
        )
    else:
        logging.info("[step_11] Monitoring verification PASSED.")

    duration = time.perf_counter() - t0
    log_stage_end("step_11", overall.lower(), duration)


if __name__ == "__main__":
    main()
