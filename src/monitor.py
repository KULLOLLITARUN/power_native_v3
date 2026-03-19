"""
src/monitor.py — Setup monitoring, GPU polling, stage logging (Section 13).
Must be implemented in Step 1 and imported by all subsequent steps.
setup_monitoring() must be called as the first action in Steps 10, 12, 14.
"""
from __future__ import annotations

import importlib.metadata
import json
import logging
import multiprocessing
import os
import platform
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Module-level state
# ---------------------------------------------------------------------------
_polling_thread: Optional[threading.Thread] = None
_polling_stop_event = threading.Event()
_run_id: Optional[str] = None
_logs_dir: Optional[Path] = None
_artifacts_dir: Optional[Path] = None
_base_dir: Optional[Path] = None
_stage_log_path: Optional[Path] = None
_gpu_csv_path: Optional[Path] = None
_gpu_polling_active = False

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _get_git_commit() -> str:
    """Return current git HEAD hash or 'git_unavailable'."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return "git_unavailable"


def _get_gpu_info() -> dict:
    """Return GPU name and VRAM total in GB, or safe defaults on failure."""
    try:
        import torch
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            vram_bytes = torch.cuda.get_device_properties(0).total_memory
            return {"gpu_name": name, "vram_total_gb": round(vram_bytes / (1024 ** 3), 2)}
    except Exception:
        pass
    return {"gpu_name": "unknown", "vram_total_gb": 0.0}


def _poll_gpu(stop_event: threading.Event, csv_path: Path, interval: int = 10) -> None:
    """
    Poll nvidia-smi every `interval` seconds and APPEND rows to csv_path.

    Fix: write the header once then append each new data row directly to the
    real CSV file.  The previous implementation wrote to a .tmp and called
    os.replace() on every poll, which replaced the whole file with only the
    newest row and destroyed all historical data.
    """
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    # Write header once if the file does not yet exist
    if not csv_path.exists():
        try:
            with open(csv_path, "w", encoding="utf-8") as f:
                f.write(
                    "timestamp,gpu_util_pct,vram_used_mb,"
                    "vram_total_mb,temp_celsius,power_watts\n"
                )
        except Exception as exc:
            logging.error(f"[monitor] Could not write GPU CSV header: {exc}")

    while not stop_event.is_set():
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=timestamp,utilization.gpu,memory.used,"
                    "memory.total,temperature.gpu,power.draw",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True, text=True, timeout=15,
            )
            if result.returncode == 0:
                data_line = result.stdout.strip()
                if data_line:
                    # Append directly — no tmp/replace needed for append-only data
                    with open(csv_path, "a", encoding="utf-8") as f:
                        f.write(data_line + "\n")
        except Exception as exc:
            logging.error(f"[monitor] GPU poll error: {exc}")
        stop_event.wait(timeout=interval)


def _write_atomic(path: Path, content: str) -> None:
    """Write content to path atomically via .tmp (C-22)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(content)
    os.replace(tmp, path)


def _append_stage_log(entry: str) -> None:
    """Append a timestamped line to the pipeline stage log."""
    if _stage_log_path is None:
        return
    try:
        with open(_stage_log_path, "a", encoding="utf-8") as f:
            f.write(entry + "\n")
    except Exception as exc:
        logging.warning(f"[monitor] Could not write stage log: {exc}")


def _ver(pkg: str) -> str:
    try:
        return importlib.metadata.version(pkg)
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def setup_monitoring(
    run_id: str,
    logs_dir: Path,
    artifacts_dir: Path,
    base_dir: Optional[Path] = None,
) -> None:
    """
    Initialise monitoring for a pipeline run.
    Must be called as the first action in Steps 10, 12, and 14.
    Also called at end of Step 1 for the data pipeline phase.

    Args:
        run_id:       unique run identifier
        logs_dir:     path to logs/ directory
        artifacts_dir: path to artifacts/ directory
        base_dir:     project root where requirements.txt is written
    """
    global _run_id, _logs_dir, _artifacts_dir, _base_dir, _stage_log_path
    global _gpu_csv_path, _polling_thread, _gpu_polling_active

    _run_id = run_id
    _logs_dir = Path(logs_dir)
    _artifacts_dir = Path(artifacts_dir)
    _base_dir = Path(base_dir) if base_dir else Path("/teamspace/studios/this_studio/power_native_v3")

    _logs_dir.mkdir(parents=True, exist_ok=True)
    _artifacts_dir.mkdir(parents=True, exist_ok=True)
    (_artifacts_dir / run_id).mkdir(parents=True, exist_ok=True)

    _stage_log_path = _logs_dir / f"pipeline_run_{run_id}.txt"
    _gpu_csv_path = _logs_dir / f"gpu_usage_{run_id}.csv"

    # ── git commit (C-24) ────────────────────────────────────────────────
    git_commit = _get_git_commit()

    # ── pip freeze → environment.txt (C-23) ──────────────────────────────
    env_txt_path = _artifacts_dir / run_id / "environment.txt"
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "freeze"],
            capture_output=True, text=True, timeout=60,
        )
        env_content = result.stdout if result.returncode == 0 else f"# pip freeze failed: {result.stderr}"
    except Exception as exc:
        env_content = f"# pip freeze error: {exc}"
    _write_atomic(env_txt_path, env_content)

    # ── requirements.txt with pinned == versions (C-28) ──────────────────
    req_packages = [
        "unsloth", "transformers", "trl", "peft", "torch",
        "bitsandbytes", "accelerate", "datasets",
        "tokenizers", "mlflow", "pydantic",
    ]
    req_lines = []
    for pkg in req_packages:
        try:
            version = importlib.metadata.version(pkg)
            req_lines.append(f"{pkg}=={version}")
        except importlib.metadata.PackageNotFoundError:
            req_lines.append(f"# {pkg} — not found in environment")

    req_path = _base_dir / "requirements.txt"
    req_path.parent.mkdir(parents=True, exist_ok=True)
    _write_atomic(req_path, "\n".join(req_lines) + "\n")

    # ── GPU info ──────────────────────────────────────────────────────────
    gpu_info = _get_gpu_info()

    # ── RAM ───────────────────────────────────────────────────────────────
    try:
        ram_bytes = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        ram_gb = round(ram_bytes / (1024 ** 3), 2)
    except Exception:
        ram_gb = 0.0

    # ── system_info_<run_id>.json (C-27) ──────────────────────────────────
    system_info = {
        "gpu_name": gpu_info["gpu_name"],
        "vram_total_gb": gpu_info["vram_total_gb"],
        "cpu_count": multiprocessing.cpu_count(),
        "ram_total_gb": ram_gb,
        "python_version": platform.python_version(),
        "torch_version": _ver("torch"),
        "unsloth_version": _ver("unsloth"),
        "trl_version": _ver("trl"),
        "peft_version": _ver("peft"),
        "transformers_version": _ver("transformers"),
        "run_id": run_id,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit,
        "tokenizer_name": "Qwen/Qwen2.5-Coder-7B-Instruct",
        "tokenizer_revision": "unknown",
        "requirements_file": "requirements.txt",
    }

    sysinfo_path = _logs_dir / f"system_info_{run_id}.json"
    _write_atomic(sysinfo_path, json.dumps(system_info, indent=2))

    # ── Start GPU polling thread ──────────────────────────────────────────
    # If a previous run already stopped the thread, reset the stop event
    # so a fresh thread can be started (same-process multi-step runs).
    if _gpu_polling_active:
        # Already running for this run — do not start a second thread
        logging.info("[monitor] GPU polling thread already active; skipping restart.")
    else:
        _polling_stop_event.clear()
        _polling_thread = threading.Thread(
            target=_poll_gpu,
            args=(_polling_stop_event, _gpu_csv_path, 10),
            daemon=True,
            name="gpu_poller",
        )
        _polling_thread.start()
        _gpu_polling_active = True

    log_stage_start("monitoring_setup")
    logging.info(f"[monitor] setup_monitoring complete. run_id={run_id}")


def stop_monitoring() -> None:
    """
    Stop GPU polling thread and write human-readable summary.
    Resets internal state so setup_monitoring() can be called again
    in the same process (e.g. steps 12 → 14 in run_pipeline.py).
    """
    global _gpu_polling_active

    if not _gpu_polling_active:
        return

    _polling_stop_event.set()
    if _polling_thread is not None:
        _polling_thread.join(timeout=15)
    _gpu_polling_active = False
    # Reset stop event so a subsequent setup_monitoring() can restart cleanly
    _polling_stop_event.clear()

    if _gpu_csv_path is None or not _gpu_csv_path.exists():
        logging.warning("[monitor] No GPU usage CSV to summarize.")
        return

    try:
        lines = _gpu_csv_path.read_text(encoding="utf-8").strip().splitlines()
        if len(lines) <= 1:
            logging.warning("[monitor] GPU CSV has no data rows.")
            return
        data_lines = lines[1:]  # skip header
        utils, vmems, temps, powers = [], [], [], []
        for line in data_lines:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 6:
                try:
                    utils.append(float(parts[1]))
                    vmems.append(float(parts[2]))
                    temps.append(float(parts[4]))
                    powers.append(float(parts[5]))
                except ValueError:
                    pass

        if utils:
            summary_lines = [
                f"Peak VRAM used (MB):     {max(vmems):.1f}",
                f"Avg GPU utilization (%): {sum(utils)/len(utils):.1f}",
                f"Peak temperature (C):    {max(temps):.1f}",
                f"Avg power (W):           {sum(powers)/len(powers):.1f}",
                f"Total samples polled:    {len(utils)}",
            ]
            summary_txt = _logs_dir / f"gpu_usage_{_run_id}.txt"
            _write_atomic(summary_txt, "\n".join(summary_lines) + "\n")
    except Exception as exc:
        logging.error(f"[monitor] Error writing GPU summary: {exc}")

    log_stage_end("monitoring_setup", "stopped", 0.0)


def log_stage_start(name: str) -> None:
    """Log pipeline stage start to pipeline_run_<run_id>.txt."""
    ts = datetime.now(timezone.utc).isoformat()
    entry = f"{ts} | {name} | STARTED | —"
    _append_stage_log(entry)
    logging.info(f"[stage] START: {name}")


def log_stage_end(name: str, status: str, duration_sec: float) -> None:
    """Log pipeline stage end to pipeline_run_<run_id>.txt."""
    ts = datetime.now(timezone.utc).isoformat()
    entry = f"{ts} | {name} | {status.upper()} | {duration_sec:.2f}s"
    _append_stage_log(entry)
    logging.info(f"[stage] END: {name} | {status} | {duration_sec:.2f}s")
