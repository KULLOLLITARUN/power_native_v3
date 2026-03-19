"""
Step 15 — Verify final checkpoint (Section 2.3 contract).
python step_15.py --run_id <run_id>
"""
from __future__ import annotations

import argparse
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

REQUIRED_FILES = [
    "adapter_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "run_config.json",
]


def _write_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(content)
    os.replace(tmp, path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 15: Verify final checkpoint")
    parser.add_argument("--run_id", type=str, default=None)
    parser.add_argument("--parent_mlflow_run_id", type=str, default=None)
    args = parser.parse_args()

    run_id = args.run_id or datetime.now().strftime("run_%Y%m%d_%H%M%S")

    from monitor import log_stage_start, log_stage_end
    log_stage_start("step_15")
    t0 = time.perf_counter()

    final_ckpt = PROJECT_ROOT / "artifacts" / run_id / "checkpoints" / "final"
    report_path = PROJECT_ROOT / "reports" / f"checkpoint_verification_{run_id}.txt"

    results = {}
    all_passed = True

    # Check required files
    for fname in REQUIRED_FILES:
        key = f"file_{fname}"
        exists = (final_ckpt / fname).exists()
        results[key] = "PASS" if exists else f"FAIL: {fname} missing"
        if not exists:
            all_passed = False
            logging.error(f"[step_15] Missing: {final_ckpt / fname}")

    # Check adapter weights
    st_exists = (final_ckpt / "adapter_model.safetensors").exists()
    bin_exists = (final_ckpt / "adapter_model.bin").exists()
    key = "file_adapter_weights"
    results[key] = "PASS" if (st_exists or bin_exists) else "FAIL: no adapter weights file"
    if not (st_exists or bin_exists):
        all_passed = False

    if not all_passed:
        report_lines = [f"Checkpoint Verification — {datetime.now(timezone.utc).isoformat()}",
                        f"run_id: {run_id}", "STATUS: FAILED", ""]
        for k, v in results.items():
            report_lines.append(f"{k}: {v}")
        _write_atomic(report_path, "\n".join(report_lines))
        raise RuntimeError(f"[step_15] Checkpoint verification failed. See {report_path}")

    # Load checkpoint via exact Section 2.4 path
    import torch
    from unsloth import FastLanguageModel

    logging.info(f"[step_15] Loading checkpoint from {final_ckpt}")
    try:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(final_ckpt),
            max_seq_length=2048,
            dtype=torch.bfloat16,
            load_in_4bit=True,
        )
        FastLanguageModel.for_inference(model)  # C-06
        results["checkpoint_load"] = "PASS"
    except Exception as exc:
        results["checkpoint_load"] = f"FAIL: {exc}"
        all_passed = False
        _write_atomic(report_path, "\n".join(f"{k}: {v}" for k, v in results.items()))
        raise RuntimeError(f"[step_15] Checkpoint load failed: {exc}")

    # Generate one output for ZERO_SHOT and FEW_SHOT (Section 2.5)
    from prompts.prompt_builder import PromptMode, build_messages

    smoke_bank = PROJECT_ROOT / "data" / "prompt_banks" / "smoke_test_prompts.jsonl"
    rows = []
    with open(smoke_bank, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
            if len(rows) >= 2:
                break

    if len(rows) < 1:
        raise ValueError("[step_15] Smoke bank is empty; cannot verify generation")

    for mode, key_suffix in [(PromptMode.ZERO_SHOT, "zero_shot"), (PromptMode.FEW_SHOT, "few_shot")]:
        key = f"generation_{key_suffix}"
        row = rows[0]
        try:
            messages = build_messages(row, mode, tokenizer)
            inputs = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
            ).to("cuda")
            input_length = inputs.shape[1]
            with torch.no_grad():
                outputs = model.generate(
                    input_ids=inputs,
                    max_new_tokens=256,
                    temperature=0.0,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            generated_ids = outputs[0][input_length:]
            prediction = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
            assert prediction, "Empty prediction"
            results[key] = f"PASS (len={len(prediction)})"
            logging.info(f"[step_15] {mode.value} generation OK: {prediction[:80]}...")
        except Exception as exc:
            results[key] = f"FAIL: {exc}"
            all_passed = False

    # Write report
    status = "PASSED" if all_passed else "FAILED"
    report_lines = [
        f"Checkpoint Verification — {datetime.now(timezone.utc).isoformat()}",
        f"run_id: {run_id}",
        f"checkpoint: {final_ckpt}",
        f"STATUS: {status}",
        "",
    ]
    for k, v in results.items():
        report_lines.append(f"{k}: {v}")
    _write_atomic(report_path, "\n".join(report_lines) + "\n")

    # Log to MLflow
    try:
        import mlflow
        mlflow.set_tracking_uri(f"file://{PROJECT_ROOT / 'artifacts' / 'mlruns'}")
        mlflow.set_experiment(f"power_native_v3_{run_id}")
        parent_run_id = args.parent_mlflow_run_id
        ctx = (mlflow.start_run(run_id=parent_run_id) if parent_run_id
               else mlflow.start_run(run_name=f"pipeline_{run_id}"))
        with ctx:
            mlflow.log_param("final_checkpoint_path", str(final_ckpt))
            mlflow.log_param("checkpoint_verification_status", status)
    except Exception as exc:
        logging.warning(f"[step_15] MLflow log failed: {exc}")

    if not all_passed:
        raise RuntimeError(f"[step_15] Checkpoint verification FAILED. See {report_path}")

    duration = time.perf_counter() - t0
    log_stage_end("step_15", "success", duration)
    logging.info(f"[step_15] Verification PASSED in {duration:.2f}s")


if __name__ == "__main__":
    main()
