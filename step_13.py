"""
Step 13 — Validate smoke-test checkpoint (8 checks, C-19).
Raises SmokeValidationError on any failure. Halts pipeline.
python step_13.py --run_id <run_id>
"""
from __future__ import annotations

import argparse
import json
import logging
import math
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


class SmokeValidationError(Exception):
    pass


def _write_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(content)
    os.replace(tmp, path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 13: Validate smoke-test")
    parser.add_argument("--run_id", type=str, default=None)
    args = parser.parse_args()

    run_id = args.run_id or datetime.now().strftime("run_%Y%m%d_%H%M%S")

    from monitor import log_stage_start, log_stage_end
    log_stage_start("step_13")
    t0 = time.perf_counter()

    smoke_ckpt = PROJECT_ROOT / "artifacts" / run_id / "checkpoints" / "smoke"
    report_path = PROJECT_ROOT / "reports" / f"smoke_validation_{run_id}.txt"

    results = {}

    # CHECK 1: smoke checkpoint directory exists
    check = "check_1_smoke_dir_exists"
    passed = smoke_ckpt.exists() and smoke_ckpt.is_dir()
    results[check] = "PASS" if passed else f"FAIL: {smoke_ckpt} does not exist"
    if not passed:
        _write_atomic(report_path, "\n".join(f"{k}: {v}" for k, v in results.items()))
        raise SmokeValidationError(check)

    # CHECK 2: adapter_config.json exists
    check = "check_2_adapter_config_exists"
    passed = (smoke_ckpt / "adapter_config.json").exists()
    results[check] = "PASS" if passed else f"FAIL: adapter_config.json missing"
    if not passed:
        _write_atomic(report_path, "\n".join(f"{k}: {v}" for k, v in results.items()))
        raise SmokeValidationError(check)

    # CHECK 3: adapter_model.safetensors or .bin exists
    check = "check_3_adapter_weights_exist"
    st_exists = (smoke_ckpt / "adapter_model.safetensors").exists()
    bin_exists = (smoke_ckpt / "adapter_model.bin").exists()
    passed = st_exists or bin_exists
    results[check] = "PASS" if passed else "FAIL: neither adapter_model.safetensors nor .bin found"
    if not passed:
        _write_atomic(report_path, "\n".join(f"{k}: {v}" for k, v in results.items()))
        raise SmokeValidationError(check)

    # CHECK 4: tokenizer.json exists (Section 2.3 contract)
    check = "check_4_tokenizer_json_exists"
    passed = (smoke_ckpt / "tokenizer.json").exists()
    results[check] = "PASS" if passed else "FAIL: tokenizer.json missing"
    if not passed:
        _write_atomic(report_path, "\n".join(f"{k}: {v}" for k, v in results.items()))
        raise SmokeValidationError(check)

    # CHECK 5: No NaN values in train_metrics loss column
    check = "check_5_no_nan_in_train_loss"
    metrics_path = PROJECT_ROOT / "logs" / f"train_metrics_{run_id}.jsonl"
    if not metrics_path.exists():
        results[check] = "FAIL: train_metrics file not found"
        _write_atomic(report_path, "\n".join(f"{k}: {v}" for k, v in results.items()))
        raise SmokeValidationError(check)
    nan_found = False
    with open(metrics_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
                loss = entry.get("loss")
                if loss is not None and (math.isnan(float(loss)) or math.isinf(float(loss))):
                    nan_found = True
                    break
            except Exception:
                pass
    results[check] = "FAIL: NaN/Inf loss detected in training metrics" if nan_found else "PASS"
    if nan_found:
        _write_atomic(report_path, "\n".join(f"{k}: {v}" for k, v in results.items()))
        raise SmokeValidationError(check)

    # CHECK 6: train_console log exists and is non-empty
    check = "check_6_console_log_nonempty"
    console_path = PROJECT_ROOT / "logs" / f"train_console_{run_id}.txt"
    passed = console_path.exists() and console_path.stat().st_size > 0
    results[check] = "PASS" if passed else f"FAIL: {console_path} missing or empty"
    if not passed:
        _write_atomic(report_path, "\n".join(f"{k}: {v}" for k, v in results.items()))
        raise SmokeValidationError(check)

    # CHECK 7: Load checkpoint via exact Section 2.4 path
    check = "check_7_checkpoint_loads"
    try:
        import torch
        from unsloth import FastLanguageModel
        ck_model, ck_tok = FastLanguageModel.from_pretrained(
            model_name=str(smoke_ckpt),
            max_seq_length=2048,
            dtype=torch.bfloat16,
            load_in_4bit=True,
        )
        FastLanguageModel.for_inference(ck_model)  # C-06
        results[check] = "PASS"
    except Exception as exc:
        results[check] = f"FAIL: {exc}"
        _write_atomic(report_path, "\n".join(f"{k}: {v}" for k, v in results.items()))
        raise SmokeValidationError(check)

    # CHECK 8: Generate non-empty output for 3 smoke prompts, at least 1 valid JSON
    check = "check_8_generation_valid"
    try:
        from prompts.prompt_builder import PromptMode, build_messages

        smoke_bank = PROJECT_ROOT / "data" / "prompt_banks" / "smoke_test_prompts.jsonl"
        if not smoke_bank.exists():
            raise FileNotFoundError(f"Smoke bank not found: {smoke_bank}")

        sample_rows = []
        with open(smoke_bank, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    sample_rows.append(json.loads(line))
                if len(sample_rows) >= 3:
                    break

        if not sample_rows:
            raise ValueError("Smoke bank is empty")

        import random
        random.seed(42)
        torch.manual_seed(42)

        valid_json_count = 0
        for row in sample_rows[:3]:
            messages = build_messages(row, PromptMode.ZERO_SHOT, ck_tok)
            inputs = ck_tok.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
            ).to("cuda")
            input_length = inputs.shape[1]
            with torch.no_grad():
                outputs = ck_model.generate(
                    input_ids=inputs,
                    max_new_tokens=256,
                    temperature=0.0,
                    do_sample=False,
                    pad_token_id=ck_tok.eos_token_id,
                )
            generated_ids = outputs[0][input_length:]
            prediction = ck_tok.decode(generated_ids, skip_special_tokens=True).strip()
            if not prediction:
                raise ValueError("Empty prediction from checkpoint model")
            try:
                import json as _json
                _json.loads(prediction)
                valid_json_count += 1
            except Exception:
                pass

        if valid_json_count < 1:
            raise ValueError(
                f"0 of 3 outputs parsed as valid JSON (min 1 required). "
                f"Model may not have learned the output format yet."
            )
        results[check] = f"PASS ({valid_json_count}/3 valid JSON)"
    except Exception as exc:
        results[check] = f"FAIL: {exc}"
        _write_atomic(report_path, "\n".join(f"{k}: {v}" for k, v in results.items()))
        raise SmokeValidationError(check)

    # All 8 checks passed
    report_lines = ["=== SMOKE VALIDATION REPORT ===", f"run_id: {run_id}", ""]
    for k, v in results.items():
        report_lines.append(f"{k}: {v}")
    report_lines += ["", "SMOKE VALIDATION PASSED"]
    _write_atomic(report_path, "\n".join(report_lines) + "\n")

    duration = time.perf_counter() - t0
    log_stage_end("step_13", "success", duration)
    logging.info(f"[step_13] All 8 checks passed in {duration:.2f}s")


if __name__ == "__main__":
    main()
