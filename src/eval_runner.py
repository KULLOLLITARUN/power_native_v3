"""
src/eval_runner.py — Shared evaluation runner (Section 11.1).
Used by Steps 10, 14 (EpochEvalCallback), and 16.
All runs use identical code path — only the model changes (C-09).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from scorer import score_sample
from prompts.prompt_builder import PromptMode, build_messages


# ---------------------------------------------------------------------------
# Checksum verification (C-14)
# ---------------------------------------------------------------------------

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_prompt_bank_checksum(prompt_bank_path: Path) -> None:
    """
    Verify SHA256 of prompt_bank_path against checksums.txt.
    Raises RuntimeError if mismatch (C-14).
    """
    checksums_path = prompt_bank_path.parent / "checksums.txt"
    if not checksums_path.exists():
        raise RuntimeError(f"checksums.txt not found at {checksums_path}")

    bank_name = prompt_bank_path.name
    stored_checksum = None
    for line in checksums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and line.startswith(bank_name):
            parts = line.split()
            if len(parts) >= 2:
                stored_checksum = parts[-1]
                break

    if stored_checksum is None:
        raise RuntimeError(
            f"No checksum entry found for {bank_name} in {checksums_path}"
        )

    actual = _sha256(prompt_bank_path)
    if actual != stored_checksum:
        raise RuntimeError(
            f"Checksum mismatch for {bank_name}: "
            f"expected={stored_checksum} actual={actual}"
        )
    logging.info(f"[eval_runner] Checksum verified: {bank_name}")


# ---------------------------------------------------------------------------
# Seed setter (C-21)
# ---------------------------------------------------------------------------

def set_seeds(seed: int = 42) -> None:
    """Set all 4 seeds for reproducibility (C-21)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Atomic write helper (C-22)
# ---------------------------------------------------------------------------

def _write_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(content)
    os.replace(tmp, path)


def _append_jsonl_atomic(path: Path, obj: dict) -> None:
    """Append a JSON line atomically (accumulate then write at end)."""
    # Used only within a batch; caller holds the full list
    pass


# ---------------------------------------------------------------------------
# Main eval runner
# ---------------------------------------------------------------------------

def run_eval(
    model,
    tokenizer,
    prompt_bank_path: Path,
    output_dir: Path,
    run_id: str,
    mode: PromptMode,
    eval_label: str,
    mlflow_run_id: Optional[str] = None,
    max_new_tokens: int = 768,
) -> dict:
    """
    Run evaluation over a prompt bank.

    Exact execution order (Section 11.1):
    1. Verify SHA256 of prompt_bank_path (C-14).
    2. Set all 4 seeds (C-21).
    3. Load rows from prompt_bank_path.
    4. For each row: build_messages → apply_chat_template → generate → decode.
    5. Score each prediction. Record per-sample result.
    6. Write outputs atomically.
    7. Log to MLflow.

    Returns aggregate metrics dict.
    """
    prompt_bank_path = Path(prompt_bank_path)
    output_dir = Path(output_dir) / mode.value
    output_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: verify checksum (C-14)
    verify_prompt_bank_checksum(prompt_bank_path)

    # Step 2: set seeds (C-21)
    set_seeds(42)

    # Step 3: load rows
    rows = []
    with open(prompt_bank_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    logging.info(
        f"[eval_runner] Running eval: label={eval_label} mode={mode.value} "
        f"n={len(rows)} bank={prompt_bank_path.name}"
    )

    per_sample_results = []
    latencies_ms = []

    for i, row in enumerate(rows):
        sample_id = row.get("sample_id", f"row_{i}")
        target = row.get("target_canonical", {})

        # Step 4: build messages
        try:
            messages = build_messages(row, mode, tokenizer)
        except Exception as exc:
            logging.error(f"[eval_runner] build_messages failed for {sample_id}: {exc}")
            per_sample_results.append({
                "sample_id": sample_id,
                "visual_type": row.get("visual_type", ""),
                "prediction": "",
                "target_canonical": target,
                "failure_type": "empty",
                "latency_ms": 0.0,
                "error": str(exc),
            })
            continue

        # Step 5: apply_chat_template (Section 2.5)
        try:
            inputs = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
            ).to("cuda")
        except Exception as exc:
            logging.error(f"[eval_runner] apply_chat_template failed for {sample_id}: {exc}")
            per_sample_results.append({
                "sample_id": sample_id,
                "visual_type": row.get("visual_type", ""),
                "prediction": "",
                "target_canonical": target,
                "failure_type": "empty",
                "latency_ms": 0.0,
                "error": str(exc),
            })
            continue

        # Step 6: record input_length
        input_length = inputs.shape[1]

        # Step 7: generate (Section 2.5)
        t0 = time.perf_counter()
        try:
            with torch.no_grad():
                outputs = model.generate(
                    input_ids=inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=0.0,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
        except Exception as exc:
            logging.error(f"[eval_runner] model.generate failed for {sample_id}: {exc}")
            per_sample_results.append({
                "sample_id": sample_id,
                "visual_type": row.get("visual_type", ""),
                "prediction": "",
                "target_canonical": target,
                "failure_type": "empty",
                "latency_ms": 0.0,
                "error": str(exc),
            })
            continue
        latency_ms = (time.perf_counter() - t0) * 1000
        latencies_ms.append(latency_ms)

        # Step 8: decode ONLY generated tokens — slice by input_length (Section 2.5)
        generated_ids = outputs[0][input_length:]
        prediction = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

        # Step 9: score
        score = score_sample(prediction, target)

        per_sample_results.append({
            "sample_id": sample_id,
            "visual_type": row.get("visual_type", ""),
            "prediction": prediction,
            "target_canonical": target,
            "failure_type": score["failure_type"],
            "valid_json": score["valid_json"],
            "schema_valid": score["schema_valid"],
            "visual_type_correct": score["visual_type_correct"],
            "table_f1": score["table_f1"],
            "column_f1": score["column_f1"],
            "measure_accuracy": score["measure_accuracy"],
            "partial_match_score": score["partial_match_score"],
            "exact_match": score["exact_match"],
            "style_key_overlap": score["style_key_overlap"],
            "latency_ms": round(latency_ms, 2),
        })

    # Step 10: write outputs atomically (C-22)
    per_sample_path = output_dir / "per_sample_results.jsonl"
    lines = [json.dumps(r, ensure_ascii=False) for r in per_sample_results]
    _write_atomic(per_sample_path, "\n".join(lines) + "\n")

    # Aggregate metrics
    n = len(per_sample_results)
    if n == 0:
        aggregate = {"error": "no_results", "n_samples": 0}
    else:
        from scorer import score_file
        aggregate = score_file(per_sample_path)

    # Latency percentiles
    if latencies_ms:
        lat_arr = sorted(latencies_ms)
        p50 = lat_arr[int(0.50 * len(lat_arr))]
        p95 = lat_arr[min(int(0.95 * len(lat_arr)), len(lat_arr) - 1)]
        aggregate["latency_p50_ms"] = round(p50, 2)
        aggregate["latency_p95_ms"] = round(p95, 2)

    # Failed cases
    failed = [r for r in per_sample_results if r["failure_type"] != "none"]
    failed_path = output_dir / "failed_cases.jsonl"
    failed_lines = [json.dumps(r, ensure_ascii=False) for r in failed]
    _write_atomic(failed_path, "\n".join(failed_lines) + "\n")

    # Aggregate summary
    agg_path = output_dir / "aggregate_scores.json"
    _write_atomic(agg_path, json.dumps(aggregate, indent=2, ensure_ascii=False))

    logging.info(
        f"[eval_runner] Done: label={eval_label} mode={mode.value} "
        f"n={n} partial_match={aggregate.get('partial_match_score', 0):.4f}"
    )

    # Step 11: log to MLflow (C-02 — wrapped in try/except)
    if mlflow_run_id:
        try:
            import mlflow
            prefix = f"{eval_label}/{mode.value}"
            with mlflow.start_run(run_id=mlflow_run_id):
                for key, val in aggregate.items():
                    if isinstance(val, (int, float)):
                        mlflow.log_metric(f"{prefix}/{key}", val)
                    elif key == "failure_rate_by_type" and isinstance(val, dict):
                        for ft, fv in val.items():
                            if isinstance(fv, dict):
                                mlflow.log_metric(f"{prefix}/failure_{ft}_pct", fv.get("pct", 0))
        except Exception as exc:
            logging.warning(f"[eval_runner] MLflow logging failed: {exc}")

    return aggregate
