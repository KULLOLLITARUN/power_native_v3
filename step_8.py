"""
Step 8 — Build ChatML training files with token profiling and overflow exclusion.
python step_8.py --run_id <run_id>
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np

PROJECT_ROOT = Path("/teamspace/studios/this_studio/power_native_v3")
if not PROJECT_ROOT.exists():
    PROJECT_ROOT = Path(__file__).resolve().parent

SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

MAX_SEQ_LENGTH = 2048


def _write_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(content)
    os.replace(tmp, path)


def _load_tokenizer():
    """Load Qwen tokenizer via Unsloth (matches training tokenizer exactly)."""
    try:
        from unsloth import FastLanguageModel
        import torch
        _, tokenizer = FastLanguageModel.from_pretrained(
            model_name="Qwen/Qwen2.5-Coder-7B-Instruct",
            max_seq_length=MAX_SEQ_LENGTH,
            dtype=torch.bfloat16,
            load_in_4bit=True,
        )
        return tokenizer
    except Exception as exc:
        logging.warning(f"[step_8] Unsloth tokenizer load failed ({exc}); falling back to AutoTokenizer")
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-7B-Instruct", trust_remote_code=True)


def count_chatml_tokens(messages: list, target_json: str, tokenizer) -> int:
    """Count total tokens for a ChatML-formatted training example."""
    try:
        # Apply chat template to get full training sequence
        chat = messages + [{"role": "assistant", "content": target_json}]
        encoded = tokenizer.apply_chat_template(
            chat,
            tokenize=True,
            add_generation_prompt=False,
        )
        return len(encoded)
    except Exception:
        # Fallback: simple concatenation estimate
        full_text = " ".join(m["content"] for m in messages) + " " + target_json
        return len(tokenizer.encode(full_text, add_special_tokens=True))


def build_chatml_row(row: dict, tokenizer) -> dict:
    """
    Build a ChatML-formatted training row.

    Stores the full conversation including the assistant turn so that
    SFTTrainer can use DataCollatorForCompletionOnlyLM to mask prompt
    tokens and train only on the assistant (target JSON) output.
    """
    from prompts.prompt_builder import PromptMode, build_messages
    prompt_messages = build_messages(row, PromptMode.ZERO_SHOT, tokenizer)
    target_json = json.dumps(row["target_canonical"], ensure_ascii=False, separators=(",", ":"))
    full_messages = prompt_messages + [{"role": "assistant", "content": target_json}]
    return {
        "messages": full_messages,
        # Kept separately so the trainer can derive the response-only mask
        # boundary without re-running the prompt builder.
        "prompt_messages": prompt_messages,
        "sample_id": row["sample_id"],
        "visual_type": row.get("visual_type", ""),
    }


def process_split(
    split_name: str,
    rows: List[dict],
    tokenizer,
    overflow_rows: list,
    check_few_shot: bool = False,
) -> List[dict]:
    """
    Process a split: build ChatML rows, profile tokens, exclude overflows.
    Returns included rows.
    """
    from prompts.prompt_builder import PromptMode, build_messages

    included = []
    for row in rows:
        target_json = json.dumps(row["target_canonical"], ensure_ascii=False, separators=(",", ":"))

        # Build zero-shot messages
        try:
            zs_messages = build_messages(row, PromptMode.ZERO_SHOT, tokenizer)
            zs_tokens = count_chatml_tokens(zs_messages, target_json, tokenizer)
        except Exception as exc:
            logging.warning(f"[step_8] zero-shot build failed for {row['sample_id']}: {exc}")
            zs_tokens = MAX_SEQ_LENGTH + 1

        # Build few-shot messages (only needed for val/test)
        if check_few_shot:
            try:
                fs_messages = build_messages(row, PromptMode.FEW_SHOT, tokenizer)
                fs_tokens = count_chatml_tokens(fs_messages, target_json, tokenizer)
            except Exception as exc:
                logging.warning(f"[step_8] few-shot build failed for {row['sample_id']}: {exc}")
                fs_tokens = MAX_SEQ_LENGTH + 1
        else:
            fs_tokens = 0

        # Exclude if either mode exceeds limit
        exceeds = zs_tokens > MAX_SEQ_LENGTH or (check_few_shot and fs_tokens > MAX_SEQ_LENGTH)
        if exceeds:
            overflow_row = dict(row)
            overflow_row["excluded_reason"] = "exceeds_max_seq_length"
            overflow_row["token_count"] = zs_tokens
            overflow_row["split"] = split_name
            overflow_row["mode_zero_shot_tokens"] = zs_tokens
            overflow_row["mode_few_shot_tokens"] = fs_tokens if check_few_shot else None
            overflow_rows.append(overflow_row)
            continue

        # Build ChatML row
        try:
            chatml = build_chatml_row(row, tokenizer)
            chatml["_zs_tokens"] = zs_tokens
            included.append(chatml)
        except Exception as exc:
            logging.warning(f"[step_8] chatml build failed for {row['sample_id']}: {exc}")

    return included


def percentile(data: List[int], p: float) -> float:
    if not data:
        return 0.0
    return float(np.percentile(data, p))


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 8: Build ChatML training files")
    parser.add_argument("--run_id", type=str, default=None)
    args = parser.parse_args()

    run_id = args.run_id or datetime.now().strftime("run_%Y%m%d_%H%M%S")

    from monitor import log_stage_start, log_stage_end
    log_stage_start("step_8")
    t0 = time.perf_counter()

    splits_dir = PROJECT_ROOT / "data" / "splits"
    processed_dir = PROJECT_ROOT / "data" / "processed"

    tokenizer = _load_tokenizer()
    logging.info("[step_8] Tokenizer loaded.")

    overflow_rows = []
    all_tokens = []
    split_token_data: Dict[str, List[int]] = {}
    overflow_by_split: Dict[str, int] = defaultdict(int)
    overflow_by_vtype: Dict[str, int] = defaultdict(int)

    output_files = {}

    for split_name, check_fs in [("train", False), ("val", True), ("test", True)]:
        split_path = splits_dir / f"{split_name}.jsonl"
        if not split_path.exists():
            logging.warning(f"[step_8] Split file not found: {split_path}")
            output_files[split_name] = []
            continue

        rows = []
        with open(split_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))

        included = process_split(split_name, rows, tokenizer, overflow_rows, check_few_shot=check_fs)
        output_files[split_name] = included

        tokens_this_split = [r["_zs_tokens"] for r in included]
        split_token_data[split_name] = tokens_this_split
        all_tokens.extend(tokens_this_split)

        # Track overflows
        new_overflow = len(rows) - len(included)
        overflow_by_split[split_name] = new_overflow

        logging.info(
            f"[step_8] {split_name}: input={len(rows)} included={len(included)} "
            f"excluded={new_overflow}"
        )

    # Track overflow by visual type
    for ov in overflow_rows:
        vt = ov.get("visual_type", "unknown")
        overflow_by_vtype[vt] += 1

    # Write ChatML JSONL files (strip internal _zs_tokens key)
    for split_name, included in output_files.items():
        out_path = processed_dir / f"{split_name}_chatml.jsonl"
        clean = [{k: v for k, v in r.items() if k != "_zs_tokens"} for r in included]
        lines_out = [json.dumps(r, ensure_ascii=False) for r in clean]
        _write_atomic(out_path, "\n".join(lines_out) + "\n")

    # Write excluded token overflow (C-25)
    overflow_path = processed_dir / "excluded_token_overflow.jsonl"
    ov_lines = [json.dumps(r, ensure_ascii=False) for r in overflow_rows]
    _write_atomic(overflow_path, "\n".join(ov_lines) + "\n")

    # Token length report
    report_lines = [
        f"Token Length Report — {datetime.now(timezone.utc).isoformat()}",
        f"run_id: {run_id}",
        "",
        f"=== ALL SPLITS COMBINED ===",
        f"  Total included samples: {len(all_tokens)}",
        f"  p50:  {percentile(all_tokens, 50):.0f}",
        f"  p90:  {percentile(all_tokens, 90):.0f}",
        f"  p95:  {percentile(all_tokens, 95):.0f}",
        f"  p99:  {percentile(all_tokens, 99):.0f}",
        "",
        "=== PER SPLIT ===",
    ]
    for split_name, tokens in split_token_data.items():
        report_lines.append(
            f"  {split_name}: n={len(tokens)} "
            f"p50={percentile(tokens,50):.0f} p90={percentile(tokens,90):.0f} "
            f"p95={percentile(tokens,95):.0f} p99={percentile(tokens,99):.0f}"
        )

    report_lines += [
        "",
        "=== OVERFLOW EXCLUSIONS BY SPLIT ===",
    ]
    for split_name, cnt in overflow_by_split.items():
        report_lines.append(f"  {split_name}: {cnt}")

    report_lines += [
        "",
        "=== OVERFLOW EXCLUSIONS BY VISUAL TYPE (top 10) ===",
    ]
    for vt, cnt in sorted(overflow_by_vtype.items(), key=lambda x: -x[1])[:10]:
        report_lines.append(f"  {vt}: {cnt}")

    _write_atomic(
        PROJECT_ROOT / "reports" / "token_length_report.txt",
        "\n".join(report_lines) + "\n",
    )

    duration = time.perf_counter() - t0
    log_stage_end("step_8", "success", duration)
    logging.info(f"[step_8] Complete in {duration:.2f}s. Overflow excluded: {len(overflow_rows)}")


if __name__ == "__main__":
    main()
