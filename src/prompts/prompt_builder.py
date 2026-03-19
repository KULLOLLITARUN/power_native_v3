"""
src/prompts/prompt_builder.py — Prompt construction (Section 7.5).
Frozen after Step 7. All downstream scripts read from disk.
"""
from __future__ import annotations

import json
import logging
from enum import Enum
from pathlib import Path

PROMPTS_DIR = Path(__file__).parent
SYSTEM_PROMPT = (PROMPTS_DIR / "system.txt").read_text(encoding="utf-8").strip()
ZERO_SHOT_TMPL = (PROMPTS_DIR / "visual_gen_zero_shot.txt").read_text(encoding="utf-8").strip()
FEW_SHOT_TMPL = (PROMPTS_DIR / "visual_gen_few_shot.txt").read_text(encoding="utf-8").strip()
FEW_SHOT_BLOCK = (PROMPTS_DIR / "few_shot_examples.txt").read_text(encoding="utf-8").strip()

ZERO_SHOT_METADATA_TOKEN_LIMIT = 1600
FEW_SHOT_METADATA_TOKEN_LIMIT = 1100


class PromptMode(str, Enum):
    ZERO_SHOT = "zero_shot"
    FEW_SHOT = "few_shot"


def count_tokens(text: str, tokenizer) -> int:
    """Count tokens in text using the provided tokenizer."""
    return len(tokenizer.encode(text, add_special_tokens=False))


def trim_metadata(
    metadata_str: str,
    limit: int,
    tokenizer,
    sample_id: str,
) -> tuple[str, bool]:
    """
    Trim metadata string to fit within token limit.
    Returns (trimmed_str, was_trimmed).
    """
    if count_tokens(metadata_str, tokenizer) <= limit:
        return metadata_str, False

    lines = metadata_str.split("\n")
    while len(lines) > 1:
        lines.pop()
        candidate = "\n".join(lines) + "\n  ...[truncated]\n}"
        if count_tokens(candidate, tokenizer) <= limit:
            logging.warning(f"[trim] sample={sample_id} trimmed to fit limit")
            return candidate, True

    # Hard fallback: take first 300 chars
    fallback = metadata_str[:300] + "\n  ...[truncated]\n}"
    logging.warning(f"[trim] sample={sample_id} hard fallback trim applied")
    return fallback, True


def build_messages(sample: dict, mode: PromptMode, tokenizer) -> list[dict]:
    """
    Build chat messages list for a sample.
    Returns [{"role": "system", ...}, {"role": "user", ...}].
    """
    limit = (
        FEW_SHOT_METADATA_TOKEN_LIMIT
        if mode == PromptMode.FEW_SHOT
        else ZERO_SHOT_METADATA_TOKEN_LIMIT
    )
    metadata_str = json.dumps(sample["visual_record"], indent=2)
    metadata_str, _ = trim_metadata(
        metadata_str, limit, tokenizer, sample["sample_id"]
    )

    if mode == PromptMode.ZERO_SHOT:
        user_content = ZERO_SHOT_TMPL.format(
            visual_category=sample["category"],
            visual_type=sample["visual_type"],
            project_name=sample["project_name"],
            page_name=sample["page_name"],
            visual_title=sample["visual_title"],
            visual_record_json=metadata_str,
        )
    else:
        user_content = FEW_SHOT_TMPL.format(
            few_shot_examples_block=FEW_SHOT_BLOCK,
            visual_category=sample["category"],
            visual_type=sample["visual_type"],
            project_name=sample["project_name"],
            page_name=sample["page_name"],
            visual_title=sample["visual_title"],
            visual_record_json=metadata_str,
        )

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
