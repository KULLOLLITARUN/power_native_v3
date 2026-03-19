"""
Step 9 — Build fixed evaluation prompt banks (smoke + full).
Injects all 10 Section 9 reference samples. Computes and freezes SHA256 checksums.
python step_9.py --run_id <run_id>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import random
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import List

PROJECT_ROOT = Path("/teamspace/studios/this_studio/power_native_v3")
if not PROJECT_ROOT.exists():
    PROJECT_ROOT = Path(__file__).resolve().parent

SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

MAX_SEQ_LENGTH = 2048
SMOKE_MIN, SMOKE_MAX = 20, 50
FULL_MIN, FULL_MAX = 200, 300

random.seed(42)


# ---------------------------------------------------------------------------
# Section 9 — 10 reference samples (hard-coded, never in training data)
# ---------------------------------------------------------------------------
REFERENCE_SAMPLES = [
    {
        "sample_id": "REF-01",
        "category": "core",
        "visual_type": "barChart",
        "project_name": "ref_project",
        "page_name": "ref_page",
        "visual_title": "Revenue by Region",
        "visual_record": {"visualType":"barChart","title":"Revenue by Region","dataRoles":["Axis","Value"],"queryFields":[{"table":"Geography","column":"Region","role":"Axis"},{"table":"Sales","column":"TotalRevenue","role":"Value","aggregate":"Sum"}],"filters":[],"formatSettings":{"dataColors":["#0078D4"],"legendVisible":False}},
        "target_canonical": {"visual_type":"barChart","title":"Revenue by Region","tables":["Geography","Sales"],"columns":[{"table":"Geography","name":"Region","role":"Axis"},{"table":"Sales","name":"TotalRevenue","role":"Value"}],"measures":[],"roles":{"Axis":["Geography.Region"],"Value":["Sales.TotalRevenue"]},"filters":[],"style":{"dataColors":["#0078D4"],"legendVisible":False}},
    },
    {
        "sample_id": "REF-02",
        "category": "core",
        "visual_type": "lineChart",
        "project_name": "ref_project",
        "page_name": "ref_page",
        "visual_title": "Monthly Revenue vs Target",
        "visual_record": {"visualType":"lineChart","title":"Monthly Revenue vs Target","dataRoles":["Axis","Values","SecondaryValues"],"queryFields":[{"table":"Date","column":"Month","role":"Axis"},{"table":"Finance","measure":"Actual Revenue","role":"Values"},{"table":"Finance","measure":"Target Revenue","role":"SecondaryValues"}],"filters":[{"field":"Date.Year","type":"basic","values":[2024]}],"formatSettings":{"lineStyle":"solid","showMarkers":True,"yAxisStart":0}},
        "target_canonical": {"visual_type":"lineChart","title":"Monthly Revenue vs Target","tables":["Date","Finance"],"columns":[{"table":"Date","name":"Month","role":"Axis"}],"measures":[{"name":"Actual Revenue","expression":None},{"name":"Target Revenue","expression":None}],"roles":{"Axis":["Date.Month"],"Values":["Finance.Actual Revenue"],"SecondaryValues":["Finance.Target Revenue"]},"filters":[{"field":"Date.Year","type":"basic","values":[2024]}],"style":{"lineStyle":"solid","showMarkers":True,"yAxisStart":0}},
    },
    {
        "sample_id": "REF-03",
        "category": "core",
        "visual_type": "matrix",
        "project_name": "ref_project",
        "page_name": "ref_page",
        "visual_title": "Headcount by Department and Grade",
        "visual_record": {"visualType":"matrix","title":"Headcount by Department and Grade","dataRoles":["Rows","Columns","Values"],"queryFields":[{"table":"Employee","column":"Department","role":"Rows"},{"table":"Employee","column":"CostCenter","role":"Rows"},{"table":"Employee","column":"Grade","role":"Columns"},{"table":"Employee","measure":"Headcount","role":"Values"},{"table":"Employee","measure":"Attrition Rate","role":"Values"}],"filters":[],"formatSettings":{"rowSubtotals":True,"columnSubtotals":False,"stepped":True}},
        "target_canonical": {"visual_type":"matrix","title":"Headcount by Department and Grade","tables":["Employee"],"columns":[{"table":"Employee","name":"Department","role":"Rows"},{"table":"Employee","name":"CostCenter","role":"Rows"},{"table":"Employee","name":"Grade","role":"Columns"}],"measures":[{"name":"Headcount","expression":None},{"name":"Attrition Rate","expression":None}],"roles":{"Rows":["Employee.Department","Employee.CostCenter"],"Columns":["Employee.Grade"],"Values":["Employee.Headcount","Employee.Attrition Rate"]},"filters":[],"style":{"rowSubtotals":True,"columnSubtotals":False,"stepped":True}},
    },
    {
        "sample_id": "REF-04",
        "category": "core",
        "visual_type": "card",
        "project_name": "ref_project",
        "page_name": "ref_page",
        "visual_title": "Total Net Profit",
        "visual_record": {"visualType":"card","title":"Total Net Profit","dataRoles":["Fields"],"queryFields":[{"table":"Finance","measure":"Net Profit","expression":"SUM(Finance[Revenue]) - SUM(Finance[Cost])","role":"Fields"}],"filters":[],"formatSettings":{"displayUnits":"millions","decimalPlaces":2}},
        "target_canonical": {"visual_type":"card","title":"Total Net Profit","tables":["Finance"],"columns":[],"measures":[{"name":"Net Profit","expression":"SUM(Finance[Revenue]) - SUM(Finance[Cost])"}],"roles":{"Fields":["Finance.Net Profit"]},"filters":[],"style":{"displayUnits":"millions","decimalPlaces":2}},
    },
    {
        "sample_id": "REF-05",
        "category": "core",
        "visual_type": "slicer",
        "project_name": "ref_project",
        "page_name": "ref_page",
        "visual_title": "Select Product Category",
        "visual_record": {"visualType":"slicer","title":"Select Product Category","dataRoles":["Field"],"queryFields":[{"table":"Product","column":"Category","role":"Field"}],"slicerSettings":{"style":"dropdown","multiSelect":True,"selectAll":True},"filters":[],"formatSettings":{}},
        "target_canonical": {"visual_type":"slicer","title":"Select Product Category","tables":["Product"],"columns":[{"table":"Product","name":"Category","role":"Field"}],"measures":[],"roles":{"Field":["Product.Category"]},"filters":[],"style":{"slicerStyle":"dropdown","multiSelect":True,"selectAll":True}},
    },
    {
        "sample_id": "REF-06",
        "category": "core",
        "visual_type": "scatterChart",
        "project_name": "ref_project",
        "page_name": "ref_page",
        "visual_title": "Customer Spend vs Frequency by Segment",
        "visual_record": {"visualType":"scatterChart","title":"Customer Spend vs Frequency by Segment","queryFields":[{"table":"Customer","measure":"Avg Spend","role":"X Axis"},{"table":"Customer","measure":"Purchase Frequency","role":"Y Axis"},{"table":"Segment","column":"SegmentName","role":"Legend"},{"table":"Customer","measure":"Customer Count","role":"Size"},{"table":"Customer","column":"CustomerID","role":"Details"}],"filters":[{"field":"Date.Year","type":"basic","values":[2023,2024]},{"field":"Segment.Tier","type":"basic","values":["Gold","Platinum"]}],"formatSettings":{"showLegend":True,"bubbleSize":"proportional"}},
        "target_canonical": {"visual_type":"scatterChart","title":"Customer Spend vs Frequency by Segment","tables":["Customer","Segment"],"columns":[{"table":"Segment","name":"SegmentName","role":"Legend"},{"table":"Customer","name":"CustomerID","role":"Details"}],"measures":[{"name":"Avg Spend","expression":None},{"name":"Purchase Frequency","expression":None},{"name":"Customer Count","expression":None}],"roles":{"X Axis":["Customer.Avg Spend"],"Y Axis":["Customer.Purchase Frequency"],"Legend":["Segment.SegmentName"],"Size":["Customer.Customer Count"],"Details":["Customer.CustomerID"]},"filters":[{"field":"Date.Year","type":"basic","values":[2023,2024]},{"field":"Segment.Tier","type":"basic","values":["Gold","Platinum"]}],"style":{"showLegend":True,"bubbleSize":"proportional"}},
    },
    {
        "sample_id": "REF-07",
        "category": "custom",
        "visual_type": "chicletSlicer",
        "project_name": "ref_project",
        "page_name": "ref_page",
        "visual_title": "Status Filter",
        "visual_record": {"visualType":"chicletSlicer","title":"Status Filter","queryFields":[{"table":"Operations","column":"Status","role":"Category"},{"table":"Operations","measure":"Case Count","role":"Values"}],"customVisualGuid":"ChicletSlicer1448072692element","filters":[],"formatSettings":{"columns":3,"showDisabled":"inPlace","multiselect":False}},
        "target_canonical": {"visual_type":"chicletSlicer","title":"Status Filter","tables":["Operations"],"columns":[{"table":"Operations","name":"Status","role":"Category"}],"measures":[{"name":"Case Count","expression":None}],"roles":{"Category":["Operations.Status"],"Values":["Operations.Case Count"]},"filters":[],"style":{"columns":3,"showDisabled":"inPlace","multiselect":False}},
    },
    {
        "sample_id": "REF-08",
        "category": "core",
        "visual_type": "tableEx",
        "project_name": "ref_project",
        "page_name": "ref_page",
        "visual_title": "Open Orders Detail",
        "visual_record": {"visualType":"tableEx","title":"Open Orders Detail","queryFields":[{"table":"Orders","column":"OrderID","role":"Values"},{"table":"Orders","column":"OrderDate","role":"Values"},{"table":"Customer","column":"CustomerName","role":"Values"},{"table":"Product","column":"ProductName","role":"Values"},{"table":"Orders","column":"Quantity","role":"Values"},{"table":"Orders","measure":"Line Total","role":"Values"},{"table":"Orders","column":"Status","role":"Values"}],"filters":[{"field":"Orders.Status","type":"basic","values":["Open","Pending"]},{"field":"Orders.OrderDate","type":"advanced","conditions":[{"operator":"greaterThanOrEqual","value":"2024-01-01"}]}],"formatSettings":{"totals":False,"wordWrap":False}},
        "target_canonical": {"visual_type":"tableEx","title":"Open Orders Detail","tables":["Orders","Customer","Product"],"columns":[{"table":"Orders","name":"OrderID","role":"Values"},{"table":"Orders","name":"OrderDate","role":"Values"},{"table":"Customer","name":"CustomerName","role":"Values"},{"table":"Product","name":"ProductName","role":"Values"},{"table":"Orders","name":"Quantity","role":"Values"},{"table":"Orders","name":"Status","role":"Values"}],"measures":[{"name":"Line Total","expression":None}],"roles":{"Values":["Orders.OrderID","Orders.OrderDate","Customer.CustomerName","Product.ProductName","Orders.Quantity","Orders.Line Total","Orders.Status"]},"filters":[{"field":"Orders.Status","type":"basic","values":["Open","Pending"]},{"field":"Orders.OrderDate","type":"advanced","values":["2024-01-01"]}],"style":{"totals":False,"wordWrap":False}},
    },
    {
        "sample_id": "REF-09",
        "category": "core",
        "visual_type": "decompositionTree",
        "project_name": "ref_project",
        "page_name": "ref_page",
        "visual_title": "Profit Variance Decomposition",
        "visual_record": {"visualType":"decompositionTree","title":"Profit Variance Decomposition","queryFields":[{"table":"Finance","measure":"Profit Variance","role":"Analyze"},{"table":"Product","column":"Category","role":"Explain By"},{"table":"Geography","column":"Country","role":"Explain By"},{"table":"Date","column":"Quarter","role":"Explain By"},{"table":"Sales","column":"Channel","role":"Explain By"}],"filters":[{"field":"Date.Year","type":"basic","values":[2024]}],"formatSettings":{"maxLevels":4,"algorithm":"highValue"}},
        "target_canonical": {"visual_type":"decompositionTree","title":"Profit Variance Decomposition","tables":["Finance","Product","Geography","Date","Sales"],"columns":[{"table":"Product","name":"Category","role":"Explain By"},{"table":"Geography","name":"Country","role":"Explain By"},{"table":"Date","name":"Quarter","role":"Explain By"},{"table":"Sales","name":"Channel","role":"Explain By"}],"measures":[{"name":"Profit Variance","expression":None}],"roles":{"Analyze":["Finance.Profit Variance"],"Explain By":["Product.Category","Geography.Country","Date.Quarter","Sales.Channel"]},"filters":[{"field":"Date.Year","type":"basic","values":[2024]}],"style":{"maxLevels":4,"algorithm":"highValue"}},
    },
    {
        "sample_id": "REF-10",
        "category": "core",
        "visual_type": "barChart",
        "project_name": "ref_project",
        "page_name": "ref_page",
        "visual_title": "",
        "visual_record": {"visualType":"barChart","title":"","dataRoles":["Axis","Value"],"queryFields":[],"filters":[],"formatSettings":{}},
        "target_canonical": {"visual_type":"barChart","title":"","tables":[],"columns":[],"measures":[],"roles":{},"filters":[],"style":{}},
    },
]

REF_IDS = {r["sample_id"] for r in REFERENCE_SAMPLES}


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


def validate_row(row: dict, tokenizer, overflow_rows: list, errors_path: Path) -> bool:
    """
    Run all 4 Section 8 validation checks.
    CHECK C failures → overflow_rows
    CHECK A/B/D failures → errors_path
    Returns True if row passes all checks.
    """
    from prompts.prompt_builder import PromptMode, build_messages
    from schema import CanonicalVisual

    sample_id = row.get("sample_id", "?")

    # CHECK A
    try:
        build_messages(row, PromptMode.ZERO_SHOT, tokenizer)
    except Exception as exc:
        err = json.dumps({"sample_id": sample_id, "check": "A", "error": str(exc),
                          "timestamp": datetime.now(timezone.utc).isoformat()})
        with open(errors_path, "a") as ef:
            ef.write(err + "\n")
        return False

    # CHECK B
    try:
        build_messages(row, PromptMode.FEW_SHOT, tokenizer)
    except Exception as exc:
        err = json.dumps({"sample_id": sample_id, "check": "B", "error": str(exc),
                          "timestamp": datetime.now(timezone.utc).isoformat()})
        with open(errors_path, "a") as ef:
            ef.write(err + "\n")
        return False

    # CHECK C — token count under both modes
    target_json = json.dumps(row["target_canonical"], ensure_ascii=False, separators=(",", ":"))
    try:
        zs_msgs = build_messages(row, PromptMode.ZERO_SHOT, tokenizer)
        fs_msgs = build_messages(row, PromptMode.FEW_SHOT, tokenizer)

        def count_total(msgs):
            try:
                chat = msgs + [{"role": "assistant", "content": target_json}]
                return len(tokenizer.apply_chat_template(chat, tokenize=True, add_generation_prompt=False))
            except Exception:
                return len(tokenizer.encode(" ".join(m["content"] for m in msgs) + " " + target_json))

        zs_tokens = count_total(zs_msgs)
        fs_tokens = count_total(fs_msgs)

        if zs_tokens > MAX_SEQ_LENGTH or fs_tokens > MAX_SEQ_LENGTH:
            ov = dict(row)
            ov["excluded_reason"] = "exceeds_max_seq_length"
            ov["token_count"] = max(zs_tokens, fs_tokens)
            ov["split"] = "prompt_bank"
            ov["mode_zero_shot_tokens"] = zs_tokens
            ov["mode_few_shot_tokens"] = fs_tokens
            overflow_rows.append(ov)
            return False
    except Exception as exc:
        logging.warning(f"[step_9] Token count failed for {sample_id}: {exc}")

    # CHECK D
    try:
        CanonicalVisual.model_validate(row["target_canonical"])
    except Exception as exc:
        err = json.dumps({"sample_id": sample_id, "check": "D", "error": str(exc),
                          "timestamp": datetime.now(timezone.utc).isoformat()})
        with open(errors_path, "a") as ef:
            ef.write(err + "\n")
        return False

    return True


def load_test_split(tokenizer, overflow_rows: list, errors_path: Path) -> List[dict]:
    """Load and validate test split rows."""
    test_path = PROJECT_ROOT / "data" / "splits" / "test.jsonl"
    if not test_path.exists():
        return []
    rows = []
    with open(test_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    valid = []
    for row in rows:
        # Ensure required prompt bank fields
        bank_row = {
            "sample_id": row["sample_id"],
            "category": row.get("category", "core"),
            "visual_type": row.get("visual_type", "unknown"),
            "project_name": row.get("project_name", "unknown"),
            "page_name": row.get("page_name", "unknown"),
            "visual_title": row.get("visual_title", ""),
            "visual_record": row.get("visual_record", {}),
            "target_canonical": row.get("target_canonical", {}),
        }
        if validate_row(bank_row, tokenizer, overflow_rows, errors_path):
            valid.append(bank_row)
    return valid


def stratified_sample(rows: List[dict], n: int) -> List[dict]:
    """Stratified sample by visual_type."""
    by_type = defaultdict(list)
    for r in rows:
        by_type[r["visual_type"]].append(r)
    vtypes = list(by_type.keys())
    selected = []
    per_type = max(1, n // max(len(vtypes), 1))
    for vt in vtypes:
        pool = by_type[vt]
        random.shuffle(pool)
        selected.extend(pool[:per_type])
    # Fill remainder
    remaining = [r for r in rows if r not in selected]
    random.shuffle(remaining)
    while len(selected) < n and remaining:
        selected.append(remaining.pop(0))
    return selected[:n]


def proportional_sample(rows: List[dict], n: int) -> List[dict]:
    """Sample proportionally by visual type frequency."""
    by_type = defaultdict(list)
    for r in rows:
        by_type[r["visual_type"]].append(r)
    total = len(rows)
    selected = []
    for vt, vrows in by_type.items():
        quota = max(1, int(len(vrows) / total * n))
        random.shuffle(vrows)
        selected.extend(vrows[:quota])
    # Fill to n
    all_pool = [r for r in rows if r not in selected]
    random.shuffle(all_pool)
    while len(selected) < n and all_pool:
        selected.append(all_pool.pop(0))
    return selected[:n]


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 9: Build prompt banks")
    parser.add_argument("--run_id", type=str, default=None)
    args = parser.parse_args()

    run_id = args.run_id or datetime.now().strftime("run_%Y%m%d_%H%M%S")

    from monitor import log_stage_start, log_stage_end
    log_stage_start("step_9")
    t0 = time.perf_counter()

    errors_path = PROJECT_ROOT / "logs" / "inventory_errors.txt"
    overflow_path = PROJECT_ROOT / "data" / "processed" / "excluded_token_overflow.jsonl"
    banks_dir = PROJECT_ROOT / "data" / "prompt_banks"

    # Load tokenizer
    try:
        from unsloth import FastLanguageModel
        import torch
        _, tokenizer = FastLanguageModel.from_pretrained(
            model_name="Qwen/Qwen2.5-Coder-7B-Instruct",
            max_seq_length=MAX_SEQ_LENGTH,
            dtype=torch.bfloat16,
            load_in_4bit=True,
        )
    except Exception as exc:
        logging.warning(f"[step_9] Unsloth load failed ({exc}); using AutoTokenizer")
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-7B-Instruct", trust_remote_code=True)

    overflow_rows = []

    # Load and validate test split
    test_rows = load_test_split(tokenizer, overflow_rows, errors_path)
    test_ids = {r["sample_id"] for r in test_rows}
    logging.info(f"[step_9] Valid test rows: {len(test_rows)}")

    # Validate reference samples — must pass all 4 checks
    valid_refs = []
    for ref in REFERENCE_SAMPLES:
        if validate_row(ref, tokenizer, overflow_rows, errors_path):
            valid_refs.append(ref)
        else:
            logging.warning(f"[step_9] Reference sample {ref['sample_id']} failed validation checks!")

    ref_ids_valid = {r["sample_id"] for r in valid_refs}
    logging.info(f"[step_9] Valid reference samples: {len(valid_refs)}/10")

    # ── SMOKE BANK ────────────────────────────────────────────────────────
    # Start with all 10 valid refs
    smoke_rows = list(valid_refs)
    smoke_ref_ids = {r["sample_id"] for r in smoke_rows}

    # Add stratified sample from test (excluding ref IDs and already-training IDs)
    non_ref_test = [r for r in test_rows if r["sample_id"] not in REF_IDS]
    n_additional = max(0, SMOKE_MIN - len(smoke_rows))
    if non_ref_test and n_additional > 0:
        additional = stratified_sample(non_ref_test, min(n_additional, SMOKE_MAX - len(smoke_rows)))
        smoke_rows.extend(additional)

    # Cap at SMOKE_MAX
    smoke_rows = smoke_rows[:SMOKE_MAX]

    # ── FULL BANK ─────────────────────────────────────────────────────────
    # Start with all 10 valid refs
    full_rows = list(valid_refs)
    non_ref_test_full = [r for r in test_rows if r["sample_id"] not in REF_IDS]
    n_additional_full = max(0, FULL_MIN - len(full_rows))
    if non_ref_test_full:
        additional_full = proportional_sample(
            non_ref_test_full,
            min(n_additional_full, FULL_MAX - len(full_rows))
        )
        full_rows.extend(additional_full)
    full_rows = full_rows[:FULL_MAX]

    # Write bank files
    smoke_path = banks_dir / "smoke_test_prompts.jsonl"
    full_path = banks_dir / "full_test_prompts.jsonl"

    smoke_lines = [json.dumps(r, ensure_ascii=False) for r in smoke_rows]
    _write_atomic(smoke_path, "\n".join(smoke_lines) + "\n")

    full_lines = [json.dumps(r, ensure_ascii=False) for r in full_rows]
    _write_atomic(full_path, "\n".join(full_lines) + "\n")

    # Write overflow rows (append to existing)
    if overflow_rows:
        existing = []
        if overflow_path.exists():
            with open(overflow_path, "r", encoding="utf-8") as f:
                existing = [l.strip() for l in f if l.strip()]
        new_lines = [json.dumps(r, ensure_ascii=False) for r in overflow_rows]
        _write_atomic(overflow_path, "\n".join(existing + new_lines) + "\n")

    # Compute and write checksums (C-14) — FREEZE
    smoke_sha = _sha256_file(smoke_path)
    full_sha = _sha256_file(full_path)

    checksum_lines = [
        f"# Prompt bank checksums — frozen at {datetime.now(timezone.utc).isoformat()}",
        f"# run_id: {run_id}",
        f"# These files are FROZEN after Step 9. Never regenerate.",
        "",
        f"smoke_test_prompts.jsonl  {smoke_sha}",
        f"full_test_prompts.jsonl   {full_sha}",
    ]
    checksums_path = banks_dir / "checksums.txt"
    _write_atomic(checksums_path, "\n".join(checksum_lines) + "\n")

    duration = time.perf_counter() - t0
    log_stage_end("step_9", "success", duration)
    logging.info(
        f"[step_9] smoke={len(smoke_rows)} full={len(full_rows)} "
        f"refs_included={len(valid_refs)} in {duration:.2f}s"
    )
    logging.info(f"[step_9] smoke SHA256: {smoke_sha}")
    logging.info(f"[step_9] full  SHA256: {full_sha}")


if __name__ == "__main__":
    main()
