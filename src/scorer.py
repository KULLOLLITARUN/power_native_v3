"""
src/scorer.py — Two pure deterministic scoring functions (Section 5, R-11).
No side effects. No randomness. Same input always produces same output.
Implements ALL Section 5 rules exactly.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Set, Tuple

from schema import CanonicalVisual


# ---------------------------------------------------------------------------
# 5.1 Normalisation
# ---------------------------------------------------------------------------

def _norm(value: Any) -> str:
    """Normalize a value for string comparison (Section 5.1)."""
    return str(value).strip().lower()


def _norm_set(items: List[Any]) -> FrozenSet[str]:
    return frozenset(_norm(x) for x in items)


# ---------------------------------------------------------------------------
# 5.4 Failure type classification — deterministic, applied in strict order
# ---------------------------------------------------------------------------

def _classify_failure(prediction: str, target: dict) -> str:
    """
    Classify prediction failure type.
    Rules applied in order: empty → refused → truncated → invalid_json
    → schema_mismatch → wrong_visual_type → none
    """
    # RULE 1: empty
    if prediction.strip() == "":
        return "empty"

    # RULE 2: refused — no "{" anywhere
    if "{" not in prediction:
        return "refused"

    # Try to parse
    try:
        parsed = json.loads(prediction)
        parse_ok = True
    except (json.JSONDecodeError, ValueError):
        parsed = None
        parse_ok = False

    # RULE 3: truncated — has "{" AND json.loads fails AND
    #          (last non-ws char != "}" OR brace counts unbalanced)
    if not parse_ok:
        stripped = prediction.rstrip()
        last_char = stripped[-1] if stripped else ""
        if last_char != "}" or prediction.count("{") != prediction.count("}"):
            return "truncated"
        # RULE 4: invalid_json — has "{", braces balance, still fails
        return "invalid_json"

    # RULE 5: schema_mismatch
    assert parsed is not None
    try:
        CanonicalVisual.model_validate(parsed)
        schema_ok = True
    except Exception:
        schema_ok = False

    vt = parsed.get("visual_type") if isinstance(parsed, dict) else None
    if not schema_ok or vt is None or vt == "":
        return "schema_mismatch"

    # RULE 6: wrong_visual_type
    target_vt = target.get("visual_type", "")
    if _norm(vt) != _norm(target_vt):
        return "wrong_visual_type"

    # RULE 7: none — all checks passed
    return "none"


# ---------------------------------------------------------------------------
# 5.2 Field-level scoring helpers
# ---------------------------------------------------------------------------

def _f1(pred_set: FrozenSet[str], tgt_set: FrozenSet[str]) -> float:
    """Set-based F1. Both empty → 1.0. One empty → 0.0."""
    if not pred_set and not tgt_set:
        return 1.0
    if not pred_set or not tgt_set:
        return 0.0
    tp = len(pred_set & tgt_set)
    if tp == 0:
        return 0.0
    precision = tp / len(pred_set)
    recall = tp / len(tgt_set)
    return 2 * precision * recall / (precision + recall)


def _jaccard(pred_set: FrozenSet[str], tgt_set: FrozenSet[str]) -> float:
    """Jaccard similarity. Both empty → 1.0. One empty → 0.0."""
    if not pred_set and not tgt_set:
        return 1.0
    if not pred_set or not tgt_set:
        return 0.0
    union = pred_set | tgt_set
    intersection = pred_set & tgt_set
    return len(intersection) / len(union)


def _table_f1(pred: dict, tgt: dict) -> float:
    pred_tables = _norm_set(pred.get("tables", []))
    tgt_tables = _norm_set(tgt.get("tables", []))
    return _f1(pred_tables, tgt_tables)


def _column_f1(pred: dict, tgt: dict) -> float:
    def col_keys(d: dict) -> FrozenSet[str]:
        cols = d.get("columns", [])
        keys = set()
        for c in cols:
            if isinstance(c, dict):
                t = _norm(c.get("table", ""))
                n = _norm(c.get("name", ""))
                keys.add(f"{t}.{n}")
        return frozenset(keys)

    return _f1(col_keys(pred), col_keys(tgt))


def _measure_jaccard(pred: dict, tgt: dict) -> float:
    def measure_names(d: dict) -> FrozenSet[str]:
        measures = d.get("measures", [])
        names = set()
        for m in measures:
            if isinstance(m, dict):
                names.add(_norm(m.get("name", "")))
            elif isinstance(m, str):
                names.add(_norm(m))
        return frozenset(names)

    return _jaccard(measure_names(pred), measure_names(tgt))


def _role_f1(pred: dict, tgt: dict) -> float:
    """
    Role match F1 (FIX 6 — strengthens partial_match_score).
    Normalize role key and each value. Match values as unordered sets per role.
    Overall score: mean per-role F1 across the union of role keys.
    Both empty → 1.0. One empty → 0.0.
    """
    pred_roles = pred.get("roles", {})
    tgt_roles = tgt.get("roles", {})
    if not isinstance(pred_roles, dict):
        pred_roles = {}
    if not isinstance(tgt_roles, dict):
        tgt_roles = {}

    if not pred_roles and not tgt_roles:
        return 1.0
    if not pred_roles or not tgt_roles:
        return 0.0

    all_keys = set(_norm(k) for k in pred_roles) | set(_norm(k) for k in tgt_roles)
    per_role_f1 = []
    for key in all_keys:
        pred_vals = frozenset(_norm(v) for v in pred_roles.get(key, []) or [])
        tgt_vals = frozenset(_norm(v) for v in tgt_roles.get(key, []) or [])
        per_role_f1.append(_f1(pred_vals, tgt_vals))
    return sum(per_role_f1) / len(per_role_f1)


def _filter_jaccard(pred: dict, tgt: dict) -> float:
    """
    Filter match Jaccard (FIX 6 — strengthens partial_match_score).
    Each filter represented as (field, type, frozenset(values)) tuple.
    Both empty → 1.0. One empty → 0.0.
    """
    def filter_tuples(d: dict) -> FrozenSet[tuple]:
        result = set()
        for f in d.get("filters", []):
            if isinstance(f, dict):
                field = _norm(f.get("field", ""))
                ftype = _norm(f.get("type", ""))
                vals = frozenset(_norm(v) for v in f.get("values", []))
                result.add((field, ftype, vals))
        return frozenset(result)

    return _jaccard(filter_tuples(pred), filter_tuples(tgt))
    """Count matching top-level style keys (secondary diagnostic, C-26)."""
    pred_style = pred.get("style", {})
    tgt_style = tgt.get("style", {})
    if not isinstance(pred_style, dict) or not isinstance(tgt_style, dict):
        return 0
    pred_keys = {_norm(k) for k in pred_style.keys()}
    tgt_keys = {_norm(k) for k in tgt_style.keys()}
    return len(pred_keys & tgt_keys)


def _exact_match(pred: dict, tgt: dict) -> bool:
    """
    Exact match: visual_type, title, tables, column keys,
    measure names, filter tuples all match as unordered sets.
    style and roles are NOT part of exact_match (Section 5.3).
    """
    # visual_type
    if _norm(pred.get("visual_type", "")) != _norm(tgt.get("visual_type", "")):
        return False
    # title
    if _norm(pred.get("title", "")) != _norm(tgt.get("title", "")):
        return False
    # tables
    if _norm_set(pred.get("tables", [])) != _norm_set(tgt.get("tables", [])):
        return False
    # columns — normalized "table.name" keys
    def col_key_set(d: dict) -> FrozenSet[str]:
        return frozenset(
            f"{_norm(c.get('table',''))}.{_norm(c.get('name',''))}"
            for c in d.get("columns", [])
            if isinstance(c, dict)
        )
    if col_key_set(pred) != col_key_set(tgt):
        return False
    # measures — normalized names
    def meas_name_set(d: dict) -> FrozenSet[str]:
        return frozenset(
            _norm(m.get("name", "")) if isinstance(m, dict) else _norm(m)
            for m in d.get("measures", [])
        )
    if meas_name_set(pred) != meas_name_set(tgt):
        return False
    # filters — (field, type, frozenset(values)) tuples
    def filter_set(d: dict) -> FrozenSet[tuple]:
        result = set()
        for f in d.get("filters", []):
            if isinstance(f, dict):
                field = _norm(f.get("field", ""))
                ftype = _norm(f.get("type", ""))
                vals = frozenset(_norm(v) for v in f.get("values", []))
                result.add((field, ftype, vals))
        return frozenset(result)
    if filter_set(pred) != filter_set(tgt):
        return False
    return True


# ---------------------------------------------------------------------------
# Public API — exactly two pure functions (R-11)
# ---------------------------------------------------------------------------

def score_sample(prediction: str, target: dict) -> dict:
    """
    Score a single prediction against its target.
    Pure, deterministic, no side effects.

    Returns a dict with all primary metrics, secondary diagnostics,
    and failure_type.
    """
    failure_type = _classify_failure(prediction, target)

    # Attempt to parse prediction for field-level scoring
    try:
        pred_parsed = json.loads(prediction)
        if not isinstance(pred_parsed, dict):
            pred_parsed = {}
        parse_ok = True
    except Exception:
        pred_parsed = {}
        parse_ok = False

    # Schema validation
    try:
        CanonicalVisual.model_validate(pred_parsed)
        schema_valid = True
    except Exception:
        schema_valid = False

    # visual_type accuracy
    pred_vt = pred_parsed.get("visual_type", "") or ""
    tgt_vt = target.get("visual_type", "") or ""
    vt_correct = int(_norm(pred_vt) == _norm(tgt_vt))

    # Field scores
    tbl_f1 = _table_f1(pred_parsed, target)
    col_f1 = _column_f1(pred_parsed, target)
    meas_j = _measure_jaccard(pred_parsed, target)
    role_f1 = _role_f1(pred_parsed, target)
    filt_j = _filter_jaccard(pred_parsed, target)

    # FIX 6: partial_match_score now uses 5 components (table, column, measure,
    # role, filter) instead of 3. This gives a more complete picture of whether
    # the canonical JSON is semantically correct, not just structurally present.
    # Weights: table(1) + column(2) + measure(2) + role(1) + filter(1) / 7
    # — columns and measures are weighted 2x because they carry the most
    #   semantic signal for Power BI visual correctness.
    partial = (tbl_f1 + 2 * col_f1 + 2 * meas_j + role_f1 + filt_j) / 7.0

    # exact_match
    exact = int(parse_ok and _exact_match(pred_parsed, target))

    # secondary diagnostics
    style_overlap = _style_key_overlap(pred_parsed, target)

    return {
        "failure_type": failure_type,
        "valid_json": int(parse_ok),
        "schema_valid": int(schema_valid),
        "visual_type_correct": vt_correct,
        "table_f1": round(tbl_f1, 6),
        "column_f1": round(col_f1, 6),
        "measure_accuracy": round(meas_j, 6),
        "role_f1": round(role_f1, 6),
        "filter_jaccard": round(filt_j, 6),
        "partial_match_score": round(partial, 6),
        "exact_match": exact,
        # secondary
        "style_key_overlap": style_overlap,
        "pred_parsed": pred_parsed,   # included for downstream use in score_file
    }


def score_file(results_path: Path) -> dict:
    """
    Aggregate scores from a per_sample_results.jsonl file.
    Pure, deterministic, no side effects.

    Returns aggregate metrics dict matching Section 5.3.
    """
    results_path = Path(results_path)
    rows = []
    with open(results_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    if not rows:
        return {"error": "empty_results_file", "n_samples": 0}

    n = len(rows)

    # Collect per-sample score dicts
    scores = []
    for row in rows:
        prediction = row.get("prediction", "")
        target = row.get("target_canonical", {})
        s = score_sample(prediction, target)
        scores.append(s)

    # Aggregate primary metrics
    valid_json_count = sum(s["valid_json"] for s in scores)
    schema_valid_count = sum(s["schema_valid"] for s in scores)
    vt_correct_count = sum(s["visual_type_correct"] for s in scores)
    exact_match_count = sum(s["exact_match"] for s in scores)

    table_f1_mean = sum(s["table_f1"] for s in scores) / n
    column_f1_mean = sum(s["column_f1"] for s in scores) / n
    measure_acc_mean = sum(s["measure_accuracy"] for s in scores) / n
    # FIX 6: aggregate the two new component scores
    role_f1_mean = sum(s["role_f1"] for s in scores) / n
    filter_jaccard_mean = sum(s["filter_jaccard"] for s in scores) / n
    partial_mean = sum(s["partial_match_score"] for s in scores) / n

    # Failure rate by type — all 7 types
    all_failure_types = ["empty", "refused", "truncated", "invalid_json",
                         "schema_mismatch", "wrong_visual_type", "none"]
    failure_counts: Dict[str, int] = {ft: 0 for ft in all_failure_types}
    for s in scores:
        ft = s["failure_type"]
        if ft in failure_counts:
            failure_counts[ft] += 1
        else:
            failure_counts[ft] = 1

    failure_rate_by_type = {
        ft: {"count": failure_counts.get(ft, 0),
             "pct": round(failure_counts.get(ft, 0) / n * 100, 2)}
        for ft in all_failure_types
    }

    # Secondary diagnostics
    style_overlap_mean = sum(s["style_key_overlap"] for s in scores) / n

    return {
        "n_samples": n,
        "valid_json_rate": round(valid_json_count / n, 6),
        "schema_match_rate": round(schema_valid_count / n, 6),
        "visual_type_accuracy": round(vt_correct_count / n, 6),
        "table_match_f1": round(table_f1_mean, 6),
        "column_match_f1": round(column_f1_mean, 6),
        "measure_match_accuracy": round(measure_acc_mean, 6),
        # FIX 6: role_f1 and filter_jaccard now aggregated and returned
        "role_match_f1": round(role_f1_mean, 6),
        "filter_match_jaccard": round(filter_jaccard_mean, 6),
        "exact_match_rate": round(exact_match_count / n, 6),
        "partial_match_score": round(partial_mean, 6),
        "failure_rate_by_type": failure_rate_by_type,
        # secondary
        "style_key_overlap_mean": round(style_overlap_mean, 4),
    }
