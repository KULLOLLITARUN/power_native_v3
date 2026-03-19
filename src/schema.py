"""
src/schema.py — Canonical target schema (Section 4).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel


class ColumnRef(BaseModel):
    table: str
    name: str
    role: str


class MeasureRef(BaseModel):
    name: str
    expression: Optional[str] = None  # None and missing are identical


class FilterRef(BaseModel):
    field: str
    type: str
    values: List[Any]


class CanonicalVisual(BaseModel):
    visual_type: str                   # required, never null or empty
    title: str                         # required, use "" if blank
    tables: List[str]                  # deduplicated, order-preserved
    columns: List[ColumnRef]           # dimension columns only, not measures
    measures: List[MeasureRef]         # all measures including implicit ones
    roles: Dict[str, List[str]]        # role -> ["table.column", ...]
    filters: List[FilterRef]           # active filters only
    style: Dict[str, Any]              # diagnostic only — see C-26
