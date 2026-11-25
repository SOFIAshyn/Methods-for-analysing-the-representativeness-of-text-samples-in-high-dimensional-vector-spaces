"""Assign reserve/control categories using the CRAG-only classifier."""
from __future__ import annotations

from collections import Counter

import numpy as np

from .data import classify_records, fit_crag_classifier


def classify_pool(control_rows: list[dict], candidate_rows: list[dict], seed: int = 42):
    """Fit on CRAG only; return labeled control/candidates and model metadata."""
    clf, meta = fit_crag_classifier(seed)
    tau = meta["confidence_threshold"]
    control = classify_records(clf, control_rows, tau)
    candidates = classify_records(clf, candidate_rows, tau)
    meta["control_class_counts"] = dict(Counter(r["class"] for r in control))
    meta["candidate_class_counts"] = dict(Counter(r["class"] for r in candidates))
    return control, candidates, meta
