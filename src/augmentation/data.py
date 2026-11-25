"""Build a leakage-resistant LMSYS reserve, classifying only with CRAG-trained LR."""
from __future__ import annotations

import ast
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
RAW_CSV = ROOT / "data" / "raw" / "chatbot_arena.csv"
CRAG_FILE = PROCESSED / "crag_domain_open_ai_embeddings_subclass.json"
ANALYSIS_FILE = PROCESSED / "chatbot_arena_open_ai_embeddings_sample3000_subclass_en.json"
EMB_COL = "open_ai_embeddings"
DEFAULT_INTERIM = ROOT / "data" / "interim" / "augmentation"
SEED = 42


def norm_text(text: str) -> str:
    return " ".join(str(text).casefold().split())


def text_id(text: str) -> str:
    return hashlib.sha256(norm_text(text).encode("utf-8")).hexdigest()


def parse_conversation(value: object) -> list[dict]:
    if not isinstance(value, str):
        return []
    try:
        parsed = ast.literal_eval(value)
        return parsed if isinstance(parsed, list) else []
    except (SyntaxError, ValueError):
        # Chatbot Arena CSV sometimes omits commas/newlines between dicts.
        try:
            cleaned = re.sub(r"\}\s*\n\s*\{", "}, {", value.strip())
            parsed = ast.literal_eval(cleaned)
            return parsed if isinstance(parsed, list) else []
        except (SyntaxError, ValueError):
            return []


def extract_first_user(value: object) -> str | None:
    for message in parse_conversation(value):
        if isinstance(message, dict) and message.get("role") == "user":
            text = message.get("content")
            return text.strip() if isinstance(text, str) and text.strip() else None
    return None


def load_crag() -> tuple[np.ndarray, np.ndarray, list[str]]:
    rows = json.loads(CRAG_FILE.read_text())
    X = np.vstack([np.asarray(row[EMB_COL], dtype=np.float32) for row in rows])
    y = np.asarray([str(row["class"]).lower() for row in rows])
    return X, y, [row["query"] for row in rows]


def load_previously_sampled_ids() -> set[str]:
    # Exclude all records in the original 2,994-row random sample, including
    # the 84 later dropped by English filtering. Use subclass_en for analysis U.
    sampled_file = PROCESSED / "chatbot_arena_open_ai_embeddings_sample3000.json"
    rows = json.loads(sampled_file.read_text())
    return {text_id(row["query"]) for row in rows}


def is_english(text: str) -> bool:
    """Same decision rule as filter_english_only.py, seeded for repeatability."""
    if not isinstance(text, str) or not text.strip():
        return False
    s = text.strip()
    ascii_ratio = sum(ord(ch) < 128 for ch in s) / max(len(s), 1)
    if ascii_ratio >= 0.95:
        return True
    try:
        from langdetect import DetectorFactory, LangDetectException, detect
    except ImportError as exc:
        raise RuntimeError("Install langdetect to reproduce the existing English filter: .venv/bin/python -m pip install langdetect") from exc
    DetectorFactory.seed = 0
    try:
        return detect(s) == "en"
    except LangDetectException:
        return False


def load_reserve(interim: Path = DEFAULT_INTERIM) -> tuple[list[dict], dict]:
    """Return unique English first-user texts outside prior analysis and CRAG.

    The split registry records raw question ids, language, and exclusions.
    All records with the same normalized text collapse to one unit; since raw
    processed query files have lost question_id, raw CSV rows are the source of
    provenance for the reserve.
    """
    if not interim.is_dir():
        raise FileNotFoundError(
            f"Intermediate directory does not exist: {interim}. Create it explicitly before the experiment."
        )
    df = pd.read_csv(RAW_CSV, usecols=["question_id", "conversation_a", "language"])
    analysis_ids = load_previously_sampled_ids()
    crag_texts = {text_id(row["query"]) for row in json.loads((PROCESSED / "crag_domain_query.json").read_text())}

    records: dict[str, dict] = {}
    counts = Counter()
    for row in df.itertuples(index=False):
        qid = str(row.question_id)
        language = str(row.language)
        query = extract_first_user(row.conversation_a)
        if not query:
            counts["unparsed_or_no_user_query"] += 1
            continue
        tid = text_id(query)
        # First apply source-level exclusion, independent of row order: if the
        # same normalized text appeared in the prior sample/CRAG, exclude it.
        if tid in analysis_ids:
            counts["already_in_analysis_sample"] += 1
            continue
        if tid in crag_texts:
            counts["exact_crag_overlap"] += 1
            continue
        # Apply the same text-level rule used for the prior analysis sample.
        if not is_english(query):
            counts["non_english"] += 1
            continue
        item = records.setdefault(tid, {
            "text_id": tid,
            "query": query,
            "raw_language": language,
            "question_ids": [],
            "source_rows": [],
        })
        if qid not in item["question_ids"]:
            item["question_ids"].append(qid)
        counts["eligible_raw_rows"] += 1

    reserve = [records[k] for k in sorted(records)]
    registry = {
        "seed": SEED,
        "raw_csv": str(RAW_CSV.relative_to(ROOT)),
        "analysis_input": str(ANALYSIS_FILE.relative_to(ROOT)),
        "crag_input": str(CRAG_FILE.relative_to(ROOT)),
        "selection_unit": "unique normalized first-user text",
        "language_rule": "same text-level filter as prior pipeline; source language retained for audit",
        "exact_dedup_rule": "casefold + collapse whitespace + SHA-256",
        "prior_analysis_texts": len(analysis_ids),
        "reserve_eligible_unique_texts": len(reserve),
        "counts": dict(counts),
        "reserve_index": [{"text_id": r["text_id"], "question_ids": r["question_ids"],
                            "raw_language": r["raw_language"]} for r in reserve],
    }
    return reserve, registry


def reserve_sample(reserve: list[dict], n_embed: int,
                   seed: int = SEED) -> list[dict]:
    """Reproducibly sample the reserve before a global dedup and role split."""
    rng = np.random.default_rng(seed)
    n = min(n_embed, len(reserve))
    order = rng.permutation(len(reserve))[:n]
    return [reserve[int(i)] for i in order]


def deduplicate_embedded_pool(rows: list[dict], vectors: np.ndarray,
                              crag_vectors: np.ndarray, cosine_threshold: float = 0.95):
    """Remove near-duplicates to CRAG and within reserve, before control split.

    Deterministic greedy filter; no access to U, control labels, or candidate roles.
    """
    X = np.asarray(vectors, dtype=np.float32)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    G = np.asarray(crag_vectors, dtype=np.float32)
    G = G / np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-12)
    kept_rows, kept_vectors, excluded = [], [], []
    for row, vector in zip(rows, X):
        max_gold = float((G @ vector).max()) if len(G) else -1.0
        if max_gold >= cosine_threshold:
            excluded.append({"text_id": row["text_id"], "reason": "near_duplicate_to_G", "max_cosine": max_gold})
            continue
        if kept_vectors:
            max_prior = float((np.asarray(kept_vectors) @ vector).max())
            if max_prior >= cosine_threshold:
                excluded.append({"text_id": row["text_id"], "reason": "near_duplicate_within_reserve", "max_cosine": max_prior})
                continue
        kept_rows.append(row)
        kept_vectors.append(vector)
    return kept_rows, np.asarray(kept_vectors, dtype=np.float32).reshape((-1, X.shape[1])), excluded


def fit_crag_classifier(seed: int = SEED) -> tuple[LogisticRegression, dict]:
    """CV-select confidence threshold using CRAG only; then fit full CRAG LR."""
    X, y, _ = load_crag()
    class_counts = Counter(y)
    # Classes with <5 examples cannot support stratified 5-fold evaluation.
    # Exclude these rare classes from the exploratory LR classifier and report them.
    eligible = {c for c, count in class_counts.items() if count >= 5}
    mask = np.asarray([label in eligible for label in y])
    X_fit, y_fit = X[mask], y[mask]
    min_count = min(Counter(y_fit).values())
    n_splits = 5
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)
    scores = cross_val_score(clf, X_fit, y_fit, cv=cv, scoring="accuracy", n_jobs=1)
    # Calibrate uncertainty using only OOF predictions for eligible CRAG classes.
    from sklearn.model_selection import cross_val_predict
    oof = cross_val_predict(clf, X_fit, y_fit, cv=cv, method="predict_proba", n_jobs=1)
    classes = np.unique(y_fit)
    pred = classes[oof.argmax(axis=1)]
    confidence = oof.max(axis=1)
    thresholds = sorted(set([0.0, *np.quantile(confidence, np.linspace(0.05, .95, 19)).tolist()]))
    choices = []
    for tau in thresholds:
        accepted = confidence >= tau
        if accepted.sum() == 0:
            continue
        accuracy = float(np.mean(pred[accepted] == y_fit[accepted]))
        coverage = float(accepted.mean())
        if accuracy >= 0.90 and coverage >= 0.50:
            choices.append((tau, coverage, accuracy))
    tau, coverage, accepted_acc = min(choices, key=lambda x: x[0]) if choices else (1.01, 0.0, float("nan"))
    clf.fit(X_fit, y_fit)
    return clf, {
        "classes": classes.tolist(),
        "excluded_rare_classes": {c: count for c, count in class_counts.items() if c not in eligible},
        "n_classifier_train": int(mask.sum()),
        "n_splits": n_splits,
        "cv_accuracy_mean": float(scores.mean()),
        "cv_accuracy_std": float(scores.std()),
        "min_class_count": int(min_count),
        "confidence_threshold": float(tau),
        "oof_accepted_coverage": coverage,
        "oof_accepted_accuracy": accepted_acc,
        "threshold_rule": "5-fold OOF on CRAG classes with >=5 examples; minimum max-probability threshold with accuracy >= 0.90 and coverage >= 0.50; CRAG-only",
    }


def classify_records(clf: LogisticRegression, rows: list[dict], tau: float) -> list[dict]:
    if not rows:
        return []
    X = np.vstack([np.asarray(row[EMB_COL], dtype=np.float32) for row in rows])
    probs = clf.predict_proba(X)
    labels = clf.classes_[probs.argmax(axis=1)]
    confidence = probs.max(axis=1)
    out = []
    for row, label, conf, probability in zip(rows, labels, confidence, probs):
        out.append({
            **row,
            "class": str(label) if conf >= tau else "uncertain",
            "predicted_class": str(label),
            "class_confidence": float(conf),
            "class_probabilities": {str(c): float(p) for c, p in zip(clf.classes_, probability)},
        })
    return out
