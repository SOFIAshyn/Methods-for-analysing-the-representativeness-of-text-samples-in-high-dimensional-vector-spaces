"""OpenAI embedding generation with model-equivalence check and resumable cache."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

MODEL = "text-embedding-3-small"
DIM = 1536
BATCH_SIZE = 100


def _load_cache(path: Path, model: str = MODEL, allow_verified_legacy: bool = False) -> tuple[dict[str, list[float]], bool]:
    """Load cache; legacy metadata-free caches require a separate model check."""
    if not path.exists():
        return {}, False
    with np.load(path, allow_pickle=False) as payload:
        ids = payload["text_ids"].tolist()
        vectors = np.asarray(payload["vectors"], dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != DIM or len(ids) != len(vectors):
            raise RuntimeError(f"Embedding cache vectors/IDs have invalid shape in {path}")
        if not np.isfinite(vectors).all():
            raise RuntimeError(f"Embedding cache has non-finite vector values: {path}")
        legacy = "model" not in payload.files or "dimensions" not in payload.files
        if legacy:
            if not allow_verified_legacy:
                raise RuntimeError(
                    f"Embedding cache lacks model metadata: {path}. Run the 20-record model-compatibility check, "
                    "then call embed_records(..., cache_verified=True) to adopt the cache."
                )
        else:
            cached_model = str(payload["model"].item())
            if cached_model != model:
                raise RuntimeError(f"Embedding cache model is {cached_model}, requested {model}; use a separate cache path.")
            dims = int(payload["dimensions"].item())
            if dims != DIM:
                raise RuntimeError(f"Embedding cache dimension metadata mismatch in {path}")
    if len(set(map(str, ids))) != len(ids):
        raise RuntimeError(f"Embedding cache has duplicate text IDs: {path}")
    return {str(i): v.tolist() for i, v in zip(ids, vectors)}, legacy


def _save_cache(path: Path, cache: dict[str, list[float]], model: str = MODEL) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ids = sorted(cache)
    vectors = np.asarray([cache[i] for i in ids], dtype=np.float32)
    temp = path.with_name(path.stem + ".tmp" + path.suffix)
    np.savez_compressed(temp, text_ids=np.asarray(ids), vectors=vectors,
                        model=np.asarray(model), dimensions=np.asarray(DIM))
    temp.replace(path)


def embed_raw(client, texts: list[str], model: str = MODEL, batch_size: int = BATCH_SIZE) -> np.ndarray:
    vectors = []
    for start in range(0, len(texts), batch_size):
        response = client.embeddings.create(
            model=model,
            input=texts[start:start + batch_size],
            dimensions=DIM,
        )
        data = sorted(response.data, key=lambda item: item.index)
        vectors.extend(np.asarray(item.embedding, dtype=np.float32) for item in data)
    matrix = np.vstack(vectors) if vectors else np.empty((0, DIM), dtype=np.float32)
    if matrix.shape[1] != DIM:
        raise ValueError(f"Expected {DIM}-D embeddings, got {matrix.shape}")
    return matrix


def validate_model_compatibility(client, crag_rows: list[dict], analysis_rows: list[dict],
                                 n_check: int = 20, threshold: float = 0.999) -> dict:
    """Re-embed 20 existing texts; require cosine against cached vectors >= threshold."""
    rows = crag_rows[:n_check // 2] + analysis_rows[:n_check - n_check // 2]
    texts = [r["query"] for r in rows]
    stored = np.asarray([r["open_ai_embeddings"] for r in rows], dtype=np.float32)
    fresh = embed_raw(client, texts)
    stored /= np.linalg.norm(stored, axis=1, keepdims=True).clip(1e-12)
    fresh /= np.linalg.norm(fresh, axis=1, keepdims=True).clip(1e-12)
    cos = np.sum(stored * fresh, axis=1)
    result = {"model": MODEL, "n_check": len(rows), "min_cosine": float(cos.min()),
              "mean_cosine": float(cos.mean()), "threshold": threshold,
              "passed": bool(float(cos.min()) >= threshold)}
    if not result["passed"]:
        raise RuntimeError(
            "Embedding model compatibility check FAILED: min cosine "
            f"{result['min_cosine']:.6f} < {threshold}. Stop: do not mix vectors."
        )
    return result


def validate_cache_compatibility(cache_path: Path, records: list[dict],
                                 check_path: Path | None = None,
                                 threshold: float = 0.999) -> dict:
    """Validate a legacy cache against saved 20-vector check and atomically migrate metadata.

    The check record must match the selected sample IDs recorded in the
    reserve registry. This path performs no API calls.
    """
    check_path = check_path or cache_path.with_name("embedding_model_check.json")
    if not check_path.exists():
        raise RuntimeError(f"No saved model compatibility check at {check_path}; cannot adopt legacy cache.")
    check = json.loads(check_path.read_text())
    if not check.get("passed") or check.get("model") != MODEL or check.get("n_check", 0) < 20:
        raise RuntimeError("Saved model compatibility check is missing, failed, or for another model.")
    cache, legacy = _load_cache(cache_path, model=MODEL, allow_verified_legacy=True)
    expected_ids = {r["text_id"] for r in records}
    if set(cache) != expected_ids:
        raise RuntimeError("Cached vector IDs do not exactly match selected reserve IDs; refusing migration.")
    if not legacy:
        return {"model": MODEL, "n_vectors": len(cache), "migrated": False,
                "model_check_min_cosine": check["min_cosine"]}
    _save_cache(cache_path, cache, model=MODEL)
    return {"model": MODEL, "n_vectors": len(cache), "migrated": True,
            "model_check_min_cosine": check["min_cosine"]}


def embed_records(records: list[dict], cache_path: Path, model: str = MODEL,
                  batch_size: int = BATCH_SIZE, client=None,
                  cache_verified: bool = False) -> list[dict]:
    """Embed/cache missing records; legacy caches need a passed model check.

    If cache_verified=True, the caller asserts it just passed
    validate_model_compatibility against the exact same deployed model.
    """
    cache, legacy = _load_cache(cache_path, model=model, allow_verified_legacy=cache_verified)
    if legacy and cache_verified:
        _save_cache(cache_path, cache, model=model)
    missing = [r for r in records if r["text_id"] not in cache]
    if missing and client is None:
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is required; its value will not be printed.")
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("Install with `.venv/bin/python -m pip install openai`.") from exc
        client = OpenAI()

    if missing:
        for start in range(0, len(missing), batch_size):
            batch = missing[start:start + batch_size]
            last_error = None
            for attempt in range(6):
                try:
                    matrix = embed_raw(client, [r["query"] for r in batch], model, batch_size=len(batch))
                    for record, vector in zip(batch, matrix):
                        cache[record["text_id"]] = vector.tolist()
                    last_error = None
                    break
                except Exception as exc:
                    last_error = exc
                    time.sleep(min(2 ** attempt, 30))
            _save_cache(cache_path, cache, model=model)
            if last_error is not None:
                raise RuntimeError(f"Embedding batch starting at {start} failed; cache checkpoint saved") from last_error
            print(f"embedded {min(start + len(batch), len(missing))}/{len(missing)} missing records")

    out = []
    for record in records:
        vector = cache.get(record["text_id"])
        if vector is None or len(vector) != DIM:
            raise ValueError(f"Missing/invalid {DIM}-D vector for {record['text_id']}")
        out.append({**record, "open_ai_embeddings": vector})
    return out
