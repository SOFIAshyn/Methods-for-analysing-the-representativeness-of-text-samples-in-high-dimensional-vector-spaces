"""Embedding-only stage for the reserve-based LMSYS augmentation experiment.

This command DOES NOT classify, select, or evaluate additions. It only:
  1) builds the eligible reserve (English filter + exact dedup/exclusions),
  2) reproducibly samples up to N records,
  3) verifies that the API embedding model matches cached CRAG/analysis vectors,
  4) embeds and checkpoints the sample in a resumable NPZ cache.

Run from repository root:
    .venv/bin/python src/augmentation/embed_reserve.py --n-embed 4000 --seed 42

The OpenAI key is read from OPENAI_API_KEY (e.g. source .env); it is never
printed or written to the generated registry.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

try:
    from .data import DEFAULT_INTERIM, SEED, load_reserve, reserve_sample
    from .embedding import (MODEL, embed_records, validate_cache_compatibility,
                        validate_model_compatibility)
except ImportError:  # python src/augmentation/embed_reserve.py
    from data import DEFAULT_INTERIM, SEED, load_reserve, reserve_sample
    from embedding import MODEL, embed_records, validate_cache_compatibility, validate_model_compatibility

ROOT = Path(__file__).resolve().parents[2]
CRAG_PATH = ROOT / "data/processed/crag_domain_open_ai_embeddings_subclass.json"
ANALYSIS_PATH = ROOT / "data/processed/chatbot_arena_open_ai_embeddings_sample3000_subclass_en.json"
CACHE_PATH = DEFAULT_INTERIM / "reserve_embeddings.npz"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-embed", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--interim", type=Path, default=DEFAULT_INTERIM)
    parser.add_argument("--cache", type=Path, default=CACHE_PATH)
    parser.add_argument("--check-only", action="store_true",
                        help="Check model compatibility and build sample registry, but do not embed the reserve.")
    args = parser.parse_args()

    if args.n_embed <= 20:
        raise SystemExit("--n-embed must be >20 to leave enough rows after the compatibility check.")
    if not args.interim.is_dir():
        raise SystemExit(f"Intermediate directory must already exist: {args.interim}")
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set. Load a newly rotated key into the environment; key is never printed.")
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise SystemExit("Install dependency: .venv/bin/python -m pip install openai") from exc

    reserve, registry = load_reserve(args.interim)
    if args.n_embed > len(reserve):
        print(f"Requested {args.n_embed}; eligible reserve is {len(reserve)}. Using all eligible records.")
    sample = reserve_sample(reserve, args.n_embed, args.seed)
    if len(sample) <= 20:
        raise SystemExit(f"Eligible sample too small for model check: n={len(sample)}")

    crag = json.loads(CRAG_PATH.read_text())
    analysis = json.loads(ANALYSIS_PATH.read_text())
    cache_exists = args.cache.exists()
    if cache_exists:
        check_path = args.interim / "embedding_model_check.json"
        check = validate_cache_compatibility(args.cache, sample, check_path=check_path)
        print(f"Verified existing cache: model={check['model']}; vectors={check['n_vectors']}; migrated={check['migrated']}")
        client = None
    else:
        client = OpenAI()
        check = validate_model_compatibility(client, crag, analysis, n_check=20, threshold=0.999)
        print(f"Model check passed: model={check['model']}; min cosine={check['min_cosine']:.6f}; mean={check['mean_cosine']:.6f}")

    # The registry records sample membership and source question IDs but excludes
    # query text, vectors, credentials, and the key itself.
    registry.update({
        "seed": args.seed,
        "embedding_model": MODEL,
        "n_embed_requested": args.n_embed,
        "n_embed_actual": len(sample),
        "sample_text_ids": [r["text_id"] for r in sample],
        "sample_records": [{"text_id": r["text_id"], "question_ids": r["question_ids"],
                            "raw_language": r["raw_language"]} for r in sample],
        "model_check": check,
    })
    registry_path = args.interim / "embedding_reserve_registry.json"
    registry_path.write_text(json.dumps(registry, indent=2, ensure_ascii=False))
    print(f"Eligible reserve={len(reserve)}; sample={len(sample)}; registry={registry_path}")
    if args.check_only:
        print("--check-only set: no reserve embedding API calls were made.")
        return

    embedded = embed_records(sample, args.cache, model=MODEL, client=client,
                             cache_verified=cache_exists)
    print(f"Embedded/cache verified {len(embedded)} reserve texts ({len(embedded[0]['open_ai_embeddings'])} dims)")
    print(f"Resumable cache: {args.cache}")
    print("Embedding stage complete; selection/evaluation were not run.")


if __name__ == "__main__":
    main()
