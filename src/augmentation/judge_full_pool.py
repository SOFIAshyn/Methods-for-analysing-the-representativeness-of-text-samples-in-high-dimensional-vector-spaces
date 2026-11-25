"""Judge RAG-suitability for every gap-pool candidate across the three splits.

Reads meta.gap_pool_ids from the three completed cluster runs, merges verdicts
already stored in selected_queries_rag_judged.json, judges the remainder, and
saves to data/processed/gap_pool_rag_judged.json. Reuses the same system
prompt and parsing as judge_selected_queries.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from augmentation.judge_selected_queries import (  # noqa: E402
    judge_batch, load_query_text, parse_judgment,
)

SPLITS = [43, 44, 45]
OUT = ROOT / "data" / "processed" / "gap_pool_rag_judged.json"
MODEL = "claude-opus-5-5"


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--max-cost-usd", type=float, default=15.0)
    args = parser.parse_args()

    pools = {}
    for s in SPLITS:
        meta = json.loads((ROOT / f"report/augmentation_common_clusters_v2_split{s}/results.json")
                          .read_text(encoding="utf-8"))["meta"]
        pools[s] = meta["gap_pool_ids"]
    union = sorted({i for ids in pools.values() for i in ids})

    prev = {}
    if OUT.exists():
        prev = json.loads(OUT.read_text(encoding="utf-8")).get("judgments", {})
    # Also reuse verdicts from the selections judge file.
    sel_file = ROOT / "data/processed/selected_queries_rag_judged.json"
    if sel_file.exists():
        prev.update(json.loads(sel_file.read_text(encoding="utf-8")).get("judgments", {}))

    text_by_id = load_query_text()
    pending = [i for i in union if i not in prev and i in text_by_id]
    unresolvable = [i for i in union if i not in prev and i not in text_by_id]
    print(f"union pool {len(union)}; reused {len(union) - len(pending) - len(unresolvable)}; "
          f"to judge {len(pending)}; unresolvable {len(unresolvable)}")
    est = len(pending) * (600 * 4.00 + 80 * 20.00) / 1e6
    print(f"estimated cost ${est:.2f}")
    if not args.run:
        return

    import anthropic  # noqa: PLC0415
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise RuntimeError("ANTHROPIC_API_KEY required")
    judgments, spent = judge_batch([text_by_id[i] for i in pending], args.max_cost_usd)
    merged = dict(prev)
    for qid, j in zip(pending, judgments):
        merged[qid] = j
    OUT.write_text(json.dumps({
        "schema_version": 1, "model": MODEL,
        "status": "llm_triage_not_human_validation",
        "cost_this_run_usd": round(spent, 4),
        "judgments": merged,
        "pool_sizes": {str(s): len(v) for s, v in pools.items()},
    }, indent=2), encoding="utf-8")
    verdicts = [merged[i].get("verdict") for i in union if i in merged]
    for v in ("suitable", "borderline", "unsuitable", "parse_error"):
        print(f"{v}: {verdicts.count(v)}")
    print(f"saved {OUT} (${spent:.2f})")


if __name__ == "__main__":
    main()
