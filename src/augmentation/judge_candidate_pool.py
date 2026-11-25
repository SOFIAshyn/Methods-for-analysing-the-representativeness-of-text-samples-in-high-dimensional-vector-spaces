"""Count the exact gap-pool candidate IDs needing RAG-suitability verdicts.

The suitability-filtered re-run needs a verdict for every gap-pool candidate
per split. Full pool ID lists are stored in each run's meta.gap_pool_ids;
this script reports the union across splits and how many are already judged,
so the incremental judge cost is known before any API calls.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
JUDGED = ROOT / "data" / "processed" / "selected_queries_rag_judged.json"
SPLIT_RESULTS = {
    43: ROOT / "report/augmentation_common_clusters_v2_split43/results.json",
    44: ROOT / "report/augmentation_common_clusters_v2_split44/results.json",
    45: ROOT / "report/augmentation_common_clusters_v2_split45/results.json",
}


def load_gap_pools() -> dict[int, list[str]]:
    pools = {}
    for seed, path in SPLIT_RESULTS.items():
        meta = json.loads(path.read_text(encoding="utf-8"))["meta"]
        pools[seed] = list(meta["gap_pool_ids"])
    return pools


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args = parser.parse_args()
    pools = load_gap_pools()
    union = sorted({i for ids in pools.values() for i in ids})
    judged = set(json.loads(JUDGED.read_text(encoding="utf-8")).get("judgments", {}))
    pending = [i for i in union if i not in judged]
    print(f"gap pool sizes: {{s: len(v) for s, v in pools.items()}}", )
    for s, ids in sorted(pools.items()):
        print(f"  split {s}: {len(ids)} candidates")
    print(f"union across splits: {len(union)}; already judged: {len(union) - len(pending)}; to judge: {len(pending)}")
    est = len(pending) * (600 * 4.00 + 80 * 20.00) / 1e6
    print(f"estimated additional cost: ${est:.2f}")


if __name__ == "__main__":
    main()
