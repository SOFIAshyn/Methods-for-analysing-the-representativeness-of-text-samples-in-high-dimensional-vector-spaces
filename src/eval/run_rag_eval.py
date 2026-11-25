"""Stage 10: RAG evaluation harness.

Evaluates a RAG system against one or more benchmark partitions:
    - gold_original/      (CRAG, frozen)
    - gold_adapted/       (drift-aware additions, validated)
    - holdout/            (untouched tracing-like slice)

The target RAG is loaded from a config file (Python dotted path) and must
expose a single function:

    rag(query: str) -> dict
        with keys: 'answer' (str), 'retrieved' (list[{'url': str, 'text': str}])

Metrics:
    retrieval: recall@k, MRR, NDCG@k
    answer:    correctness (LLM-judge if ANTHROPIC_API_KEY else string match),
               hallucination rate, unsupported-answer rate
    per-class breakdown for every metric.

Usage:
    python3 src/eval/run_rag_eval.py \
        --config configs/rag_baseline.json \
        --benchmark data/processed/adapted_gold_validated.json \
        --partition adapted
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Callable

# Repo root on sys.path so configs can refer to "src.eval.rag_dummy" etc.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


# ---------------------------------------------------------------------------
# Benchmark loading
# ---------------------------------------------------------------------------

def load_benchmark(path: Path) -> list[dict]:
    """Accepts either:
       - drift pipeline output (validated.json: list of decisions with .fields), or
       - CRAG-style flat list (each item has query/answer/sources/class)."""
    data = json.loads(path.read_text())
    items: list[dict] = []
    for r in data:
        if "fields" in r and "verdict" in r:
            if r.get("verdict") != "approve":
                continue
            f = r["fields"]
            items.append({
                "id": r["id"],
                "query": f["query"],
                "answer": f["expected_answer"],
                "sources": f.get("sources", []),
                "class": f.get("class", "open"),
            })
        else:
            items.append({
                "id": r.get("id") or r.get("query", "")[:60],
                "query": r["query"],
                "answer": r.get("answer", r.get("expected_answer", "")),
                "sources": r.get("sources", []),
                "class": r.get("class") or r.get("domain") or "open",
            })
    return items


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _retrieved_urls(retrieved: list[dict]) -> list[str]:
    return [r.get("url", "") for r in retrieved]


def recall_at_k(gold_urls: list[str], retrieved: list[dict], k: int) -> float:
    if not gold_urls:
        return float("nan")
    top = set(_retrieved_urls(retrieved)[:k])
    return float(any(u in top for u in gold_urls))


def mrr(gold_urls: list[str], retrieved: list[dict]) -> float:
    if not gold_urls:
        return float("nan")
    gold = set(gold_urls)
    for rank, url in enumerate(_retrieved_urls(retrieved), start=1):
        if url in gold:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(gold_urls: list[str], retrieved: list[dict], k: int) -> float:
    if not gold_urls:
        return float("nan")
    gold = set(gold_urls)
    dcg = 0.0
    for rank, url in enumerate(_retrieved_urls(retrieved)[:k], start=1):
        rel = 1.0 if url in gold else 0.0
        dcg += rel / math.log2(rank + 1)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(gold), k) + 1))
    return dcg / ideal if ideal > 0 else 0.0


# ---------------------------------------------------------------------------
# Answer-quality metrics
# ---------------------------------------------------------------------------

def normalize_text(s: str) -> set[str]:
    return set("".join(ch.lower() if ch.isalnum() or ch.isspace() else " " for ch in s).split())


def correctness_lexical(expected: str, actual: str) -> float:
    """Token-overlap F1 — cheap fallback when no LLM judge."""
    e, a = normalize_text(expected), normalize_text(actual)
    if not e or not a:
        return 0.0
    p = len(e & a) / len(a)
    r = len(e & a) / len(e)
    return 2 * p * r / (p + r) if (p + r) else 0.0


def llm_judge(client, expected: str, actual: str, query: str) -> dict:
    """Returns {correctness: 0..1, hallucinated: bool, unsupported: bool}."""
    msg = client.messages.create(
        model="claude-opus-4-7",
        max_tokens=300,
        system=(
            "You are a strict grader for a RAG eval. Given the question, the expected "
            "answer, and the actual answer, reply with ONLY a JSON object: "
            "{\"correctness\": float 0..1, \"hallucinated\": bool, \"unsupported\": bool, "
            "\"notes\": str}. hallucinated = states a verifiable fact that contradicts the "
            "expected answer. unsupported = makes claims neither in the expected answer "
            "nor inferable from it. correctness = semantic match to expected (1 = perfect)."
        ),
        messages=[{"role": "user", "content": (
            f"Question: {query}\nExpected: {expected}\nActual: {actual}"
        )}],
    )
    text = "".join(b.text for b in msg.content if hasattr(b, "text")).strip()
    if text.startswith("```"):
        text = text.strip("`").split("\n", 1)[1].rsplit("```", 1)[0]
    return json.loads(text)


# ---------------------------------------------------------------------------
# RAG loader
# ---------------------------------------------------------------------------

def load_rag(config: dict) -> Callable[[str], dict]:
    """Config example:
       {"module": "my_rag.baseline", "callable": "answer_query"}
    """
    mod = importlib.import_module(config["module"])
    fn = getattr(mod, config["callable"])
    return fn


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def evaluate(items: list[dict], rag: Callable[[str], dict], use_llm_judge: bool,
             k_values: list[int]) -> dict:
    client = None
    if use_llm_judge:
        import anthropic
        client = anthropic.Anthropic()

    rows = []
    for i, item in enumerate(items):
        try:
            resp = rag(item["query"])
        except Exception as exc:
            print(f"  [{i}] rag() raised {exc}; skipping", file=sys.stderr)
            continue
        retrieved = resp.get("retrieved", [])
        actual_answer = resp.get("answer", "")
        gold_urls = [s.get("url", "") for s in item.get("sources", []) if s.get("url")]

        row = {
            "id": item["id"],
            "class": item["class"],
            "mrr": mrr(gold_urls, retrieved),
        }
        for k in k_values:
            row[f"recall@{k}"] = recall_at_k(gold_urls, retrieved, k)
            row[f"ndcg@{k}"]   = ndcg_at_k(gold_urls, retrieved, k)

        if use_llm_judge:
            try:
                j = llm_judge(client, item["answer"], actual_answer, item["query"])
                row["correctness"]     = float(j.get("correctness", 0.0))
                row["hallucinated"]    = float(bool(j.get("hallucinated")))
                row["unsupported"]     = float(bool(j.get("unsupported")))
            except Exception as exc:
                print(f"  [{i}] llm_judge failed ({exc}); falling back to lexical", file=sys.stderr)
                row["correctness"]     = correctness_lexical(item["answer"], actual_answer)
                row["hallucinated"]    = float("nan")
                row["unsupported"]     = float("nan")
        else:
            row["correctness"]     = correctness_lexical(item["answer"], actual_answer)
            row["hallucinated"]    = float("nan")
            row["unsupported"]     = float("nan")

        rows.append(row)
        if (i + 1) % 25 == 0:
            print(f"  evaluated {i + 1}/{len(items)}")

    return aggregate(rows)


def aggregate(rows: list[dict]) -> dict:
    by_class: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_class[r["class"]].append(r)

    def avg(values: list[float]) -> float:
        finite = [v for v in values if isinstance(v, float) and not math.isnan(v)]
        return sum(finite) / len(finite) if finite else float("nan")

    metric_keys = [k for k in rows[0].keys() if k not in {"id", "class"}] if rows else []
    overall = {k: avg([r[k] for r in rows]) for k in metric_keys}
    per_class = {
        c: {"n": len(rs), **{k: avg([r[k] for r in rs]) for k in metric_keys}}
        for c, rs in by_class.items()
    }
    return {"n": len(rows), "overall": overall, "per_class": per_class, "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="JSON file: {module, callable}")
    parser.add_argument("--benchmark", required=True, help="benchmark JSON")
    parser.add_argument("--partition", default="benchmark", help="label for the run")
    parser.add_argument("--k", type=int, nargs="+", default=[1, 3, 5, 10])
    parser.add_argument("--output", default=None)
    parser.add_argument("--no-llm-judge", action="store_true")
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text())
    rag = load_rag(config)
    items = load_benchmark(Path(args.benchmark))
    print(f"loaded {len(items)} items from {args.benchmark}")

    use_llm = (not args.no_llm_judge) and bool(os.environ.get("ANTHROPIC_API_KEY"))
    print(f"llm_judge={'on' if use_llm else 'off (lexical correctness only)'}")

    result = evaluate(items, rag, use_llm_judge=use_llm, k_values=args.k)
    result["meta"] = {
        "partition": args.partition,
        "config": config,
        "benchmark": str(args.benchmark),
        "k_values": args.k,
        "llm_judge": use_llm,
    }

    out_path = Path(args.output) if args.output else (
        Path("data/processed") / f"rag_eval_{args.partition}.json"
    )
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"\nwrote {out_path}")
    print(f"\noverall: {json.dumps(result['overall'], indent=2)}")


if __name__ == "__main__":
    main()
