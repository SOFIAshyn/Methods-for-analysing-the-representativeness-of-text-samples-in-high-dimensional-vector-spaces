"""Build a separate provisional CRAG + approved-drafts benchmark.

Only decisions with verdict=approve and all five quality gates checked are
included. LLM-as-judge approvals require the explicit --allow-llm-approvals
flag and remain provisional: source URLs are not independently verified. The
original CRAG and draft files are read-only inputs. Existing outputs are never
overwritten.

Run from the repository root after judging:
    python src/drift/build_reviewed_gold.py --allow-llm-approvals
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
DEFAULTS = {
    "crag": PROCESSED / "crag_domain_open_ai_embeddings_subclass.json",
    "drafts": PROCESSED / "adapted_gold_drafts.json",
    "decisions": PROCESSED / "adapted_gold_validated.json",
    "embeddings": PROCESSED / "crag_domain_adapted_gold_draft_open_ai_embeddings.json",
    "output": PROCESSED / "gold_crag_reviewed_v1.json",
    "manifest": PROCESSED / "gold_crag_reviewed_v1_manifest.json",
}
GATES = ("gate_class", "gate_answer", "gate_sources", "gate_ambig", "gate_suit")


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Required input not found: {path}") from exc


def _unique_by_id(rows: list[dict], label: str) -> dict[str, dict]:
    result: dict[str, dict] = {}
    for row in rows:
        item_id = row.get("id")
        if not isinstance(item_id, str) or not item_id:
            raise ValueError(f"{label} record is missing a non-empty string id")
        if item_id in result:
            prior = result[item_id]
            if label in {"drafts", "embedded drafts"}:
                # The source exports can contain duplicate SHA-1 IDs for a
                # repeated text with small metadata variations. Require the
                # query/class/answer and (for embeddings) vector to agree,
                # then keep the first occurrence deterministically.
                same_core = all(prior.get(key) == row.get(key) for key in ("query", "class", "expected_answer"))
                same_vector = label == "drafts" or prior.get("open_ai_embeddings") == row.get("open_ai_embeddings")
                if same_core and same_vector:
                    continue
            raise ValueError(f"Conflicting duplicate id {item_id!r} in {label}")
        result[item_id] = row
    return result


def _norm_query(value: str) -> str:
    return " ".join(value.casefold().split())


def build_reviewed_gold(
    crag: list[dict], drafts: list[dict], decisions: list[dict], embedded_drafts: list[dict],
    *, allow_llm_approvals: bool = False,
) -> tuple[list[dict], list[dict]]:
    """Return (combined benchmark, manifest summary) without modifying inputs."""
    draft_by_id = _unique_by_id(drafts, "drafts")
    embedding_by_id = _unique_by_id(embedded_drafts, "embedded drafts")
    decision_by_id = _unique_by_id(decisions, "review decisions")

    crag_queries = {_norm_query(r["query"]) for r in crag if isinstance(r.get("query"), str)}
    if len(crag_queries) != len(crag):
        raise ValueError("CRAG contains missing/duplicate normalized queries; resolve before combining")

    approved: list[dict] = []
    skipped: dict[str, int] = {
        "rejected": 0, "needs_more_work": 0, "judge_refused": 0, "not_reviewed": 0,
    }
    for item_id, draft in draft_by_id.items():
        decision = decision_by_id.get(item_id)
        if decision is None:
            skipped["not_reviewed"] += 1
            continue
        verdict = decision.get("verdict")
        if verdict != "approve":
            if verdict not in {"reject", "needs_more_work", "judge_refused"}:
                raise ValueError(f"Unsupported verdict {verdict!r} for {item_id}")
            skipped[{"reject": "rejected", "needs_more_work": "needs_more_work",
                     "judge_refused": "judge_refused"}[verdict]] += 1
            continue
        missing_gates = [gate for gate in GATES if decision.get(gate) is not True]
        if missing_gates:
            raise ValueError(f"Approved item {item_id} has unchecked quality gates: {', '.join(missing_gates)}")
        if decision.get("evaluation_method") == "llm_as_judge":
            if not allow_llm_approvals:
                raise ValueError(
                    f"LLM approval for {item_id} is provisional; pass --allow-llm-approvals explicitly"
                )
            confidence = decision.get("confidence")
            if type(confidence) is not int or confidence < 4:
                raise ValueError(f"LLM-approved item {item_id} must have confidence >= 4")
            if decision.get("source_verification") != "not_performed; URLs were not opened":
                raise ValueError(f"LLM-approved item {item_id} has invalid source-verification metadata")

        fields = decision.get("fields")
        if not isinstance(fields, dict):
            raise ValueError(f"Approved item {item_id} is missing edited fields")
        query = fields.get("query")
        answer = fields.get("expected_answer")
        sources = fields.get("sources")
        if not isinstance(query, str) or not query.strip():
            raise ValueError(f"Approved item {item_id} has an empty query")
        if not isinstance(answer, str) or not answer.strip() or "<PLACEHOLDER" in answer:
            raise ValueError(f"Approved item {item_id} has an empty or placeholder answer")
        if not isinstance(sources, list) or not sources or any(
            not isinstance(source, dict) or not isinstance(source.get("url"), str) or not source["url"].strip()
            for source in sources
        ):
            raise ValueError(f"Approved item {item_id} must have at least one source with a URL")
        if query != draft.get("query"):
            raise ValueError(
                f"Approved query for {item_id} differs from its embedded draft. Re-embed the reviewed query before building."
            )

        embedded = embedding_by_id.get(item_id)
        if embedded is None:
            raise ValueError(f"No cached embedding found for approved item {item_id}")
        if embedded.get("query") != query:
            raise ValueError(f"Cached embedding query does not match approved query for {item_id}")
        vector = embedded.get("open_ai_embeddings")
        if not isinstance(vector, list) or not vector:
            raise ValueError(f"Invalid/missing embedding vector for {item_id}")

        normalized = _norm_query(query)
        if normalized in crag_queries:
            raise ValueError(f"Approved item {item_id} duplicates a CRAG query")
        crag_queries.add(normalized)

        approved.append({
            "id": item_id,
            "query": query,
            "expected_answer": answer,
            "sources": sources,
            "class": fields.get("class", draft.get("class", "open")),
            "difficulty": fields.get("difficulty", draft.get("difficulty", "medium")),
            "ambiguity": fields.get("ambiguity", draft.get("ambiguity", "single-answer")),
            "open_ai_embeddings": vector,
            "provenance": {
                "kind": ("llm_judge_provisional_adaptation"
                         if decision.get("evaluation_method") == "llm_as_judge"
                         else "human_reviewed_adaptation"),
                "evaluation_method": decision.get("evaluation_method", "human_review"),
                "judge_model": decision.get("judge_model"),
                "judge_confidence": decision.get("confidence"),
                "source_verification": decision.get("source_verification"),
                "draft_provenance": draft.get("provenance", {}),
                "annotator": decision.get("annotator"),
                "reviewed_at": decision.get("ts"),
                "quality_gates": {gate: True for gate in GATES},
            },
        })

    if not approved:
        raise ValueError("No approved drafts found; run the judge or review drafts before building the extended gold set")

    combined = [*crag, *approved]
    methods = {decision_by_id[row["id"]].get("evaluation_method", "human_review") for row in approved}
    summary = {
        "schema_version": 1,
        "provisional_llm_judge_approvals": "llm_as_judge" in methods,
        "evaluation_methods": sorted(methods),
        "base_dataset": "CRAG",
        "n_crag": len(crag),
        "n_approved_drafts": len(approved),
        "n_combined": len(combined),
        "duplicate_draft_ids_collapsed": len(drafts) - len(draft_by_id),
        "duplicate_embedding_ids_collapsed": len(embedded_drafts) - len(embedding_by_id),
        "approved_ids": [row["id"] for row in approved],
        "skipped": skipped,
        "review_policy": "approve verdict and all five quality gates required; original CRAG is unchanged",
        "embedding_policy": "approved query must exactly match the query represented by the cached embedding",
    }
    return combined, summary


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--allow-llm-approvals", action="store_true",
                        help="Include provisional LLM-as-judge approvals; URLs and factual claims are not independently verified.")
    for name in DEFAULTS:
        parser.add_argument(f"--{name}", type=Path, default=DEFAULTS[name])
    args = parser.parse_args()

    output: Path = args.output
    manifest_path: Path = args.manifest
    if output.resolve() == manifest_path.resolve():
        raise SystemExit("--output and --manifest must be different paths")
    if output.exists() or manifest_path.exists():
        raise SystemExit("Refusing to overwrite existing output; choose new versioned paths")

    input_paths = {
        "crag": args.crag,
        "drafts": args.drafts,
        "decisions": args.decisions,
        "embeddings": args.embeddings,
    }
    for path in input_paths.values():
        if not path.is_file():
            raise SystemExit(f"Required input file not found: {path}")

    combined, summary = build_reviewed_gold(
        _read_json(args.crag), _read_json(args.drafts),
        _read_json(args.decisions), _read_json(args.embeddings),
        allow_llm_approvals=args.allow_llm_approvals,
    )
    summary["input_sha256"] = {name: _sha256(path) for name, path in input_paths.items()}
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(combined, indent=2, ensure_ascii=False), encoding="utf-8")
    manifest_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {output} ({summary['n_combined']} total; {summary['n_approved_drafts']} approved additions)")
    print(f"Wrote {manifest_path}")
    print(f"Skipped: {json.dumps(summary['skipped'], sort_keys=True)}")


if __name__ == "__main__":
    main()
