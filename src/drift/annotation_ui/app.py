"""Stage 8: minimal Streamlit annotation UI.

Run:
    streamlit run src/drift/annotation_ui/app.py

Loads data/processed/adapted_gold_drafts.json. Annotator steps through one
record at a time, edits the fields, picks approve / reject / needs-more-work.
Decisions are appended to data/processed/adapted_gold_validated.json.

Quality-gate fields (class, answer, source support, ambiguity, suitable) are
all required before "Save". Inter-annotator agreement is computed offline
from multiple validated files (one per annotator).
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[3]
PROCESSED = ROOT / "data" / "processed"
DRAFTS_FILE = PROCESSED / "adapted_gold_drafts.json"
VALIDATED_FILE = PROCESSED / "adapted_gold_validated.json"

CLASSES = [
    "finance", "movie", "music", "sports",
    "celebrities", "geography_places", "art_history", "business_companies",
    "food", "math_code", "gaming", "relationship_psychology",
    "open",
]
DIFFICULTIES = ["easy", "medium", "hard"]
AMBIGUITIES = ["single-answer", "multi-answer", "opinion"]


def load_drafts() -> list[dict]:
    if not DRAFTS_FILE.exists():
        return []
    return json.loads(DRAFTS_FILE.read_text())


def load_validated() -> list[dict]:
    if VALIDATED_FILE.exists():
        return json.loads(VALIDATED_FILE.read_text())
    return []


def save_decision(decision: dict) -> None:
    existing = load_validated()
    # Replace any prior decision for the same id (last write wins).
    existing = [r for r in existing if r["id"] != decision["id"]]
    existing.append(decision)
    VALIDATED_FILE.write_text(json.dumps(existing, indent=2, ensure_ascii=False))


def main() -> None:
    st.set_page_config(page_title="Drift-aware Gold Set Annotation", layout="wide")
    st.title("Drift-aware Gold Set Annotation")

    drafts = load_drafts()
    validated = load_validated()
    validated_ids = {r["id"] for r in validated}

    annotator = st.sidebar.text_input("Annotator", value=st.session_state.get("annotator", ""))
    show = st.sidebar.radio("Show", ["Unreviewed", "All", "Approved", "Rejected"], index=0)
    st.session_state["annotator"] = annotator

    if not annotator:
        st.warning("Enter an annotator id in the sidebar to start.")
        return
    if not drafts:
        st.error(f"No drafts at {DRAFTS_FILE}. Run draft_gold.py first.")
        return

    decision_by_id = {r["id"]: r for r in validated}
    pool = drafts
    if show == "Unreviewed":
        pool = [d for d in drafts if d["id"] not in validated_ids]
    elif show == "Approved":
        pool = [d for d in drafts if decision_by_id.get(d["id"], {}).get("verdict") == "approve"]
    elif show == "Rejected":
        pool = [d for d in drafts if decision_by_id.get(d["id"], {}).get("verdict") == "reject"]

    n_total, n_done = len(drafts), len(validated_ids)
    st.sidebar.write(f"**Progress:** {n_done} / {n_total} validated")
    st.sidebar.progress(min(n_done / max(n_total, 1), 1.0))

    if not pool:
        st.success("Nothing to review in this view.")
        return

    idx = st.sidebar.number_input("Index", min_value=0, max_value=len(pool) - 1, value=0, step=1)
    item = pool[idx]
    prior = decision_by_id.get(item["id"])

    col_l, col_r = st.columns([2, 1])
    with col_l:
        st.subheader("Query")
        query_edit = st.text_area("Final query", value=item["query"], height=80)
        if item["query"] != item.get("query_original"):
            with st.expander("Original (pre-rewrite) query"):
                st.code(item["query_original"])

        st.subheader("Expected answer")
        answer_edit = st.text_area("Answer", value=item["expected_answer"], height=180)

        st.subheader("Sources")
        sources_edit = st.text_area(
            "Sources (JSON list of {url, why_relevant})",
            value=json.dumps(item.get("sources", []), indent=2, ensure_ascii=False),
            height=140,
        )

    with col_r:
        st.subheader("Labels")
        class_edit = st.selectbox(
            "Class", CLASSES,
            index=CLASSES.index(item["class"]) if item["class"] in CLASSES else CLASSES.index("open"),
        )
        difficulty_edit = st.selectbox(
            "Difficulty", DIFFICULTIES,
            index=DIFFICULTIES.index(item.get("difficulty", "medium")),
        )
        ambiguity_edit = st.selectbox(
            "Ambiguity", AMBIGUITIES,
            index=AMBIGUITIES.index(item.get("ambiguity", "single-answer")),
        )

        st.subheader("Quality gates")
        gate_class   = st.checkbox("Class correct",       value=prior.get("gate_class", False)   if prior else False)
        gate_answer  = st.checkbox("Answer correct",      value=prior.get("gate_answer", False)  if prior else False)
        gate_sources = st.checkbox("Sources support it",  value=prior.get("gate_sources", False) if prior else False)
        gate_ambig   = st.checkbox("Ambiguity is right",  value=prior.get("gate_ambig", False)   if prior else False)
        gate_suit    = st.checkbox("Suitable for eval",   value=prior.get("gate_suit", False)    if prior else False)

        st.subheader("Verdict")
        verdict = st.radio("Decision", ["approve", "reject", "needs_more_work"],
                           index=["approve", "reject", "needs_more_work"].index(prior["verdict"]) if prior else 0)
        reject_reason = st.text_input("Reject reason (if rejecting)", value=prior.get("reject_reason", "") if prior else "")

        st.subheader("Provenance")
        st.json(item.get("provenance", {}))

        if st.button("Save", type="primary"):
            try:
                sources_parsed = json.loads(sources_edit)
            except json.JSONDecodeError as e:
                st.error(f"Sources JSON invalid: {e}")
                return
            if verdict == "approve" and not all([gate_class, gate_answer, gate_sources, gate_ambig, gate_suit]):
                st.error("Approve requires all quality gates checked.")
                return
            decision = {
                "id": item["id"],
                "annotator": annotator,
                "ts": datetime.utcnow().isoformat() + "Z",
                "verdict": verdict,
                "reject_reason": reject_reason,
                "gate_class": gate_class,
                "gate_answer": gate_answer,
                "gate_sources": gate_sources,
                "gate_ambig": gate_ambig,
                "gate_suit": gate_suit,
                "fields": {
                    "query": query_edit,
                    "expected_answer": answer_edit,
                    "sources": sources_parsed,
                    "class": class_edit,
                    "difficulty": difficulty_edit,
                    "ambiguity": ambiguity_edit,
                },
                "draft_provenance": item.get("provenance", {}),
            }
            save_decision(decision)
            st.success(f"Saved {item['id']}. Move to next via the index input.")


if __name__ == "__main__":
    main()
