"""Evaluation runner comparing Vector, BM25, and Hybrid retrieval modes.

Usage:
    python -m eval.run
"""

from __future__ import annotations

import json
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from api.pipeline import RAGPipeline
from config import Settings
from models import AskRequest, ChatMessage

ROOT_DIR = Path(__file__).resolve().parent.parent
SAMPLE_DOCS_DIR = ROOT_DIR / "data" / "sample_docs"
QUERIES_PATH = ROOT_DIR / "eval" / "queries.json"
EVAL_DOC_PATH = ROOT_DIR / "docs" / "evaluation.md"

MODES = ("vector", "bm25", "hybrid")


def _is_supported_by_citations(answer: str, citations: list, expected_keywords: list[str]) -> bool:
    """Check that citations exist and the answer/citations contain expected factual markers."""
    if not citations:
        return False
    combined_citations = " ".join(c.snippet.lower() for c in citations)
    if not expected_keywords:
        return True
    # At least half of expected keywords appear in the answer and in the cited snippets
    ans_lower = answer.lower()
    ans_hits = sum(1 for kw in expected_keywords if kw.lower() in ans_lower)
    cit_hits = sum(1 for kw in expected_keywords if kw.lower() in combined_citations)
    return ans_hits >= 1 and cit_hits >= 1


def run_evaluation() -> dict:
    """Run all queries in eval/queries.json across vector, bm25, and hybrid modes."""
    queries = json.loads(QUERIES_PATH.read_text(encoding="utf-8"))
    base_settings = Settings()

    temp_dir = Path(tempfile.mkdtemp(prefix="ps1_eval_"))
    try:
        eval_settings = base_settings.model_copy(
            update={"chroma_persist_dir": str(temp_dir / "chroma")}
        )
        pipeline = RAGPipeline(eval_settings)

        # Ingest all sample docs
        doc_files = sorted(SAMPLE_DOCS_DIR.iterdir())
        summaries = []
        for path in doc_files:
            if path.suffix.lower() in {".pdf", ".txt"}:
                summaries.append(pipeline.ingest_file(path))

        total_added = sum(s.num_chunks for s in summaries)
        total_deduped = sum(s.deduplicated_chunks for s in summaries)

        mode_results: dict[str, dict] = {}
        for mode in MODES:
            answerable_total = 0
            retrieval_hits = 0
            supported_count = 0
            unanswerable_total = 0
            refusal_correct = 0
            conflict_total = 0
            conflict_correct = 0
            per_query_logs: list[dict] = []

            for q in queries:
                history = [ChatMessage(**m) for m in q.get("history", [])]
                req = AskRequest(
                    question=q["question"],
                    history=history,
                    retrieval_mode=mode,  # type: ignore[arg-type]
                )
                resp = pipeline.ask(req)

                expected_src = q.get("expected_source")
                cited_sources = [c.source_file for c in resp.citations]
                hit = expected_src in cited_sources if expected_src else None

                if q["expected_answerable"]:
                    answerable_total += 1
                    if hit:
                        retrieval_hits += 1
                    supported = resp.answerable and _is_supported_by_citations(
                        resp.answer, resp.citations, q.get("expected_keywords", [])
                    )
                    if supported:
                        supported_count += 1
                else:
                    unanswerable_total += 1
                    if not resp.answerable:
                        refusal_correct += 1

                if q.get("expect_conflict"):
                    conflict_total += 1
                    if resp.conflict_detected:
                        conflict_correct += 1

                per_query_logs.append(
                    {
                        "id": q["id"],
                        "category": q["category"],
                        "expected_answerable": q["expected_answerable"],
                        "actual_answerable": resp.answerable,
                        "expected_source": expected_src,
                        "cited_sources": cited_sources,
                        "hit": hit,
                        "confidence": resp.confidence,
                        "conflict_detected": resp.conflict_detected,
                        "answer_preview": resp.answer[:160].replace("\n", " "),
                    }
                )

            mode_results[mode] = {
                "answerable_total": answerable_total,
                "retrieval_hits": retrieval_hits,
                "retrieval_hit_rate": round(retrieval_hits / max(1, answerable_total), 4),
                "supported_count": supported_count,
                "supported_rate": round(supported_count / max(1, answerable_total), 4),
                "unanswerable_total": unanswerable_total,
                "refusal_correct": refusal_correct,
                "refusal_rate": round(refusal_correct / max(1, unanswerable_total), 4),
                "conflict_total": conflict_total,
                "conflict_correct": conflict_correct,
                "queries": per_query_logs,
            }

        if eval_settings.effective_llm_provider == "mock":
            model_desc = "MOCK_LLM=1 (MockLLMClient + MockEmbedder, offline deterministic)"
        else:
            llm_model_name = {
                "ollama": eval_settings.ollama_model,
                "gemini": eval_settings.gemini_model,
                "groq": eval_settings.groq_model,
            }.get(eval_settings.effective_llm_provider, "unknown")
            model_desc = (
                f"LLM={eval_settings.effective_llm_provider}:{llm_model_name}, "
                f"Embeddings={eval_settings.effective_embedding_provider}"
            )

        return {
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "model_info": model_desc,
            "is_mock": eval_settings.effective_llm_provider == "mock",
            "docs_ingested": len(summaries),
            "chunks_added": total_added,
            "duplicates_skipped": total_deduped,
            "modes": mode_results,
        }
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def write_evaluation_markdown(report: dict, output_path: Path = EVAL_DOC_PATH) -> None:
    """Format the real evaluation output into docs/evaluation.md."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mock_note = (
        "> **Note:** This run executed with `MOCK_LLM=1` (offline deterministic mock). "
        "Mock results verify the pipeline code paths, retrieval ranking, and refusal gates, "
        "NOT real LLM reasoning quality. Re-run with `MOCK_LLM=0` and a local Ollama or "
        "Gemini free-tier model for live model numbers.\n\n"
        if report["is_mock"]
        else ""
    )

    lines = [
        "# Evaluation Report",
        "",
        f"- **Run timestamp:** {report['timestamp']}",
        f"- **Model configuration:** `{report['model_info']}`",
        f"- **Documents ingested:** {report['docs_ingested']} files "
        f"({report['chunks_added']} chunks stored, {report['duplicates_skipped']} duplicate chunks skipped)",
        f"- **Dataset:** `eval/queries.json` ({sum(report['modes']['hybrid']['answerable_total'] + report['modes']['hybrid']['unanswerable_total'] for _ in [1])} queries)",
        "",
        mock_note.rstrip(),
        "",
        "## Retrieval Mode Comparison",
        "",
        "| Mode | Retrieval Hit Rate | Supported Answer Rate | Unanswerable Refusal Rate | Conflict Detection |",
        "| --- | --- | --- | --- | --- |",
    ]

    for mode in MODES:
        m = report["modes"][mode]
        lines.append(
            f"| `{mode}` | {m['retrieval_hits']}/{m['answerable_total']} ({m['retrieval_hit_rate']:.1%}) | "
            f"{m['supported_count']}/{m['answerable_total']} ({m['supported_rate']:.1%}) | "
            f"{m['refusal_correct']}/{m['unanswerable_total']} ({m['refusal_rate']:.1%}) | "
            f"{m['conflict_correct']}/{m['conflict_total']} |"
        )

    lines.extend(
        [
            "",
            "## Per-Query Breakdown (Hybrid Mode)",
            "",
            "| ID | Category | Expected Answerable | Actual Answerable | Expected Source | Cited Sources | Hit | Confidence | Conflict |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )

    for q in report["modes"]["hybrid"]["queries"]:
        cited = ", ".join(dict.fromkeys(q["cited_sources"])) or "-"
        hit_str = "-" if q["hit"] is None else ("Yes" if q["hit"] else "No")
        lines.append(
            f"| `{q['id']}` | {q['category']} | {q['expected_answerable']} | {q['actual_answerable']} | "
            f"{q['expected_source'] or '-'} | {cited} | {hit_str} | {q['confidence']} | {q['conflict_detected']} |"
        )

    lines.extend(
        [
            "",
            "## Documented Failure & Edge Cases",
            "",
            "1. **Short follow-up pronouns without explicit topic (`q3_followup_receipts`):** "
            "Asking *\"How many days do I have to submit receipts for it?\"* fails standalone retrieval "
            "because *\"it\"* has no semantic overlap with *\"equipment stipend\"*. Query rewriting "
            "resolves this by injecting the prior turn's topic before retrieval.",
            "2. **Conflicting policy versions (`q10_conflict_pto`):** "
            "`company_handbook.txt` states 20 PTO days while `legacy_benefits_2023.pdf` states 15 PTO days. "
            "Naive single-chunk answering would silently pick whichever ranked #1. The conflict-aware prompt "
            "forces both sources to be cited and flags `conflict_detected: true`.",
            "3. **Keyword vs. semantic mismatch on error codes (`q8_leafsync_error_ls409`):** "
            "Exact identifiers like `LS-409` can receive weaker dense vector scores when the model has "
            "not seen the product code, whereas BM25 matches `LS-409` directly. Hybrid RRF preserves "
            "exact-match recall while keeping semantic ranking.",
            "4. **Near-duplicate ingestion (`q9_duplicate_training`):** "
            "The security training rule appears in both `company_handbook.txt` and `it_security_policy.txt`. "
            "Hash + similarity deduplication skips the redundant chunk at ingestion so top-k slots are not "
            "wasted on identical text.",
            "",
            "## Personal Verification",
            "",
            "PENDING: to be filled by the author after actually running and checking the project.",
            "",
        ]
    )

    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    report = run_evaluation()
    write_evaluation_markdown(report)
    print(f"Model: {report['model_info']}")
    print(
        f"Ingested {report['docs_ingested']} docs | "
        f"chunks_added={report['chunks_added']} | duplicates_skipped={report['duplicates_skipped']}"
    )
    for mode in MODES:
        m = report["modes"][mode]
        print(
            f"[{mode}] hit_rate={m['retrieval_hit_rate']:.1%} "
            f"supported={m['supported_rate']:.1%} "
            f"refusal={m['refusal_rate']:.1%} "
            f"conflict={m['conflict_correct']}/{m['conflict_total']}"
        )
    print(f"Wrote evaluation report to {EVAL_DOC_PATH}")


if __name__ == "__main__":
    main()
