"""Deterministic slice-based RAG evaluation harness for GO Saudagar (eval-harness & rag-pipeline-reviewer).

Measures:
- context_recall@3       : fraction of answerable queries retrieving expected source AND all required ground-truth keywords
- context_precision@3    : fraction of retrieved chunks belonging to relevant target sources (penalizing noise chunks)
- opposite_corridor_leak : fraction of corridor-specific queries leaking forbidden opposite-country regulation chunks
- oov_rejection_rate     : fraction of unanswerable/OOV queries properly returning empty context (no false grounding)
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.rag import CorpusRetriever  # noqa: E402


def run_rag_evaluation(cases_path: Path | None = None) -> dict[str, Any]:
    spec_path = cases_path or (ROOT_DIR / "tests" / "data" / "rag_eval_cases.json")
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    thresholds = spec["thresholds"]
    cases = spec["cases"]

    retriever = CorpusRetriever.from_default_corpus()

    answerable_recalls: list[float] = []
    answerable_precisions: list[float] = []
    corridor_leaks: list[float] = []
    oov_rejections: list[float] = []
    slice_buckets: dict[str, list[dict[str, Any]]] = {}
    details: list[dict[str, Any]] = []

    for case in cases:
        hits = retriever.retrieve(case["query"], top_k=3, context_hint=case.get("context_hint", ""))
        hit_sources = [h.source for h in hits]
        joined_text = "\n".join(h.content.lower() for h in hits)

        expected_sources = set(case["expected_sources"])
        forbidden_sources = set(case.get("forbidden_sources", []))
        expected_keywords = [kw.lower() for kw in case.get("expected_keywords", [])]

        leaked = any(src in forbidden_sources for src in hit_sources)
        if forbidden_sources:
            corridor_leaks.append(1.0 if leaked else 0.0)

        if not expected_sources:
            # Unanswerable / OOV query: should return empty hits
            rejected = len(hits) == 0
            oov_rejections.append(1.0 if rejected else 0.0)
            row = {
                "id": case["id"],
                "slice": case["slice"],
                "query": case["query"],
                "hit_sources": hit_sources,
                "recall": 1.0 if rejected else 0.0,
                "precision": 1.0 if rejected else 0.0,
                "leaked": leaked,
                "passed": rejected and not leaked,
            }
        else:
            source_ok = bool(expected_sources & set(hit_sources))
            kw_ok = all(kw in joined_text for kw in expected_keywords)
            recall = 1.0 if (source_ok and kw_ok) else 0.0
            # Chunks from expected_sources (plus faq_go_saudagar.md if relevant) count toward precision
            relevant_hits = sum(
                1 for h in hits
                if h.source in expected_sources
                and (not expected_keywords or any(kw in h.content.lower() for kw in expected_keywords))
            )
            precision = (relevant_hits / len(hits)) if hits else 0.0
            answerable_recalls.append(recall)
            answerable_precisions.append(precision)
            row = {
                "id": case["id"],
                "slice": case["slice"],
                "query": case["query"],
                "hit_sources": hit_sources,
                "recall": round(recall, 4),
                "precision": round(precision, 4),
                "leaked": leaked,
                "passed": (recall == 1.0) and not leaked,
            }

        details.append(row)
        slice_buckets.setdefault(case["slice"], []).append(row)

    mean_recall = round(sum(answerable_recalls) / len(answerable_recalls), 4) if answerable_recalls else 0.0
    mean_precision = round(sum(answerable_precisions) / len(answerable_precisions), 4) if answerable_precisions else 0.0
    leak_rate = round(sum(corridor_leaks) / len(corridor_leaks), 4) if corridor_leaks else 0.0
    oov_rate = round(sum(oov_rejections) / len(oov_rejections), 4) if oov_rejections else 1.0

    slice_summary = {
        slc: {
            "cases": len(rows),
            "pass_rate": round(sum(1 for r in rows if r["passed"]) / len(rows), 4),
            "mean_recall": round(sum(r["recall"] for r in rows) / len(rows), 4),
            "mean_precision": round(sum(r["precision"] for r in rows) / len(rows), 4),
        }
        for slc, rows in slice_buckets.items()
    }

    gates_passed = (
        mean_recall >= thresholds["min_context_recall_at_3"]
        and mean_precision >= thresholds["min_context_precision_at_3"]
        and leak_rate <= thresholds["max_opposite_corridor_leak_rate"]
        and oov_rate >= thresholds["min_oov_rejection_rate"]
    )

    return {
        "version": spec["version"],
        "gates_passed": gates_passed,
        "metrics": {
            "context_recall_at_3": mean_recall,
            "context_precision_at_3": mean_precision,
            "opposite_corridor_leak_rate": leak_rate,
            "oov_rejection_rate": oov_rate,
        },
        "thresholds": thresholds,
        "slices": slice_summary,
        "details": details,
    }


def main() -> None:
    report = run_rag_evaluation()
    print(f"=== RAG EVALUATION ({report['version']}) — {'PASS' if report['gates_passed'] else 'FAIL'} ===")
    print(json.dumps(report["metrics"], indent=2))
    print("\n--- Per-Slice Summary ---")
    for slc, stats in report["slices"].items():
        print(f"  {slc:28s}: pass={stats['pass_rate']*100:5.1f}% | recall={stats['mean_recall']:.2f} | precision={stats['mean_precision']:.2f}")
    failing = [d for d in report["details"] if not d["passed"]]
    if failing:
        print("\n--- Failing Cases ---")
        for f in failing:
            print(f"  [{f['id']}] {f['query']} -> sources={f['hit_sources']} leaked={f['leaked']}")
    raise SystemExit(0 if report["gates_passed"] else 1)


if __name__ == "__main__":
    main()
