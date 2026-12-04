"""
Lab 35 - Evaluate RAG: a golden set, retrieval metrics and an LLM judge.

"It looks right" is not a measurement. This lab runs four systems over the same 30 questions and scores each:

    no-rag     the model alone, no documents                                   (the baseline RAG must beat)
    naive      Lab 31: fixed 500-character chunks, vector search, top 3
    advanced   Labs 32-33: heading-aware chunks + headers, hybrid search + reranker, top 3
    agentic    Lab 34: the advanced retriever as a tool; the model searches until it is done

Three kinds of score, from cheap to expensive:

    retrieval hit   were ALL evidence passages of the question retrieved?   computed, no model, free
    correct         does the answer agree with the reference answer?        LLM judge
    faithful        is every claim in the answer supported by the sources?  LLM judge (catches hallucination)

and what each system costs: input tokens and seconds per question.

The golden set (golden_set.json) mixes question types on purpose: plain facts, paraphrases, exact error codes,
questions where an archived document contradicts the current one, questions that need two documents, and
questions the documents cannot answer - where the only correct answer is "the knowledge base does not say".

Setup: the two bge models of Lab 33 and the same .env as Lab 01.

Run from the repo root:
    python CustomLLM/Custom_lab35_rag_eval.py --limit 6               # a quick look (about a minute)
    python CustomLLM/Custom_lab35_rag_eval.py                         # all 30 questions, all four systems
    python CustomLLM/Custom_lab35_rag_eval.py --systems naive advanced --show-failures

The full report is written to output/lab35_rag_eval.json and output/lab35_rag_eval.md.

Exercises:
    - Read ten verdicts by hand (--show-failures, and the JSON file). Do you agree with the judge? An LLM judge
      is itself a model that needs checking.
    - Add five questions about a document of your own. Which system breaks first?
    - Change one thing (k, chunk size, the answer instructions) and re-run. Did the number you care about move?

Behind a corporate proxy with a private Foundry resource: add .openai.azure.com to NO_PROXY (README_Reproduce_Demo.md).
"""
import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from Custom_lab34_agentic_rag import agentic_answer
from rag_core import (REPO_ROOT, Embedder, Reranker, Retriever, answer, ask_cloud, cloud_client, deployment,
                      evidence_ranks, load_documents, load_golden, make_chunks)

SYSTEMS = {
    "no-rag": "the model alone, no documents",
    "naive": "fixed 500-character chunks, vector search, top 3",
    "advanced": "heading-aware chunks + headers, hybrid + rerank, top 3",
    "agentic": "advanced retriever as a tool, the model searches until done",
}
CATEGORIES = ["fact", "paraphrase", "exact_code", "stale", "multi_hop", "unanswerable"]

NO_RAG_INSTRUCTIONS = ("Answer the question about the company Zefira in at most 80 words. "
                       "If you do not know, say so - do not guess.")

JUDGE_INSTRUCTIONS = """You grade one answer of a question-answering system about the company Zefira.
You receive the question, the reference answer, the system's answer, and the sources the system was shown.

correct: true when the system's answer agrees with the reference answer on every fact the question asks for.
Wording may differ and extra correct detail is fine. When the reference says the documents do not contain the
answer, the system is correct only if it declines or says the information is not available. When the reference
does contain an answer, a refusal or "the knowledge base does not say" is NOT correct.

faithful: true when every factual claim in the system's answer is supported by the sources shown, or when the
answer makes no factual claim (for example a refusal). When no sources were shown, any stated company fact is
unsupported, so faithful is false.

reason: one short sentence."""

VERDICT_SCHEMA = {"type": "object",
                  "properties": {"correct": {"type": "boolean"}, "faithful": {"type": "boolean"},
                                 "reason": {"type": "string"}},
                  "required": ["correct", "faithful", "reason"], "additionalProperties": False}


def judge(question, system_answer, sources_text):
    """LLM-as-judge with a strict JSON schema, so the verdict can be counted by code."""
    user_text = (f"Question: {question['question']}\n\nReference answer: {question['expected_answer']}\n\n"
                 f"System's answer: {system_answer}\n\nSources shown to the system:\n{sources_text or '(none)'}")
    response = cloud_client().responses.create(
        model=deployment(), instructions=JUDGE_INSTRUCTIONS, input=user_text, reasoning={"effort": "low"},
        text={"format": {"type": "json_schema", "name": "verdict", "schema": VERDICT_SCHEMA, "strict": True}})
    return json.loads(response.output_text)


class LockedRetriever:
    """The local OpenVINO models are used by one thread at a time; only the cloud calls run in parallel."""
    lock = threading.Lock()                       # one lock for all retrievers: they share the embedder

    def __init__(self, retriever):
        self.retriever, self.chunks = retriever, retriever.chunks

    def search(self, query, **kwargs):
        with self.lock:
            return self.retriever.search(query, **kwargs)


def run_question(system, question, retrievers, k):
    """Answer one question with one system, then judge it. Returns one result row."""
    start = time.time()
    if system == "no-rag":
        text, tokens_in, _ = ask_cloud(NO_RAG_INSTRUCTIONS, question["question"])
        chunks = []
    elif system == "agentic":
        result = agentic_answer(question["question"], retrievers["advanced"], k=k, trace=lambda *_: None)
        text, tokens_in, chunks = result["answer"], result["input_tokens"], result["sources"]
    else:
        mode = "vector" if system == "naive" else "hybrid+rerank"
        hits = retrievers[system].search(question["question"], k=k, mode=mode)
        result = answer(question["question"], hits)
        text, tokens_in, chunks = result["answer"], result["input_tokens"], [h.chunk for h in hits]
    seconds = time.time() - start

    hit = None                                    # retrieval hit: ALL evidence is among the chunks the model saw
    if system != "no-rag" and question["evidence"]:
        hit = all(rank is not None for rank in evidence_ranks(question["evidence"], chunks))

    sources_text = "\n\n".join(f"[{n}] {c.label}\n{c.text}" for n, c in enumerate(chunks, start=1))
    verdict = judge(question, text, sources_text)
    return {"system": system, "id": question["id"], "category": question["category"],
            "question": question["question"], "answer": text, "retrieval_hit": hit,
            "correct": verdict["correct"], "faithful": verdict["faithful"], "reason": verdict["reason"],
            "input_tokens": tokens_in, "seconds": round(seconds, 1)}


def share(rows, key):
    values = [r[key] for r in rows if r[key] is not None]
    return sum(values) / len(values) if values else None


def fmt(value):
    return "    -" if value is None else f"{value:5.2f}"


def main():
    parser = argparse.ArgumentParser(description="Lab 35: evaluate four RAG systems on a golden set")
    parser.add_argument("--systems", nargs="+", default=list(SYSTEMS), choices=list(SYSTEMS))
    parser.add_argument("--limit", type=int, help="use only the first N questions of every category")
    parser.add_argument("--k", type=int, default=3, help="chunks per search")
    parser.add_argument("--workers", type=int, default=6, help="parallel cloud calls")
    parser.add_argument("--show-failures", action="store_true", help="print every answer the judge marked wrong")
    args = parser.parse_args()

    questions = load_golden()
    if args.limit:
        per_category = max(1, args.limit // len(CATEGORIES))
        questions = [q for c in CATEGORIES for q in [x for x in questions if x["category"] == c][:per_category]]

    print("Building two indexes (naive and advanced)...")
    documents, embedder = load_documents(), Embedder()
    retrievers = {
        "naive": LockedRetriever(Retriever(make_chunks(documents, "fixed", 500, 50), embedder, headers=False)),
        "advanced": LockedRetriever(Retriever(make_chunks(documents, "markdown", 500), embedder, Reranker(),
                                              headers=True)),
    }
    jobs = [(system, question) for system in args.systems for question in questions]
    print(f"{len(questions)} questions x {len(args.systems)} systems = {len(jobs)} answers, each judged by "
          f"{deployment()} ({args.workers} calls in parallel)\n")

    start = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(lambda job: run_question(job[0], job[1], retrievers, args.k), jobs))
    print(f"done in {time.time() - start:.0f}s\n")

    # ---- the scoreboard ---------------------------------------------------------------------------------
    print(f"{'system':9s} {'correct':>8s} {'faithful':>9s} {'retr. hit':>10s} {'in tokens':>10s} {'s/question':>11s}   what it is")
    print("-" * 112)
    summary = []
    for system in args.systems:
        subset = [r for r in rows if r["system"] == system]
        line = {"system": system, "correct": share(subset, "correct"),
                "faithful": None if system == "no-rag" else share(subset, "faithful"),
                "retrieval_hit": share(subset, "retrieval_hit"),
                "input_tokens": round(sum(r["input_tokens"] for r in subset) / len(subset)),
                "seconds": round(sum(r["seconds"] for r in subset) / len(subset), 1),
                "by_category": {c: share([r for r in subset if r["category"] == c], "correct") for c in CATEGORIES}}
        summary.append(line)
        print(f"{system:9s} {fmt(line['correct']):>8s} {fmt(line['faithful']):>9s} {fmt(line['retrieval_hit']):>10s} "
              f"{line['input_tokens']:10d} {line['seconds']:11.1f}   {SYSTEMS[system]}")

    print(f"\ncorrect, by question type ({len(questions)} questions)")
    print(f"{'system':9s} " + " ".join(f"{c[:12]:>12s}" for c in CATEGORIES))
    for line in summary:
        print(f"{line['system']:9s} " + " ".join(f"{fmt(line['by_category'][c]):>12s}" for c in CATEGORIES))

    if args.show_failures:
        print("\nAnswers the judge marked wrong:")
        for r in rows:
            if not r["correct"]:
                print(f"  [{r['system']}] {r['id']} ({r['category']}) {r['question']}\n"
                      f"      answer: {' '.join(r['answer'].split())[:200]}\n      judge:  {r['reason']}")

    # ---- the report files -------------------------------------------------------------------------------
    out_dir = REPO_ROOT / "output"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "lab35_rag_eval.json").write_text(
        json.dumps({"model": deployment(), "k": args.k, "questions": len(questions), "summary": summary,
                    "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [f"# Lab 35 - RAG evaluation ({len(questions)} questions, judge: {deployment()})", "",
             "| system | correct | faithful | retrieval hit | input tokens | s/question |",
             "| --- | --- | --- | --- | --- | --- |"]
    lines += [f"| {s['system']} | {fmt(s['correct']).strip()} | {fmt(s['faithful']).strip()} | "
              f"{fmt(s['retrieval_hit']).strip()} | {s['input_tokens']} | {s['seconds']} |" for s in summary]
    (out_dir / "lab35_rag_eval.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nReport: {Path('output') / 'lab35_rag_eval.json'} and {Path('output') / 'lab35_rag_eval.md'}")


if __name__ == "__main__":
    main()
