"""
Lab 33 - Hybrid search and reranking: two cheap searches, then one careful reader.

Vector search matches MEANING ("working from home" finds "remote work") but is vague about exact strings.
Keyword search (BM25) matches EXACT TOKENS (the error code "SV-2210") but knows no synonyms.
Production retrievers use both, and then let a cross-encoder reread the short list:

    question --+--> vector search (cosine)   top 20 --+
               |                                      +--> RRF fusion --> reranker (cross-encoder) --> top k
               +--> BM25 keyword search      top 20 --+

    vector          embeddings only                               (Lab 31)
    bm25            keywords only, BM25 written out in rag_core.py
    hybrid          both lists merged with Reciprocal Rank Fusion: each list votes 1 / (60 + rank)
    hybrid+rerank   the fused top 20 rescored by a cross-encoder that reads question and chunk together

All four run locally with OpenVINO; no API key is needed.

Setup (once, from the repo root):
    hf download OpenVINO/bge-base-en-v1.5-int8-ov --local-dir bge-base-en-v1.5-int8-ov
    hf download OpenVINO/bge-reranker-base-int8-ov --local-dir bge-reranker-base-int8-ov

Run from the repo root:
    python CustomLLM/Custom_lab33_hybrid_rerank.py                      # the comparison table
    python CustomLLM/Custom_lab33_hybrid_rerank.py --query "SV-2210"    # see the four rankings for one query
    python CustomLLM/Custom_lab33_hybrid_rerank.py --query "Can I work from my parents' place abroad?"

Exercises:
    - In rag_core.tokenize, drop the hyphen rule so "DS-4071" becomes two tokens. What happens to exact_code?
    - Change --candidates to 5 and to 50. When does the reranker stop helping, and what does it cost in time?
    - Find a question where the reranker makes the ranking worse. Why might a cross-encoder be fooled?
"""
import argparse
import time

from rag_core import MODES, Embedder, Reranker, Retriever, load_documents, load_golden, make_chunks, retrieval_metrics


def show_query(retriever, query, k, candidates):
    """Print the top-k of every mode side by side, so the differences are visible."""
    print(f'Query: "{query}"\n')
    for mode in MODES:
        start = time.time()
        hits = retriever.search(query, k=k, mode=mode, candidates=candidates)
        print(f"  {mode}  ({(time.time() - start) * 1000:.0f} ms)")
        for rank, hit in enumerate(hits, start=1):
            first_line = hit.chunk.text.strip().splitlines()[0][:70]
            print(f"    {rank}. {hit.score:7.3f}  {hit.chunk.label[:52]:52s} | {first_line}")
        print()


def main():
    parser = argparse.ArgumentParser(description="Lab 33: vector vs BM25 vs hybrid vs hybrid + rerank")
    parser.add_argument("--query", help="show the rankings for one query instead of the table")
    parser.add_argument("--k", type=int, default=3, help="chunks returned to the model")
    parser.add_argument("--candidates", type=int, default=20, help="how many chunks each first-stage search keeps")
    args = parser.parse_args()

    chunks = make_chunks(load_documents(), "markdown", 500)
    retriever = Retriever(chunks, Embedder(), Reranker(), headers=True)
    print(f"{len(chunks)} chunks (markdown, 500 characters, contextual headers)\n")

    if args.query:
        show_query(retriever, args.query, args.k, args.candidates)
        return

    questions = load_golden()
    categories = ["fact", "paraphrase", "exact_code", "stale", "multi_hop"]
    header = f"{'retriever':15s} {'recall':>7s} {'hit':>6s} {'MRR':>6s} {'ms/query':>9s}   "
    print(f"top {args.k} of {len(chunks)} chunks, {sum(1 for q in questions if q['evidence'])} questions\n")
    print(header + "  ".join(f"{c[:9]:>9s}" for c in categories) + "   (hit@k per category)")
    print("-" * (len(header) + 11 * len(categories) + 22))
    for mode in MODES:
        start = time.time()
        metrics = retrieval_metrics(
            questions, lambda q: retriever.search(q, k=args.k, mode=mode, candidates=args.candidates), k=args.k)
        per_query = (time.time() - start) * 1000 / metrics["n"]
        per_category = "  ".join(f"{metrics['by_category'][c]['hit']:9.2f}" for c in categories)
        print(f"{mode:15s} {metrics['recall']:7.2f} {metrics['hit']:6.2f} {metrics['mrr']:6.2f} {per_query:9.0f}   "
              f"{per_category}")

    print("\nStill missing after hybrid+rerank (one search per question cannot gather two separate facts):")
    metrics = retrieval_metrics(
        questions, lambda q: retriever.search(q, k=args.k, mode="hybrid+rerank", candidates=args.candidates), k=args.k)
    by_id = {q["id"]: q for q in questions}
    for row in metrics["rows"]:
        if row["hit"] < 1:
            print(f"  {row['id']} [{row['category']}] {by_id[row['id']]['question']}")
    print("\nLab 34 lets the model search more than once.")


if __name__ == "__main__":
    main()
