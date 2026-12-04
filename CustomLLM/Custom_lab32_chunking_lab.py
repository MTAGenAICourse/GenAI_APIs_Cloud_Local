"""
Lab 32 - Chunking is a design decision: measure it instead of guessing.

The same documents, the same embedding model, the same questions - only the way the text is cut changes:

    fixed       a sliding window of N characters                 (cuts through sentences and tables)
    recursive   whole paragraphs and tables, packed up to N      (respects structure)
    markdown    never crosses a heading, remembers the section   (respects the document's outline)
    + header    put "document title > section" in front of each chunk before embedding it
                (contextual chunk headers: a pricing row means little without the product name above it)

Each configuration is scored against golden_set.json with plain vector search, so that chunking is the only
variable:

    recall@k   share of the evidence pieces found in the top k chunks
    hit@k      share of questions whose evidence is ALL in the top k
    MRR        how high the first useful chunk ranks (1.0 = always first)

No cloud model and no API key are needed: embeddings run locally with OpenVINO.

Setup (once, from the repo root):
    hf download OpenVINO/bge-base-en-v1.5-int8-ov --local-dir bge-base-en-v1.5-int8-ov

Run from the repo root:
    python CustomLLM/Custom_lab32_chunking_lab.py
    python CustomLLM/Custom_lab32_chunking_lab.py --k 3
    python CustomLLM/Custom_lab32_chunking_lab.py --show q06        # what each strategy retrieves for one question

Exercises:
    - Add a 300-character row. Is smaller always better? Look at the multi_hop and exact_code columns.
    - Replace the header with one sentence written by an LLM that situates the chunk in its document
      ("contextual retrieval"). Does it beat the free header?
    - Add your own document to CustomLLM/documents and three questions to golden_set.json.
"""
import argparse
import time

from rag_core import Embedder, Retriever, load_documents, load_golden, make_chunks, retrieval_metrics

# (label, strategy, size in characters, overlap for "fixed", contextual header)
CONFIGS = [
    ("fixed 200",            "fixed",     200,  20, False),
    ("fixed 500",            "fixed",     500,  50, False),
    ("fixed 1000",           "fixed",    1000, 100, False),
    ("recursive 500",        "recursive", 500,   0, False),
    ("markdown 500",         "markdown",  500,   0, False),
    ("markdown 500 +header", "markdown",  500,   0, True),
    ("markdown 1000 +header", "markdown", 1000,  0, True),
    ("fixed 500 +header",    "fixed",     500,  50, True),
]


def main():
    parser = argparse.ArgumentParser(description="Lab 32: compare chunking strategies")
    parser.add_argument("--k", type=int, default=5, help="how many chunks the retriever returns")
    parser.add_argument("--show", metavar="ID", help="print the top chunk of every strategy for one question id")
    args = parser.parse_args()

    documents = load_documents()
    questions = load_golden()
    embedder = Embedder()
    categories = ["fact", "paraphrase", "exact_code", "stale", "multi_hop"]
    print(f"{len(documents)} documents, {sum(len(d.text) for d in documents):,} characters, "
          f"{sum(1 for q in questions if q['evidence'])} questions with evidence, vector search, k={args.k}\n")

    header = f"{'configuration':23s} {'chunks':>6s} {'avg chars':>9s} {'recall':>7s} {'hit':>6s} {'MRR':>6s}   "
    print(header + "  ".join(f"{c[:9]:>9s}" for c in categories) + "   (hit@k per category)")
    print("-" * (len(header) + 11 * len(categories) + 22))

    for label, strategy, size, overlap, with_header in CONFIGS:
        start = time.time()
        chunks = make_chunks(documents, strategy, size, overlap)
        retriever = Retriever(chunks, embedder, headers=with_header)
        metrics = retrieval_metrics(questions, lambda q: retriever.search(q, k=args.k, mode="vector"), k=args.k)
        average = sum(len(c.text) for c in chunks) / len(chunks)
        per_category = "  ".join(f"{metrics['by_category'][c]['hit']:9.2f}" for c in categories)
        print(f"{label:23s} {len(chunks):6d} {average:9.0f} {metrics['recall']:7.2f} {metrics['hit']:6.2f} "
              f"{metrics['mrr']:6.2f}   {per_category}   {time.time() - start:4.1f}s")

        if args.show:
            question = next(q for q in questions if q["id"] == args.show)
            top = retriever.search(question["question"], k=1, mode="vector")[0]
            print(f"    Q: {question['question']}")
            print(f"    top chunk ({top.score:.3f}) from {top.chunk.label}:")
            print("      | " + top.chunk.text[:400].replace("\n", "\n      | ") + "\n")

    print("\nRead the table: a chunk must be small enough to be about ONE thing and large enough to still say")
    print("what that thing is. The header gives a small chunk back the context that cutting took away.")


if __name__ == "__main__":
    main()
