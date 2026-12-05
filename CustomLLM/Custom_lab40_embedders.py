"""
Lab 40 - Other embedders: the same RAG index with a PyTorch model and with a cloud embeddings API.

Labs 31-36 embed with OpenVINO GenAI. Nothing else in the pipeline depends on that choice. To the retriever,
an embedder is any object with two methods:

    embed_documents(texts) -> matrix of shape (number of texts, d), every row of length 1
    embed_query(text)      -> vector of shape (d,), length 1

This lab writes two more embedders with those methods and gives each one to the same Retriever (rag_core.py):
the same 118 chunks, the same 27 questions, vector search only, so the embedder is the only thing that changes.

    openvino    bge-base-en-v1.5, int8, OpenVINO GenAI        the embedder of Labs 32-36          on this laptop
    st-bge      the same model, original weights, PyTorch     sentence-transformers               on this laptop
    st-minilm   all-MiniLM-L6-v2, a much smaller model        sentence-transformers               on this laptop
    cloud       text-embedding-3-large                        the OpenAI embeddings API (Foundry)  in the cloud
    cloud-256   the same model, vectors cut to 256 numbers    dimensions=256                       in the cloud

Setup:
    pip install sentence-transformers        # the st-* rows; needs PyTorch (already installed for Lab 38)
    The st-* models download from Hugging Face on first use (about 420 MB for bge-base-en-v1.5, 175 MB for
    all-MiniLM-L6-v2 and 130 MB for bge-small-en-v1.5 in the Hugging Face cache).
    The cloud rows need an embeddings deployment on your Foundry resource (Models + endpoints -> Deploy model ->
    text-embedding-3-small or -large) and the Lab 01 keys in .env. Pass its name with --cloud-model.

Run from the repo root:
    python CustomLLM/Custom_lab40_embedders.py                                  # the table
    python CustomLLM/Custom_lab40_embedders.py --embedders openvino st-bge      # only these rows (no cloud call)
    python CustomLLM/Custom_lab40_embedders.py --query "Do students get a cheaper price?"
    python CustomLLM/Custom_lab40_embedders.py --embedders st --st-model BAAI/bge-small-en-v1.5

What changes when you change the embedder:
    - Re-index everything. Vectors from two models cannot be compared, and they often differ in length (d).
    - The query side may need a prefix. bge models want an instruction in front of queries, not in front of
      documents. OpenVINO GenAI takes it in the pipeline config; with sentence-transformers you add it yourself.
    - The token limit. all-MiniLM-L6-v2 reads 256 tokens, bge-base 512, text-embedding-3 about 8,000. Longer
      text is cut off without an error.
    - Where the text goes. The cloud rows send every chunk and every question to the embeddings API.

Exercises:
    - Run st-bge with --no-instruction. Which question categories move?
    - Try --cloud-dimensions 64. How small can the vectors get before hit@3 drops?
    - Write an embedder for another source (Ollama, Cohere, a model of your own) with the same two methods and
      add it to EMBEDDERS. Nothing else has to change.

Behind a corporate proxy with a private Foundry resource: add .openai.azure.com to NO_PROXY (README_Reproduce_Demo.md).
"""
import argparse
import os
import time

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import numpy as np

from rag_core import (QUERY_INSTRUCTION, Embedder, Retriever, cloud_client, load_documents, load_golden, make_chunks,
                      retrieval_metrics)


# ----------------------------------------------------------------------------------------------------------
# Embedder 2: any Hugging Face embedding model, with sentence-transformers (PyTorch)
# ----------------------------------------------------------------------------------------------------------
class SentenceTransformerEmbedder:
    def __init__(self, name, query_prefix=""):
        try:
            from sentence_transformers import SentenceTransformer
            from transformers.utils import logging as hf_logging
        except ImportError:
            raise SystemExit("pip install sentence-transformers") from None
        hf_logging.disable_progress_bar()
        self.model = SentenceTransformer(name, device="cpu")
        self.query_prefix = query_prefix            # bge: an instruction on the query side only
        self.where = f"PyTorch, on this laptop (reads {self.model.max_seq_length} tokens)"

    def embed_documents(self, texts):
        # normalize_embeddings=True gives rows of length 1, so a dot product is the cosine similarity
        return self.model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)

    def embed_query(self, text):
        return self.model.encode(self.query_prefix + text, normalize_embeddings=True, show_progress_bar=False)


# ----------------------------------------------------------------------------------------------------------
# Embedder 3: an embeddings deployment in the cloud (OpenAI embeddings API on Microsoft Foundry)
# ----------------------------------------------------------------------------------------------------------
class CloudEmbedder:
    def __init__(self, deployment, dimensions=None):
        self.client, self.deployment, self.dimensions = cloud_client(), deployment, dimensions
        self.tokens = 0                              # embeddings are billed per input token
        self.where = "cloud API"

    def _embed(self, texts):
        options = {"dimensions": self.dimensions} if self.dimensions else {}   # text-embedding-3 only
        vectors = []
        for i in range(0, len(texts), 64):           # one request carries many texts
            response = self.client.embeddings.create(model=self.deployment, input=texts[i:i + 64], **options)
            self.tokens += response.usage.total_tokens
            vectors += [item.embedding for item in response.data]
        matrix = np.array(vectors, dtype=np.float32)
        return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)

    def embed_documents(self, texts):
        return self._embed(texts)

    def embed_query(self, text):
        return self._embed([text])[0]


def openvino_embedder(args):
    embedder = Embedder()                            # rag_core: TextEmbeddingPipeline, bge-base-en-v1.5 int8
    embedder.where = "OpenVINO, on this laptop (reads 512 tokens)"
    return embedder


EMBEDDERS = {
    "openvino": ("bge-base-en-v1.5 int8 (OpenVINO GenAI)", openvino_embedder),
    "st-bge": ("BAAI/bge-base-en-v1.5 (sentence-transformers)",
               lambda a: SentenceTransformerEmbedder("BAAI/bge-base-en-v1.5", "" if a.no_instruction else QUERY_INSTRUCTION)),
    "st-minilm": ("all-MiniLM-L6-v2 (sentence-transformers)",
                  lambda a: SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L6-v2")),
    "st": ("--st-model (sentence-transformers)",
           lambda a: SentenceTransformerEmbedder(a.st_model, "" if a.no_instruction else a.st_query_prefix)),
    "cloud": ("--cloud-model (embeddings API)", lambda a: CloudEmbedder(a.cloud_model)),
    "cloud-256": ("--cloud-model, --cloud-dimensions", lambda a: CloudEmbedder(a.cloud_model, a.cloud_dimensions)),
}
DEFAULT = ["openvino", "st-bge", "st-minilm", "cloud", "cloud-256"]
CATEGORIES = ["fact", "paraphrase", "exact_code", "stale", "multi_hop"]


def label(key, args):
    if key == "st":
        return f"{args.st_model} (sentence-transformers)"
    if key == "cloud":
        return f"{args.cloud_model} (embeddings API)"
    if key == "cloud-256":
        return f"{args.cloud_model}, dimensions={args.cloud_dimensions}"
    return EMBEDDERS[key][0]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--embedders", nargs="+", default=DEFAULT, choices=list(EMBEDDERS))
    parser.add_argument("--k", type=int, default=3, help="chunks returned per question")
    parser.add_argument("--query", help="show the top chunks of every embedder for one query instead of the table")
    parser.add_argument("--st-model", default="BAAI/bge-small-en-v1.5", help="Hugging Face model for the 'st' row")
    parser.add_argument("--st-query-prefix", default=QUERY_INSTRUCTION, help="text put in front of queries for the 'st' row")
    parser.add_argument("--no-instruction", action="store_true", help="st rows: no instruction in front of queries")
    parser.add_argument("--cloud-model", default=os.environ.get("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-large"),
                        help="name of your embeddings deployment")
    parser.add_argument("--cloud-dimensions", type=int, default=256, help="vector length for the cloud-256 row")
    args = parser.parse_args()

    chunks = make_chunks(load_documents(), "markdown", 500)
    questions = load_golden()
    with_evidence = sum(1 for q in questions if q["evidence"])
    print(f"{len(chunks)} chunks (markdown, 500 characters, contextual headers), vector search, top {args.k}, "
          f"{with_evidence} questions\n")
    if not args.query:
        print(f"{'embedder':52s} {'d':>5s} {'index s':>8s} {'ms/query':>9s} {'recall':>7s} {'hit':>6s} {'MRR':>6s}   "
              + " ".join(f"{c[:9]:>9s}" for c in CATEGORIES) + "   (hit@k per category)")
        print("-" * 151)

    notes = []
    for key in args.embedders:
        name = label(key, args)
        try:
            embedder = EMBEDDERS[key][1](args)
            started = time.perf_counter()
            retriever = Retriever(chunks, embedder, headers=True)        # embeds all chunks: this is the index
            index_seconds = time.perf_counter() - started
        except Exception as error:                                       # a missing model or deployment: say so, go on
            print(f"{name:52s} skipped: {type(error).__name__}: {str(error)[:150]}")
            continue

        if args.query:
            started = time.perf_counter()
            hits = retriever.search(args.query, k=args.k, mode="vector")
            print(f"{name}  (d = {retriever.vectors.shape[1]}, {(time.perf_counter() - started) * 1000:.0f} ms)")
            for rank, hit in enumerate(hits, start=1):
                print(f"   {rank}. {hit.score:6.3f}  {hit.chunk.label[:58]:58s} | {' '.join(hit.chunk.text.split())[:60]}")
            print()
            continue

        started = time.perf_counter()
        m = retrieval_metrics(questions, lambda q: retriever.search(q, k=args.k, mode="vector"), k=args.k)
        ms = (time.perf_counter() - started) * 1000 / m["n"]
        print(f"{name:52s} {retriever.vectors.shape[1]:5d} {index_seconds:8.1f} {ms:9.0f} {m['recall']:7.2f} {m['hit']:6.2f} "
              f"{m['mrr']:6.2f}   " + " ".join(f"{m['by_category'][c]['hit']:9.2f}" for c in CATEGORIES))
        megabytes = retriever.vectors.nbytes / 1e6
        note = f"{name}: {embedder.where}; index {retriever.vectors.shape[0]} x {retriever.vectors.shape[1]} float32 = {megabytes:.2f} MB"
        if getattr(embedder, "tokens", 0):
            note += f"; {embedder.tokens:,} tokens sent to the API (chunks + questions)"
        notes.append(note)

    if notes:
        print("\n" + "\n".join("  " + note for note in notes))
        print("\nSame chunks, same questions, same search code: only the embedder changed. 'index s' is the time to "
              "embed the\nchunks, after the model is loaded. ms/query for the cloud rows is mostly network time.")


if __name__ == "__main__":
    main()
