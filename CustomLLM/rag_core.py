"""
rag_core.py - the RAG building blocks used by Labs 32-36.

Lab 31 writes the whole pipeline in one file so you can read it top to bottom. This module packs the same
steps into small functions and classes, so that each later lab can focus on one idea:

    load_documents()                                 documents/*.md and *.txt (plus *.pdf when pypdf is installed)
    chunk_fixed / chunk_recursive / chunk_markdown   three ways to cut a document            (Lab 32)
    Embedder                                         local embeddings, OpenVINO + bge-base    (Labs 32-36)
    BM25                                             keyword search, written out in full      (Lab 33)
    rrf()                                            Reciprocal Rank Fusion of ranked lists   (Lab 33)
    Reranker                                         cross-encoder, OpenVINO + bge-reranker   (Lab 33)
    Retriever                                        one object, four modes: vector | bm25 | hybrid | hybrid+rerank
    answer()                                         grounded answer with [n] citations: cloud model or local Qwen3
    retrieval_metrics()                              recall@k, hit@k and MRR against golden_set.json

Models (download once into the repo root, see CustomLLM/README.md):
    bge-base-en-v1.5-int8-ov      embeddings, 768 dimensions
    bge-reranker-base-int8-ov     reranker
    Qwen3-1.7B-int4-ov            only for --local answers
The cloud model is your Microsoft Foundry deployment, with the same .env keys as Lab 01.
"""
import json
import math
import os
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import openvino_genai as ov_genai
from dotenv import load_dotenv

load_dotenv()

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
DOCS_DIR = HERE / "documents"
GOLDEN_SET = HERE / "golden_set.json"
EMBED_MODEL = REPO_ROOT / "bge-base-en-v1.5-int8-ov"
RERANK_MODEL = REPO_ROOT / "bge-reranker-base-int8-ov"
LOCAL_LLM = REPO_ROOT / "Qwen3-1.7B-int4-ov"
DEVICE = os.environ.get("LAB_DEVICE", "CPU")

# bge models were trained with this prefix on the query side only (not on the documents).
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

ANSWER_INSTRUCTIONS = (
    "You answer questions about the company Zefira using ONLY the numbered sources in the user message. "
    "Cite the sources you used like [1] or [2][3]. "
    "If sources disagree, use the one that is current and say that the other is outdated. "
    "If the sources do not contain the answer, say that the knowledge base does not say - do not guess. "
    "Answer in at most 80 words.")


# ----------------------------------------------------------------------------------------------------------
# 1. Load
# ----------------------------------------------------------------------------------------------------------
@dataclass
class Doc:
    name: str       # file name, e.g. "hr_time_off_policy.md"
    title: str      # first "# " heading, or the file name
    text: str


def load_documents(folder=DOCS_DIR):
    """Read every .md / .txt file (and .pdf when pypdf is installed) in the folder."""
    docs = []
    for path in sorted(Path(folder).iterdir()):
        if path.suffix.lower() in (".md", ".txt"):
            text = path.read_text(encoding="utf-8")
        elif path.suffix.lower() == ".pdf":
            try:
                from pypdf import PdfReader
            except ImportError:
                print(f"  skipping {path.name}: pip install pypdf to read PDF files")
                continue
            text = "\n\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
        else:
            continue
        title = next((line[2:].strip() for line in text.splitlines() if line.startswith("# ")), path.name)
        docs.append(Doc(path.name, title, text))
    return docs


# ----------------------------------------------------------------------------------------------------------
# 2. Chunk
# ----------------------------------------------------------------------------------------------------------
@dataclass
class Chunk:
    doc: str        # file name of the document
    title: str      # document title
    section: str    # heading path inside the document ("" when the chunker does not know it)
    text: str

    @property
    def label(self):
        return self.doc + (" > " + self.section if self.section else "")

    def indexed_text(self, with_header):
        """The text that is embedded and keyword-indexed. A contextual header tells the retriever where the
        chunk comes from: a pricing table row means little without the product name above it."""
        if not with_header:
            return self.text
        header = self.title + (" > " + self.section if self.section else "")
        return header + "\n" + self.text


def chunk_fixed(doc, size=500, overlap=50):
    """Baseline: a sliding window of `size` characters. Cuts through sentences and tables."""
    step = max(1, size - overlap)
    pieces = [doc.text[i:i + size] for i in range(0, len(doc.text), step)]
    return [Chunk(doc.name, doc.title, "", p) for p in pieces if p.strip()]


def _split_long(piece, size):
    """A paragraph longer than `size` is split on line ends, and a line longer than `size` by characters."""
    if len(piece) <= size:
        return [piece]
    out = []
    for line in piece.split("\n"):
        out += [line[i:i + size] for i in range(0, len(line), size)] if len(line) > size else [line]
    return out


def _pack(pieces, size, joiner):
    """Greedy packing: add pieces to the current chunk until the next one would not fit."""
    chunks, current = [], ""
    for piece in pieces:
        if current and len(current) + len(joiner) + len(piece) > size:
            chunks.append(current)
            current = piece
        else:
            current = current + joiner + piece if current else piece
    if current.strip():
        chunks.append(current)
    return chunks


def _paragraph_chunks(text, size):
    """Cut on blank lines first (paragraphs, whole tables), on line ends only when a paragraph is too long."""
    out = []
    for paragraph in (p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()):
        if len(paragraph) <= size:
            out.append(paragraph)
        else:
            out += _pack(_split_long(paragraph, size), size, "\n")
    return _pack(out, size, "\n\n")


def chunk_recursive(doc, size=500):
    """Structure-aware: keep paragraphs and tables whole where possible, then pack them up to `size`."""
    return [Chunk(doc.name, doc.title, "", t) for t in _paragraph_chunks(doc.text, size)]


def chunk_markdown(doc, size=500):
    """Heading-aware: a chunk never crosses a heading, and remembers the heading path it sits under."""
    chunks, path, buffer = [], [], []

    def flush():
        section = " > ".join(path)
        chunks.extend(Chunk(doc.name, doc.title, section, t) for t in _paragraph_chunks("\n".join(buffer), size))
        buffer.clear()

    for line in doc.text.splitlines():
        heading = re.match(r"^(#{1,4})\s+(.*)", line)
        if heading:
            flush()
            level = len(heading.group(1))
            if level > 1:                                    # the "# " title is already in Chunk.title
                path[:] = path[:level - 2] + [heading.group(2).strip()]
        else:
            buffer.append(line)
    flush()
    return chunks


CHUNKERS = {"fixed": chunk_fixed, "recursive": chunk_recursive, "markdown": chunk_markdown}


def make_chunks(docs, strategy="markdown", size=500, overlap=50):
    if strategy == "fixed":
        return [c for d in docs for c in chunk_fixed(d, size, overlap)]
    return [c for d in docs for c in CHUNKERS[strategy](d, size)]


# ----------------------------------------------------------------------------------------------------------
# 3. Embed  (local: OpenVINO GenAI TextEmbeddingPipeline)
# ----------------------------------------------------------------------------------------------------------
def _need(model_dir):
    if not Path(model_dir).is_dir():
        name = Path(model_dir).name
        raise SystemExit(f"Model folder not found: {model_dir}\n"
                         f"Download it once from the repo root:\n"
                         f"    hf download OpenVINO/{name} --local-dir {name}")


class Embedder:
    """Text -> unit-length vectors. Similar meaning gives a high dot product (= cosine similarity)."""

    def __init__(self, model_dir=EMBED_MODEL, device=DEVICE):
        _need(model_dir)
        config = ov_genai.TextEmbeddingPipeline.Config()
        config.normalize = True                      # unit length, so dot product == cosine similarity
        config.query_instruction = QUERY_INSTRUCTION
        config.max_length = 512                      # the model reads at most 512 tokens; the rest is cut off
        self.pipe = ov_genai.TextEmbeddingPipeline(str(model_dir), device, config)

    def embed_documents(self, texts, batch=32):
        vectors = []
        for i in range(0, len(texts), batch):
            vectors += self.pipe.embed_documents(texts[i:i + batch])
        return np.array(vectors, dtype=np.float32)

    def embed_query(self, text):
        return np.array(self.pipe.embed_query(text), dtype=np.float32)


# ----------------------------------------------------------------------------------------------------------
# 4. Keyword search: BM25, written out
# ----------------------------------------------------------------------------------------------------------
def tokenize(text):
    """Lower-case words. A hyphen inside a token is kept, so the error code 'DS-4071' stays ONE token."""
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())


class BM25:
    """Okapi BM25. A rare query word that appears often in a short chunk scores high."""

    def __init__(self, texts, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.counts = [Counter(tokenize(t)) for t in texts]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.average = sum(self.lengths) / max(1, len(self.lengths))
        n = len(texts)
        chunks_with = Counter(term for c in self.counts for term in c)
        self.idf = {term: math.log(1 + (n - df + 0.5) / (df + 0.5)) for term, df in chunks_with.items()}

    def scores(self, query):
        out = np.zeros(len(self.counts), dtype=np.float32)
        for term in set(tokenize(query)):
            if term not in self.idf:
                continue
            for i, count in enumerate(self.counts):
                tf = count.get(term, 0)
                if tf:
                    norm = tf + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.average)
                    out[i] += self.idf[term] * tf * (self.k1 + 1) / norm
        return out


# ----------------------------------------------------------------------------------------------------------
# 5. Fuse and rerank
# ----------------------------------------------------------------------------------------------------------
def rrf(rankings, k=60):
    """Reciprocal Rank Fusion. Each list votes 1 / (k + rank); no need to compare cosine with BM25 scores."""
    votes = Counter()
    for ranking in rankings:
        for rank, index in enumerate(ranking, start=1):
            votes[index] += 1.0 / (k + rank)
    return [index for index, _ in votes.most_common()]


class Reranker:
    """Cross-encoder: reads the question and one chunk TOGETHER and scores the pair. Slower than comparing
    two vectors, more accurate - so use it only on the short list the first-stage search returns."""

    def __init__(self, model_dir=RERANK_MODEL, device=DEVICE):
        _need(model_dir)
        config = ov_genai.TextRerankPipeline.Config()
        config.top_n = 100
        config.max_length = 512
        self.pipe = ov_genai.TextRerankPipeline(str(model_dir), device, config)

    def rerank(self, query, texts):
        """Returns [(index into texts, score)] best first."""
        return self.pipe.rerank(query, texts)


# ----------------------------------------------------------------------------------------------------------
# 6. Retriever: vector | bm25 | hybrid | hybrid+rerank
# ----------------------------------------------------------------------------------------------------------
MODES = ["vector", "bm25", "hybrid", "hybrid+rerank"]


@dataclass
class Hit:
    chunk: Chunk
    score: float
    how: str        # which search produced the score


class Retriever:
    def __init__(self, chunks, embedder, reranker=None, headers=True):
        self.chunks, self.embedder, self.reranker = chunks, embedder, reranker
        self.texts = [c.indexed_text(headers) for c in chunks]
        self.vectors = embedder.embed_documents(self.texts)          # shape (number of chunks, 768)
        self.bm25 = BM25(self.texts)

    def _vector_ranking(self, query):
        scores = self.vectors @ self.embedder.embed_query(query)     # cosine similarity with every chunk
        return list(np.argsort(-scores)), scores

    def _bm25_ranking(self, query):
        scores = self.bm25.scores(query)
        return [i for i in np.argsort(-scores) if scores[i] > 0], scores

    def search(self, query, k=5, mode="hybrid+rerank", candidates=20):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if mode == "vector":
            ranking, scores = self._vector_ranking(query)
            return [Hit(self.chunks[i], float(scores[i]), "cosine") for i in ranking[:k]]
        if mode == "bm25":
            ranking, scores = self._bm25_ranking(query)
            return [Hit(self.chunks[i], float(scores[i]), "bm25") for i in ranking[:k]]

        vector_ranking, _ = self._vector_ranking(query)
        bm25_ranking, _ = self._bm25_ranking(query)
        fused = rrf([vector_ranking[:candidates], bm25_ranking[:candidates]])
        if mode == "hybrid":
            return [Hit(self.chunks[i], 1.0 / (rank + 1), "rrf rank") for rank, i in enumerate(fused[:k])]

        if self.reranker is None:
            self.reranker = Reranker()
        shortlist = fused[:candidates]
        reranked = self.reranker.rerank(query, [self.texts[i] for i in shortlist])
        return [Hit(self.chunks[shortlist[j]], float(score), "rerank") for j, score in reranked[:k]]


def build_retriever(strategy="markdown", size=500, headers=True, folder=DOCS_DIR, embedder=None, reranker=None):
    """The default pipeline of Labs 34-36: heading-aware chunks with contextual headers."""
    chunks = make_chunks(load_documents(folder), strategy, size)
    return Retriever(chunks, embedder or Embedder(), reranker, headers)


# ----------------------------------------------------------------------------------------------------------
# 7. Generate: a grounded answer with citations
# ----------------------------------------------------------------------------------------------------------
def format_sources(hits):
    """Numbered sources, each with its origin, so the model can cite [n] and a person can check it."""
    return "\n\n".join(f"[{n}] {hit.chunk.label}\n{hit.chunk.text}" for n, hit in enumerate(hits, start=1))


def cloud_client():
    from openai import OpenAI
    key, endpoint = os.environ.get("AZURE_OPENAI_API_KEY"), os.environ.get("AZURE_OPENAI_ENDPOINT")
    if not key or not endpoint:
        raise SystemExit("Set AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY and AZURE_OPENAI_DEPLOYMENT in .env "
                         "(see Lab 01), or run with --local.")
    return OpenAI(api_key=key, base_url=endpoint.rstrip("/") + "/openai/v1/")


def deployment():
    return os.environ.get("AZURE_OPENAI_DEPLOYMENT", "gpt-6.1-sol")


def ask_cloud(instructions, user_text, effort="low"):
    """One call to your Foundry deployment (Responses API). Returns (text, input tokens, output tokens)."""
    resp = cloud_client().responses.create(model=deployment(), instructions=instructions, input=user_text,
                                           reasoning={"effort": effort})
    return resp.output_text.strip(), resp.usage.input_tokens, resp.usage.output_tokens


_local_pipe = None


def ask_local(instructions, user_text, max_new_tokens=220):
    """The same call on a local OpenVINO model. Nothing leaves the laptop."""
    global _local_pipe
    if _local_pipe is None:
        _need(LOCAL_LLM)
        _local_pipe = ov_genai.LLMPipeline(str(LOCAL_LLM), DEVICE)
    # Qwen3 thinks step by step by default; "/no_think" makes it answer directly.
    text = str(_local_pipe.generate(instructions + "\n\n" + user_text + " /no_think", max_new_tokens=max_new_tokens))
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def answer(question, hits, local=False):
    """Answer from the retrieved chunks only. Returns a dict with the answer and what it cost."""
    user_text = f"Sources:\n\n{format_sources(hits)}\n\nQuestion: {question}"
    start = time.time()
    if local:
        text, tokens_in, tokens_out, model = ask_local(ANSWER_INSTRUCTIONS, user_text), None, None, LOCAL_LLM.name
    else:
        text, tokens_in, tokens_out = ask_cloud(ANSWER_INSTRUCTIONS, user_text)
        model = deployment()
    return {"answer": text, "model": model, "seconds": round(time.time() - start, 1),
            "input_tokens": tokens_in, "output_tokens": tokens_out}


# ----------------------------------------------------------------------------------------------------------
# 8. Measure retrieval against the golden set
# ----------------------------------------------------------------------------------------------------------
def load_golden(path=GOLDEN_SET):
    return json.loads(Path(path).read_text(encoding="utf-8"))["questions"]


def normalise(text):
    """Ignore markdown bold, case and line breaks when looking for a piece of evidence."""
    return re.sub(r"\s+", " ", text.replace("*", "")).lower().strip()


def evidence_ranks(evidence, chunks):
    """For each evidence string: the 1-based rank of the first retrieved chunk that contains it, or None.
    The chunk's label counts too: it is shown to the model, and a heading-aware chunk keeps its heading there."""
    texts = [normalise(c.label + "\n" + c.text) for c in chunks]
    return [next((rank for rank, text in enumerate(texts, start=1) if normalise(item) in text), None)
            for item in evidence]


def retrieval_metrics(questions, search, k=5):
    """search(question) -> hits. Unanswerable questions (no evidence) are left out.

    recall@k  share of the evidence pieces found in the top k
    hit@k     share of questions for which ALL their evidence is in the top k (what a multi-hop answer needs)
    MRR       mean of 1 / rank of the first chunk that holds any evidence
    """
    rows = []
    for q in questions:
        if not q["evidence"]:
            continue
        ranks = evidence_ranks(q["evidence"], [hit.chunk for hit in search(q["question"])[:k]])
        found = [r for r in ranks if r is not None]
        rows.append({"id": q["id"], "category": q["category"], "recall": len(found) / len(ranks),
                     "hit": float(len(found) == len(ranks)), "rr": 1.0 / min(found) if found else 0.0})

    def mean(items, key):
        return sum(r[key] for r in items) / len(items) if items else 0.0

    by_category = {}
    for category in sorted({r["category"] for r in rows}):
        subset = [r for r in rows if r["category"] == category]
        by_category[category] = {"n": len(subset), "hit": mean(subset, "hit"), "mrr": mean(subset, "rr")}
    return {"n": len(rows), "recall": mean(rows, "recall"), "hit": mean(rows, "hit"), "mrr": mean(rows, "rr"),
            "by_category": by_category, "rows": rows}


if __name__ == "__main__":
    documents = load_documents()
    print(f"{len(documents)} documents, {sum(len(d.text) for d in documents):,} characters")
    for strategy in CHUNKERS:
        print(f"  {strategy:10s} size 500 -> {len(make_chunks(documents, strategy, 500)):4d} chunks")
    retriever = build_retriever()
    for hit in retriever.search("What does DS-4071 mean?", k=3):
        print(f"  {hit.score:7.3f} {hit.how:7s} {hit.chunk.label}")
