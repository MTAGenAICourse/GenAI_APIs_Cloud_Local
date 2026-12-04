"""
Lab 31 - RAG from scratch: no framework, every step on screen.

A model only knows its training data. Retrieval-Augmented Generation gives it YOUR documents at question time:

    INDEX (once)      1. load     read the files in CustomLLM/documents
                      2. chunk    cut them into pieces small enough to be about one thing
                      3. embed    turn every chunk into a vector (local model, OpenVINO)
    ANSWER (per question)
                      4. retrieve embed the question, take the chunks with the most similar vectors
                      5. augment  paste those chunks into the prompt, numbered
                      6. generate the model answers from the sources and cites them

The script asks the same question twice - without and with retrieval - so you can see what RAG changes.
The documents describe "Zefira", a company invented for this course: the model cannot know the answers.

Setup (once, from the repo root):
    hf download OpenVINO/bge-base-en-v1.5-int8-ov --local-dir bge-base-en-v1.5-int8-ov
    .env with AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY, AZURE_OPENAI_DEPLOYMENT (as in Lab 01)

Run from the repo root:
    python CustomLLM/Custom_lab31_rag_from_scratch.py
    python CustomLLM/Custom_lab31_rag_from_scratch.py --question "What does DS-4071 mean?" --k 3
    python CustomLLM/Custom_lab31_rag_from_scratch.py --question "What is Zefira's stock ticker?"
    python CustomLLM/Custom_lab31_rag_from_scratch.py --retrieve-only        # no cloud call, no key needed

Exercises:
    - Change --chunk-size to 150 and to 2000. What happens to the retrieved chunks and to the answer?
    - Ask "How many days per week can employees work remotely?". Two documents disagree. Which one wins, and why?
    - Ask something that needs two documents ("How many PTO days does the manager who owns DataSync get?").
      Lab 34 fixes what you see here.

Behind a corporate proxy with a private Foundry resource: add .openai.azure.com to NO_PROXY (README_Reproduce_Demo.md).
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import openvino_genai as ov_genai
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
DOCS_DIR = HERE / "documents"
EMBED_MODEL = HERE.parent / "bge-base-en-v1.5-int8-ov"

INSTRUCTIONS_PLAIN = "Answer the question about the company Zefira in at most 60 words."
INSTRUCTIONS_RAG = (
    "You answer questions about the company Zefira using ONLY the numbered sources in the user message. "
    "Cite the sources you used like [1]. If the sources do not contain the answer, say that the knowledge "
    "base does not say - do not guess. Answer in at most 60 words.")


def ask_model(instructions, user_text):
    """One call to your Foundry deployment (Responses API), exactly as in Lab 01."""
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["AZURE_OPENAI_API_KEY"],
                    base_url=os.environ["AZURE_OPENAI_ENDPOINT"].rstrip("/") + "/openai/v1/")
    response = client.responses.create(model=os.environ.get("AZURE_OPENAI_DEPLOYMENT", "gpt-6.1-sol"),
                                       instructions=instructions, input=user_text, reasoning={"effort": "low"})
    return response.output_text.strip(), response.usage.input_tokens


def main():
    parser = argparse.ArgumentParser(description="Lab 31: RAG from scratch")
    parser.add_argument("--question", default="How many PTO days do employees get after 3 years?")
    parser.add_argument("--k", type=int, default=4, help="how many chunks to retrieve")
    parser.add_argument("--chunk-size", type=int, default=600, help="characters per chunk")
    parser.add_argument("--overlap", type=int, default=100, help="characters shared by neighbouring chunks")
    parser.add_argument("--retrieve-only", action="store_true", help="stop after step 4 (no cloud call)")
    args = parser.parse_args()
    load_dotenv()

    # 1. LOAD ----------------------------------------------------------------------------------------------
    documents = {path.name: path.read_text(encoding="utf-8") for path in sorted(DOCS_DIR.glob("*.md"))}
    print(f"1. load      {len(documents)} documents, {sum(len(t) for t in documents.values()):,} characters")

    # 2. CHUNK ---------------------------------------------------------------------------------------------
    # The simplest chunker: a window of N characters that slides forward by N - overlap.
    chunks = []                                                # list of (document name, chunk text)
    for name, text in documents.items():
        for start in range(0, len(text), args.chunk_size - args.overlap):
            chunks.append((name, text[start:start + args.chunk_size]))
    print(f"2. chunk     {len(chunks)} chunks of up to {args.chunk_size} characters, overlap {args.overlap}")

    # 3. EMBED ---------------------------------------------------------------------------------------------
    # One vector per chunk. normalize=True makes every vector length 1, so the dot product of two vectors
    # IS their cosine similarity.
    config = ov_genai.TextEmbeddingPipeline.Config()
    config.normalize = True
    config.query_instruction = "Represent this sentence for searching relevant passages: "   # bge: queries only
    embedder = ov_genai.TextEmbeddingPipeline(str(EMBED_MODEL), "CPU", config)
    start = time.time()
    vectors = np.array(embedder.embed_documents([text for _, text in chunks]), dtype=np.float32)
    print(f"3. embed     matrix {vectors.shape} in {time.time() - start:.1f}s on CPU - this matrix is the 'vector database'")

    # 4. RETRIEVE ------------------------------------------------------------------------------------------
    question_vector = np.array(embedder.embed_query(args.question), dtype=np.float32)
    scores = vectors @ question_vector                         # cosine similarity with every chunk at once
    top = np.argsort(-scores)[:args.k]
    print(f'4. retrieve  "{args.question}"')
    for rank, index in enumerate(top, start=1):
        name, text = chunks[index]
        print(f"     [{rank}] {scores[index]:.3f}  {name:42s} | {' '.join(text.split())[:60]}...")
    if args.retrieve_only:
        return

    # 5. AUGMENT -------------------------------------------------------------------------------------------
    sources = "\n\n".join(f"[{rank}] {chunks[i][0]}\n{chunks[i][1]}" for rank, i in enumerate(top, start=1))
    prompt = f"Sources:\n\n{sources}\n\nQuestion: {args.question}"
    print(f"5. augment   prompt = {args.k} numbered sources + the question ({len(prompt):,} characters)")

    # 6. GENERATE ------------------------------------------------------------------------------------------
    plain_answer, plain_tokens = ask_model(INSTRUCTIONS_PLAIN, args.question)
    rag_answer, rag_tokens = ask_model(INSTRUCTIONS_RAG, prompt)
    print("6. generate")
    print(f"\n--- WITHOUT retrieval ({plain_tokens} input tokens) ---\n{plain_answer}")
    print(f"\n--- WITH retrieval ({rag_tokens} input tokens) ---\n{rag_answer}")


if __name__ == "__main__":
    main()
