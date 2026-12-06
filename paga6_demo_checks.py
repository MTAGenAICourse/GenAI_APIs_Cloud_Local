"""PAGA-6: the measurements behind the slides that the example scripts do not print themselves.

Run the first five commands from inside your clone of MTAGenAICourse/CustomLLM, with that project's
virtual environment active (they need langchain-openai, langchain-community, faiss-cpu and numpy, all in
its requirements.txt). The file itself can stay here: call it by its path. "robot" and "blend" need only
Pillow and numpy.
It reads the .env of the folder you run it in, like the examples: OPENAI_API_KEY, optionally
OPENAI_BASE_URL, OPENAI_CHAT_MODEL and OPENAI_EMBEDDING_MODEL (default: text-embedding-3-large).

    python paga6_demo_checks.py embed          slide 15: one embedding, its length and first values
    python paga6_demo_checks.py similarity     slide 16: "automobile accident" against five texts
    python paga6_demo_checks.py faiss-score    slide 17: the FAISS score is a squared L2 distance
    python paga6_demo_checks.py chunks         slide 13: chunk size 200 / 500 / 1000 on the test questions
    python paga6_demo_checks.py evaluate       slides 25-26: the README's evaluation, plus one line per test
    python paga6_demo_checks.py robot <photo> <folder>      slide 34: a 512x512 start image
    python paga6_demo_checks.py blend <folder> <out.png>    slides 33, 35: the pixel average of a folder

Details and expected output: README_PAGA6_Reproduce_Demo.md.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

DEFAULT_MODEL = "text-embedding-3-large"
TEXTS = ["automobile accident", "car crash", "vehicle collision", "the driver hit a tree",
         "auto insurance claim form", "recipe for chocolate cookies"]
# One list per question of test_cases.json: the facts a complete context must contain.
FACTS = [["up to 3 days per week", "VP approval"], ["Years 3-5: 20 days PTO"],
         ["CloudManager Pro", "DataSync", "SecureVault"], ["$99/month", "$299/month", "Custom pricing"],
         ["10 AM to 3 PM"]]


def embedding_model():
    from dotenv import find_dotenv, load_dotenv
    load_dotenv(find_dotenv(usecwd=True))       # the .env of the folder you run in, not the one next to this file
    return os.getenv("OPENAI_EMBEDDING_MODEL", DEFAULT_MODEL)


def embedder(model=None):
    from langchain_openai import OpenAIEmbeddings
    return OpenAIEmbeddings(model=model or embedding_model())


def load_documents(folder):
    from langchain_community.document_loaders import TextLoader
    files = sorted(Path(folder).glob("*.txt"))
    if not files:
        raise SystemExit(f"No .txt files in {folder}. Run rag_educational.py once: it writes the sample documents.")
    return [doc for f in files for doc in TextLoader(str(f), encoding="utf-8").load()]


def cmd_embed(args):
    vec = embedder().embed_query(args.text)
    print(f'model {embedding_model()}   text "{args.text}"')
    print(f"numbers per text: {len(vec)}")
    print(f"first five: {[round(x, 4) for x in vec[:5]]}")
    print(f"length of the vector: {np.linalg.norm(vec):.4f}")


def cmd_similarity(args):
    for model in [embedding_model()] + args.also:
        try:
            vectors = np.array(embedder(model).embed_documents(TEXTS))
        except Exception as error:                      # for example a model that is not deployed
            print(f"\n{model}: skipped ({type(error).__name__}: {str(error)[:90]})")
            continue
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        print(f'\n{model}  ({vectors.shape[1]} numbers per text)   cosine similarity to "{TEXTS[0]}"')
        for text, score in zip(TEXTS[1:], vectors[1:] @ vectors[0]):
            print(f"   {score:.3f}  {text}")


def cmd_faiss_score(args):
    from langchain_community.vectorstores import FAISS
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    emb = embedder()
    chunks = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100, length_function=len,
                                            separators=["\n\n", "\n", ". ", " ", ""]
                                            ).split_documents(load_documents(args.docs))
    store = FAISS.from_documents(chunks, emb)
    query = np.array(emb.embed_query(args.query))
    print(f'query "{args.query}"   {len(chunks)} chunks of up to 500 characters   model {embedding_model()}')
    print("   FAISS score   cosine   2 - 2*cosine   chunk")
    for doc, score in store.similarity_search_with_score(args.query, k=3):
        vec = np.array(emb.embed_query(doc.page_content))
        cosine = float(query @ vec / (np.linalg.norm(query) * np.linalg.norm(vec)))
        first_line = doc.page_content.strip().splitlines()[0][:45]
        print(f"   {score:11.4f}   {cosine:6.3f}   {2 - 2 * cosine:12.4f}   "
              f"{Path(doc.metadata['source']).name}: {first_line}")
    print("The FAISS score equals 2 - 2*cosine: it is the squared L2 distance. Lower = more similar.")


def cmd_chunks(args):
    from langchain_community.vectorstores import FAISS
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    documents = load_documents(args.docs)
    cases = json.loads(Path(args.cases).read_text(encoding="utf-8"))["test_cases"]
    if len(cases) != len(FACTS):
        raise SystemExit(f"{args.cases} has {len(cases)} test cases; this check knows the facts of the original {len(FACTS)}.")
    emb = embedder()
    print(f"{len(documents)} documents, {len(cases)} questions, the {args.k} closest chunks per question, model {embedding_model()}")
    print(f"   size  overlap  chunks  average  precision@{args.k}  complete  text per question")
    for size in (200, 500, 1000):
        # the same splitter call as rag_educational.experiment_chunk_sizes()
        chunks = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=size // 5).split_documents(documents)
        store = FAISS.from_documents(chunks, emb)
        precision = complete = characters = 0
        for case, facts in zip(cases, FACTS):
            hits = store.similarity_search(case["question"], k=args.k)
            files = [Path(hit.metadata["source"]).name for hit in hits]
            precision += sum(name in case["expected_sources"] for name in files) / len(files)
            text = "\n".join(hit.page_content for hit in hits)
            complete += all(fact in text for fact in facts)
            characters += len(text)
        average = sum(len(chunk.page_content) for chunk in chunks) / len(chunks)
        print(f"   {size:4d}  {size // 5:7d}  {len(chunks):6d}  {average:7.0f}  {precision / len(cases):11.2f}  "
              f"{complete} of {len(cases)}  {characters / len(cases):8.0f} characters")
    print("precision: share of the retrieved chunks that come from an expected file.  "
          "complete: the retrieved text holds every fact of the expected answer.")


def cmd_evaluate(args):
    embedding_model()                           # loads .env before the examples are imported
    sys.path.insert(0, str(Path.cwd()))
    from rag_chatbot import RAGChatbot
    from rag_evaluation import RAGEvaluator
    chatbot = RAGChatbot()                      # the snippet of the README, "Evaluating Your RAG System"
    chatbot.initialize()
    evaluator = RAGEvaluator(chatbot)
    evaluator.load_test_cases(args.cases)
    evaluator.run_all_tests()
    evaluator.print_report()
    print("\nPer test: relevance, source accuracy, verdict of the metric, then the answer to read yourself")
    for result in evaluator.results:
        print(f"\n{result.relevance_score:.2f}  {result.source_accuracy:.2f}  "
              f"{'PASS' if result.passed else 'FAIL'}  {result.question}")
        print("      " + " ".join(result.actual_answer.split())[:300])


def cmd_robot(args):
    from PIL import Image
    image = Image.open(args.photo).convert("RGB")
    width, height = image.size
    side = min(width, height)
    left, top = (width - side) // 2, (height - side) // 2
    Path(args.folder).mkdir(parents=True, exist_ok=True)
    out = Path(args.folder) / (Path(args.photo).stem.lower() + ".png")
    image.crop((left, top, left + side, top + side)).resize((512, 512)).save(out)
    print(f"{args.photo} ({width}x{height}) -> {out} (512x512)")


def cmd_blend(args):
    from PIL import Image
    files = sorted(f for f in Path(args.folder).iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})
    if not files:
        raise SystemExit(f"No images in {args.folder}")
    images = [np.array(Image.open(f).convert("RGB").resize((512, 512), Image.LANCZOS), dtype=np.float32) for f in files]
    # the same computation as ImageTrainingSet.get_style_reference(): every image with the same weight
    Image.fromarray(np.clip(sum(images) / len(images), 0, 255).astype(np.uint8)).save(args.out)
    print(f"pixel average of {len(files)} images ({', '.join(f.name for f in files)}) -> {args.out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("embed"); p.add_argument("--text", default="What is remote work?"); p.set_defaults(run=cmd_embed)
    p = sub.add_parser("similarity")
    p.add_argument("--also", nargs="*", default=["text-embedding-ada-002"], help="more embedding models to compare")
    p.set_defaults(run=cmd_similarity)
    p = sub.add_parser("faiss-score"); p.add_argument("--docs", default="documents")
    p.add_argument("--query", default="remote work"); p.set_defaults(run=cmd_faiss_score)
    p = sub.add_parser("chunks"); p.add_argument("--docs", default="documents")
    p.add_argument("--cases", default="test_cases.json"); p.add_argument("--k", type=int, default=3)
    p.set_defaults(run=cmd_chunks)
    p = sub.add_parser("evaluate"); p.add_argument("--cases", default="test_cases.json"); p.set_defaults(run=cmd_evaluate)
    p = sub.add_parser("robot"); p.add_argument("photo"); p.add_argument("folder"); p.set_defaults(run=cmd_robot)
    p = sub.add_parser("blend"); p.add_argument("folder"); p.add_argument("out"); p.set_defaults(run=cmd_blend)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
