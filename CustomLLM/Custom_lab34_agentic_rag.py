"""
Lab 34 - Agentic RAG: retrieval becomes a tool, and the model decides when and what to search.

Classic RAG (Labs 31-33) searches ONCE, with the user's words, before the model has thought at all. That fails
when the answer needs two facts that live in different places:

    "How many PTO days does the engineering manager who owns DataSync get in 2026?"
        fact 1  who manages the team that owns DataSync, and when did they join?   (engineering handbook)
        fact 2  how many PTO days for that many years of service?                   (time off policy)

Here the model gets one tool, search_knowledge_base(query), and runs the agent loop you wrote in Lab 17:

    1. the model reads the question and asks for a search (its own query, not the user's words)
    2. we run the search (hybrid + rerank from Lab 33) and return numbered sources
    3. the model reads them and either searches again with a better query or answers with citations
    4. repeat until it answers, or until --max-turns

Setup: the two bge models of Lab 33 and the same .env as Lab 01.

Run from the repo root:
    python CustomLLM/Custom_lab34_agentic_rag.py
    python CustomLLM/Custom_lab34_agentic_rag.py --compare         # single-shot RAG next to agentic RAG
    python CustomLLM/Custom_lab34_agentic_rag.py --question "What does a university pay per month for the cheapest CloudManager Pro plan?"
    python CustomLLM/Custom_lab34_agentic_rag.py --question "What is Zefira's stock ticker symbol?"

Exercises:
    - Run a simple question ("What is DS-4120?"). How many searches does the agent make? What did that cost
      in tokens and seconds compared with --compare's single shot?
    - Set --max-turns 1. Which questions break?
    - Add a second tool, list_documents(), that returns the file names and titles. Does the agent search better?

Behind a corporate proxy with a private Foundry resource: add .openai.azure.com to NO_PROXY (README_Reproduce_Demo.md).
"""
import argparse
import json
import time

from rag_core import answer, build_retriever, cloud_client, deployment

INSTRUCTIONS = (
    "You are the knowledge-base assistant of the company Zefira. Company facts come ONLY from the "
    "search_knowledge_base tool - never from memory. "
    "A question that combines several facts needs several searches: search for one fact, read the result, then "
    "search for the next with a specific query. If a search does not return what you need, rephrase and search again. "
    "If sources disagree, use the one that is current and say that the other is outdated. "
    "Cite sources like [2]. If the knowledge base does not contain the answer after you searched, say so - do not guess. "
    "Answer in at most 80 words and show any arithmetic in one line.")

SEARCH_TOOL = {
    "type": "function",
    "name": "search_knowledge_base",
    "description": "Search Zefira's internal knowledge base (policies, product guides, pricing, error codes, "
                   "support runbook, engineering handbook, release notes). Returns the most relevant passages.",
    "parameters": {"type": "object",
                   "properties": {"query": {"type": "string",
                                            "description": "A specific search query about ONE fact, e.g. "
                                                           "'engineering manager of the team that owns DataSync'"}},
                   "required": ["query"], "additionalProperties": False},
    "strict": True,
}


def agentic_answer(question, retriever, k=3, max_turns=6, effort="low", trace=print):
    """The agent loop. Returns a dict with the answer, the numbered sources it saw, and what the run cost."""
    client, model = cloud_client(), deployment()
    items = [{"role": "user", "content": question}]
    sources = []                        # every chunk shown to the model, in citation order: sources[0] is [1]
    searches, tokens_in, tokens_out, start = [], 0, 0, time.time()

    for turn in range(1, max_turns + 1):
        response = client.responses.create(model=model, instructions=INSTRUCTIONS, input=items,
                                           tools=[SEARCH_TOOL], reasoning={"effort": effort})
        tokens_in += response.usage.input_tokens
        tokens_out += response.usage.output_tokens
        calls = [o for o in response.output if o.type == "function_call"]
        if not calls:                   # no tool call = the final answer
            return {"answer": response.output_text.strip(), "sources": sources, "searches": searches,
                    "turns": turn, "input_tokens": tokens_in, "output_tokens": tokens_out, "model": model,
                    "seconds": round(time.time() - start, 1)}
        items += response.output        # keep the model's reasoning and tool calls in the history

        for call in calls:
            query = json.loads(call.arguments)["query"]
            searches.append(query)
            lines = []
            for hit in retriever.search(query, k=k, mode="hybrid+rerank"):
                if hit.chunk not in sources:        # a chunk found twice keeps its first number
                    sources.append(hit.chunk)
                number = sources.index(hit.chunk) + 1
                lines.append(f"[{number}] {hit.chunk.label}\n{hit.chunk.text}")
            trace(f'  turn {turn}: search("{query}")')
            for line in lines:
                trace("           -> " + line.splitlines()[0])
            items.append({"type": "function_call_output", "call_id": call.call_id, "output": "\n\n".join(lines)})

    return {"answer": f"(stopped after {max_turns} turns without a final answer)", "sources": sources,
            "searches": searches, "turns": max_turns, "input_tokens": tokens_in, "output_tokens": tokens_out,
            "model": model, "seconds": round(time.time() - start, 1)}


def main():
    parser = argparse.ArgumentParser(description="Lab 34: agentic RAG")
    parser.add_argument("--question",
                        default="How many PTO days does the engineering manager who owns DataSync get in 2026?")
    parser.add_argument("--k", type=int, default=3, help="chunks returned per search")
    parser.add_argument("--max-turns", type=int, default=6)
    parser.add_argument("--effort", default="low", choices=["low", "medium", "high", "xhigh", "max"])
    parser.add_argument("--compare", action="store_true", help="also run single-shot RAG on the same question")
    args = parser.parse_args()

    print("Building the index (markdown chunks, contextual headers, hybrid + rerank)...")
    retriever = build_retriever()
    print(f"{len(retriever.chunks)} chunks indexed\n\nQuestion: {args.question}\n")

    if args.compare:
        hits = retriever.search(args.question, k=args.k, mode="hybrid+rerank")
        single = answer(args.question, hits)
        print("--- SINGLE-SHOT RAG: one search with the user's words, then answer ---")
        for n, hit in enumerate(hits, start=1):
            print(f"  [{n}] {hit.chunk.label}")
        print(f"\n{single['answer']}")
        print(f"\n    1 search | {single['input_tokens']} input tokens | {single['seconds']}s\n")
        print("--- AGENTIC RAG: the model searches until it has what it needs ---")

    result = agentic_answer(args.question, retriever, k=args.k, max_turns=args.max_turns, effort=args.effort)
    print(f"\n{result['answer']}\n")
    for n, chunk in enumerate(result["sources"], start=1):
        print(f"  [{n}] {chunk.label}")
    count = len(result["searches"])
    print(f"\n    {count} search{'es' if count != 1 else ''} in {result['turns']} model turns | "
          f"{result['input_tokens']} input tokens | {result['seconds']}s | {result['model']}")


if __name__ == "__main__":
    main()
