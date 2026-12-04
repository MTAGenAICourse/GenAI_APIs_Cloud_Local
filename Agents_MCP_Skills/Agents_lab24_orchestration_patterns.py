"""
Lab 24 - Five ways to orchestrate model calls: the workflow patterns, in plain Python + asyncio.

Before you reach for a framework or a team of agents, most tasks fit one of five small patterns.
Each one is a few lines of Python around the same llm() call:

    chain       steps in a fixed order; plain code checks and computes between the model steps
    route       classify the input first, then send it to the specialist prompt for that class
    parallel    independent calls at the same time (fan-out), then one call combines them (aggregate)
    workers     a planner model decides the subtasks at run time; workers do them in parallel
    evaluator   one call writes, another judges against a rubric; repeat until it passes

In all five YOUR code decides what happens next - these are workflows, not agents. An agent (Labs 17, 25,
27) lets the model decide. Start with the simplest pattern that solves the task.

The task is the same everywhere: review the ShelfWatch project pitch (review_scenario.py).
Each run prints the trace, the number of model calls and the wall time, so you can compare the patterns.

Setup: the same .env as Lab 01 (AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY, AZURE_OPENAI_DEPLOYMENT).
Run from the repo root:
    python Agents_MCP_Skills/Agents_lab24_orchestration_patterns.py --pattern parallel
    python Agents_MCP_Skills/Agents_lab24_orchestration_patterns.py --pattern all
    python Agents_MCP_Skills/Agents_lab24_orchestration_patterns.py --pattern route --question "Are we allowed to film customers?"

Behind a corporate proxy with a private Foundry resource? See Agents_MCP_Skills/README_Workshop_Demo.md (NO_PROXY).
"""
import argparse
import asyncio
import json
import os
import sys
import textwrap
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI

from review_scenario import (COST, FEASIBILITY, PITCH, PITCH_NUMBERS, PRICE_PER_1M, PRIVACY, WRITER,
                             estimate_cost)

SPECIALISTS = {"feasibility": FEASIBILITY, "cost": COST, "privacy": PRIVACY}
# The cost reviewer gets exact numbers from the pricing tool; a model should not do this arithmetic.
COST_FACTS = "Exact cost of the plan as written, from the pricing tool: " + json.dumps(estimate_cost(**PITCH_NUMBERS))

client = None          # set in main()
deployment = ""
model_calls = 0


async def llm(instructions, text, schema=None):
    """One model call. With a JSON schema the answer is parsed JSON that matches it (structured output)."""
    global model_calls
    model_calls += 1
    options = {}
    if schema:
        options["text"] = {"format": {"type": "json_schema", "name": "answer", "strict": True, "schema": schema}}
    resp = await client.responses.create(model=deployment, instructions=instructions, input=text,
                                         reasoning={"effort": "low"}, **options)
    return json.loads(resp.output_text) if schema else resp.output_text.strip()


def brief(role):
    """What a specialist gets to read."""
    return PITCH + ("\n\n" + COST_FACTS if role == "cost" else "")


def show(label, value):
    """Print one trace step, wrapped and indented."""
    text = value if isinstance(value, str) else json.dumps(value)
    lines = textwrap.wrap(" ".join(text.split()), width=100) or [""]
    print(f"  [{label}] {lines[0]}")
    for line in lines[1:]:
        print(" " * (len(label) + 5) + line)


def obj(properties):
    """A strict JSON schema for an object in which every property is required."""
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


# --- 1. Prompt chaining -----------------------------------------------------------------------------------

async def chain():
    """extract (model) -> gate (code) -> compute (code) -> verdict (model)."""
    facts = await llm("Extract these facts from the pitch exactly as stated. Do not calculate anything.", PITCH,
                      schema=obj({"model": {"type": "string", "enum": list(PRICE_PER_1M)},
                                  "seconds_between_frames": {"type": "number"},
                                  "hours_per_day": {"type": "number"},
                                  "input_tokens_per_call": {"type": "integer"},
                                  "output_tokens_per_call": {"type": "integer"},
                                  "days": {"type": "integer"},
                                  "budget_usd": {"type": "number"}}))
    show("1 extract  model", facts)

    # Gate: plain code decides whether the chain may continue
    if facts["seconds_between_frames"] <= 0 or facts["budget_usd"] <= 0:
        show("gate      code ", "a number is missing from the pitch - stop here and ask the team")
        return

    # Arithmetic belongs in code: exact, free and testable
    calls_per_day = round(facts["hours_per_day"] * 3600 / facts["seconds_between_frames"])
    cost = estimate_cost(facts["model"], calls_per_day, facts["input_tokens_per_call"],
                         facts["output_tokens_per_call"], facts["days"])
    show("2 compute  code ", f"{calls_per_day} calls/day -> {json.dumps(cost)}")

    verdict = await llm(COST, f"{PITCH}\n\nExact cost from the pricing tool: {json.dumps(cost)}")
    show("3 verdict  model", verdict)


# --- 2. Routing -------------------------------------------------------------------------------------------

ROUTE_QUESTIONS = ["Will Phi-3.5-vision keep up with one frame every 2 seconds on a laptop CPU?",
                   "Can we afford to run this for a month?",
                   "Are we allowed to film the customers?"]


async def route(questions):
    """classify (small, cheap call) -> the specialist prompt for that class."""
    for question in questions:
        choice = await llm("Classify the question about a student GenAI project by who should answer it.", question,
                           schema=obj({"route": {"type": "string", "enum": list(SPECIALISTS)}}))
        answer = await llm(SPECIALISTS[choice["route"]], f"{brief(choice['route'])}\n\nQuestion: {question}")
        show("question", question)
        show(f"-> {choice['route']}", answer)


# --- 3. Parallelization -----------------------------------------------------------------------------------

async def parallel():
    """Three independent reviews at once (fan-out), one call merges them (aggregate)."""
    start = time.time()
    for role in SPECIALISTS:                                   # baseline: one after the other
        await llm(SPECIALISTS[role], brief(role))
    sequential = time.time() - start

    start = time.time()                                        # the same three calls, at the same time
    reviews = await asyncio.gather(*[llm(SPECIALISTS[role], brief(role)) for role in SPECIALISTS])
    fan_out = time.time() - start
    for role, review in zip(SPECIALISTS, reviews):
        show(role, review)

    memo = await llm(WRITER, "\n\n".join(f"{role} review:\n{review}" for role, review in zip(SPECIALISTS, reviews)))
    show("aggregate", memo)
    print(f"  3 reviews one after the other: {sequential:.1f}s   the same 3 in parallel: {fan_out:.1f}s")


# --- 4. Orchestrator-workers ------------------------------------------------------------------------------

async def workers():
    """Like parallel, but the subtasks are not in the code: a planner writes them for this input."""
    plan = await llm("You plan the review of a student GenAI project pitch. Split it into 2 to 4 subtasks that "
                     "different reviewers can do independently. Title: 2 or 3 words. Instruction: one sentence.",
                     PITCH,
                     schema=obj({"subtasks": {"type": "array", "items": obj({"title": {"type": "string"},
                                                                             "instruction": {"type": "string"}})}}))
    subtasks = plan["subtasks"][:4]                            # the code keeps the cap, whatever the model plans
    for number, task in enumerate(subtasks, 1):
        show(f"plan {number}", f"{task['title']}: {task['instruction']}")

    results = await asyncio.gather(*[
        llm("You are a reviewer of student GenAI projects. Do exactly the subtask. At most 50 words.",
            f"{PITCH}\n\nSubtask: {task['instruction']}") for task in subtasks])
    for number, result in enumerate(results, 1):
        show(f"worker {number}", result)

    memo = await llm(WRITER, "\n\n".join(f"{t['title']}:\n{r}" for t, r in zip(subtasks, results)))
    show("synthesize", memo)


# --- 5. Evaluator-optimizer -------------------------------------------------------------------------------

RUBRIC = ("Judge the review memo. It passes only if ALL of these hold: "
          "(1) the first line is exactly GO, GO WITH CHANGES or NO-GO; "
          "(2) it states both the plan's cost and the budget in USD; "
          "(3) it proposes one specific change to how often frames are sent; "
          "(4) it names a privacy step that happens on the laptop before anything is sent to the cloud. "
          "List only the rules that fail, as short instructions to the writer.")


async def evaluator(max_rounds=3):
    """write -> judge against a rubric -> rewrite with the feedback, until it passes or the rounds run out."""
    source = brief("cost")
    memo = await llm(WRITER, source)
    for round_number in range(1, max_rounds + 1):
        show(f"draft {round_number}", memo)
        verdict = await llm(RUBRIC, memo, schema=obj({"passed": {"type": "boolean"},
                                                       "issues": {"type": "array", "items": {"type": "string"}}}))
        if len(memo.split()) > 120:                           # a rule that code can check is checked in code
            verdict["passed"] = False
            verdict["issues"].append(f"Shorten to at most 120 words (now {len(memo.split())}).")
        if verdict["passed"]:
            show("evaluator", f"PASS in round {round_number}")
            return
        show("evaluator", "FAIL: " + " | ".join(verdict["issues"]))
        if round_number < max_rounds:
            memo = await llm(WRITER, f"{source}\n\nYour previous memo:\n{memo}\n\nFix these issues:\n"
                                     + "\n".join(verdict["issues"]))
    show("evaluator", f"still failing after {max_rounds} rounds - hand it to a person")


PATTERNS = {"chain": chain, "route": route, "parallel": parallel, "workers": workers, "evaluator": evaluator}
TITLES = {"chain": "1. Prompt chaining", "route": "2. Routing", "parallel": "3. Parallelization",
          "workers": "4. Orchestrator-workers", "evaluator": "5. Evaluator-optimizer"}


async def run(args):
    global model_calls
    names = list(PATTERNS) if args.pattern == "all" else [args.pattern]
    summary = []
    for name in names:
        print(f"\n=== {TITLES[name]} ===")
        model_calls, start = 0, time.time()
        if name == "route":
            await route([args.question] if args.question else ROUTE_QUESTIONS)
        else:
            await PATTERNS[name]()
        summary.append((name, model_calls, time.time() - start))

    print(f"\n--- {deployment} | effort=low")
    print(f"{'pattern':<12}{'model calls':>12}{'seconds':>10}")
    for name, calls, seconds in summary:
        print(f"{name:<12}{calls:>12}{seconds:>10.1f}")


def main():
    global client, deployment
    parser = argparse.ArgumentParser(description="Lab 24: five workflow patterns in plain Python")
    parser.add_argument("--pattern", default="parallel", choices=list(PATTERNS) + ["all"])
    parser.add_argument("--question", help="route pattern: one question instead of the three built-in ones")
    args = parser.parse_args()

    sys.stdout.reconfigure(errors="replace")       # model text may contain characters a Windows console lacks
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    client = AsyncOpenAI(api_key=os.environ["AZURE_OPENAI_API_KEY"],
                         base_url=os.environ["AZURE_OPENAI_ENDPOINT"].rstrip("/") + "/openai/v1/")
    deployment = os.environ.get("AZURE_OPENAI_DEPLOYMENT", "gpt-6.1-sol")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
