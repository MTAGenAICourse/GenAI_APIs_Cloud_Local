"""
Lab 25 - A team of agents under a supervisor, with a human in the loop (LangGraph).

Lab 24 fixed the order of the steps in code. Here a model decides it: a SUPERVISOR looks at the shared state
and hands the work to one specialist at a time, until it has enough for the review memo.

    supervisor --handoff--> feasibility | cost | privacy --back--> supervisor --> writer --> approval --> send
                                                                                    ^           |
                                                                                    +-- change request

What to look for:
    handoff        a node returns Command(goto="cost", update={...}): where to go next + what to write to the state
    shared state   ReviewState is the only thing the agents share; each specialist adds its finding to it
    tool           the cost specialist calls a real pricing tool (estimate_cost) instead of doing arithmetic
    checkpointer   every step of the graph is saved under a thread_id
    interrupt      before the memo is "sent" (written to output/), the graph stops and waits for a person;
                   Command(resume=...) continues the same thread from the saved state

Setup: the same .env as Lab 01 (AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY, AZURE_OPENAI_DEPLOYMENT),
       pip install -r Agents_MCP_Skills/requirements.txt   (langgraph)
Run from the repo root:
    python Agents_MCP_Skills/Agents_lab25_supervisor_langgraph.py                    # asks you to approve
    python Agents_MCP_Skills/Agents_lab25_supervisor_langgraph.py --auto-approve     # unattended
At the prompt type y to send the memo, or a change request such as "shorter, and lead with the cost".

Behind a corporate proxy with a private Foundry resource? See Agents_MCP_Skills/README_Workshop_Demo.md (NO_PROXY).
"""
import argparse
import json
import operator
import os
import sys
import textwrap
import time
from pathlib import Path
from typing import Annotated, Literal, TypedDict

from dotenv import load_dotenv
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from openai import OpenAI

from review_scenario import COST, COST_TOOL, FEASIBILITY, PITCH, PRIVACY, WRITER, estimate_cost

ROOT = Path(__file__).resolve().parent.parent
MEMO_FILE = ROOT / "output" / "lab25_review_memo.md"
SPECIALISTS = ["feasibility", "cost", "privacy"]
SUPERVISOR = ("You supervise the review of a student GenAI project pitch. Your specialists are: feasibility "
              "(can it work on a laptop), cost (tokens and USD against the budget), privacy (personal data and "
              "risk). Choose the next specialist the pitch needs and that has not reported yet. When the findings "
              "are enough for a review memo, choose writer. Give the reason in at most 12 words.")

client = None          # set in main()
deployment = ""
model_calls = 0


class ReviewState(TypedDict):
    pitch: str
    findings: Annotated[dict, operator.or_]     # specialist -> finding; each node merges its own key in
    route: Annotated[list, operator.add]        # the supervisor's decisions, in order (an audit trail)
    memo: str
    feedback: str                               # the human's change request, if any


def ask(instructions, content, **options):
    """One call to the cloud model (Responses API)."""
    global model_calls
    model_calls += 1
    return client.responses.create(model=deployment, instructions=instructions, input=content,
                                   reasoning={"effort": "low"}, **options)


# --- The supervisor: a model picks the next node -----------------------------------------------------------

def supervisor(state: ReviewState) -> Command[Literal["feasibility", "cost", "privacy", "writer"]]:
    done = list(state["findings"])
    schema = {"type": "object", "additionalProperties": False, "required": ["next", "reason"],
              "properties": {"next": {"type": "string", "enum": SPECIALISTS + ["writer"]},
                             "reason": {"type": "string"}}}
    resp = ask(SUPERVISOR, f"{state['pitch']}\n\nSpecialists that have reported: {', '.join(done) or 'none'}",
               text={"format": {"type": "json_schema", "name": "handoff", "strict": True, "schema": schema}})
    decision = json.loads(resp.output_text)
    if decision["next"] in done:                # guard in code: a specialist never runs twice
        decision = {"next": "writer", "reason": "already reported; moving on"}
    return Command(goto=decision["next"], update={"route": [f"{decision['next']} ({decision['reason']})"]})


# --- The specialists: do one job, write the finding to the state, hand back --------------------------------

def feasibility(state: ReviewState) -> Command[Literal["supervisor"]]:
    finding = ask(FEASIBILITY, state["pitch"]).output_text.strip()
    return Command(goto="supervisor", update={"findings": {"feasibility": finding}})


def privacy(state: ReviewState) -> Command[Literal["supervisor"]]:
    finding = ask(PRIVACY, state["pitch"]).output_text.strip()
    return Command(goto="supervisor", update={"findings": {"privacy": finding}})


def cost(state: ReviewState) -> Command[Literal["supervisor"]]:
    """An agent inside the graph: the model calls the pricing tool until it can answer."""
    items = [{"role": "user", "content": state["pitch"]}]
    finding = "The cost estimate did not finish in 4 tool rounds."
    for _ in range(4):
        resp = ask(COST, items, tools=[COST_TOOL])
        calls = [o for o in resp.output if o.type == "function_call"]
        if not calls:
            finding = resp.output_text.strip()
            break
        items += resp.output
        for call in calls:
            result = estimate_cost(**json.loads(call.arguments))
            print(f"    tool estimate_cost({call.arguments}) -> {result.get('total_usd', result)} USD")
            items.append({"type": "function_call_output", "call_id": call.call_id, "output": json.dumps(result)})
    return Command(goto="supervisor", update={"findings": {"cost": finding}})


def writer(state: ReviewState) -> Command[Literal["approval"]]:
    text = "\n\n".join(f"{name} finding:\n{finding}" for name, finding in state["findings"].items())
    if state["feedback"]:
        text += f"\n\nYour previous memo:\n{state['memo']}\n\nThe reviewer asked for this change: {state['feedback']}"
    return Command(goto="approval", update={"memo": ask(WRITER, text).output_text.strip()})


# --- Human in the loop --------------------------------------------------------------------------------------

def approval(state: ReviewState) -> Command[Literal["send", "writer"]]:
    # interrupt() saves the state and stops the run. When the run is resumed, this node starts again from
    # its first line and interrupt() returns the value given in Command(resume=...). Keep everything that
    # must not happen twice (sending, writing files) out of this node.
    answer = interrupt({"question": "Send this memo to the team?", "memo": state["memo"]})
    if answer.strip().lower() in ("y", "yes", "approve"):
        return Command(goto="send")
    return Command(goto="writer", update={"feedback": answer})


def send(state: ReviewState) -> dict:
    """The consequential step: it only runs after a person approved."""
    MEMO_FILE.parent.mkdir(exist_ok=True)
    MEMO_FILE.write_text(state["memo"] + "\n", encoding="utf-8")
    return {}


def build_graph():
    builder = StateGraph(ReviewState)
    for node in (supervisor, feasibility, cost, privacy, writer, approval, send):
        builder.add_node(node.__name__, node)
    builder.add_edge(START, "supervisor")       # every other edge comes from a Command(goto=...)
    builder.add_edge("send", END)
    return builder.compile(checkpointer=InMemorySaver())


def show(label, text):
    lines = textwrap.wrap(" ".join(str(text).split()), width=100) or [""]
    print(f"  [{label}] {lines[0]}")
    for line in lines[1:]:
        print(" " * (len(label) + 5) + line)


def main():
    global client, deployment
    parser = argparse.ArgumentParser(description="Lab 25: supervisor + specialists + human approval in LangGraph")
    parser.add_argument("--auto-approve", action="store_true", help="approve the memo without asking")
    args = parser.parse_args()

    sys.stdout.reconfigure(errors="replace")       # model text may contain characters a Windows console lacks
    load_dotenv(ROOT / ".env")
    client = OpenAI(api_key=os.environ["AZURE_OPENAI_API_KEY"],
                    base_url=os.environ["AZURE_OPENAI_ENDPOINT"].rstrip("/") + "/openai/v1/")
    deployment = os.environ.get("AZURE_OPENAI_DEPLOYMENT", "gpt-6.1-sol")

    graph = build_graph()
    config = {"configurable": {"thread_id": "shelfwatch-review"}}    # the checkpointer files the run under this id
    run_input = {"pitch": PITCH, "findings": {}, "route": [], "memo": "", "feedback": ""}
    start = time.time()

    while True:
        # stream_mode="updates": one item per finished node, with what that node wrote to the state
        for chunk in graph.stream(run_input, config, stream_mode="updates"):
            for node, update in chunk.items():
                if node == "__interrupt__":
                    continue
                if node == "supervisor":
                    show("supervisor", "handoff -> " + update["route"][-1])
                elif node in SPECIALISTS:
                    show(node, update["findings"][node])
                elif node == "writer":
                    show("writer", update["memo"])
                elif node == "approval":
                    show("approval", "change requested -> writer" if update else "approved -> send")
                elif node == "send":
                    show("send", f"memo written to {MEMO_FILE.relative_to(ROOT).as_posix()}")

        snapshot = graph.get_state(config)
        if not snapshot.next:                       # no node is waiting: the run is finished
            break

        # The graph is paused inside "approval". Its state is in the checkpointer, not in this loop.
        checkpoints = len(list(graph.get_state_history(config)))
        print(f"\n  PAUSED before node {snapshot.next} | {checkpoints} checkpoints saved for thread "
              f"'{config['configurable']['thread_id']}'")
        if args.auto_approve:
            answer = "approve"
            print("  --auto-approve: resuming with 'approve'\n")
        else:
            answer = input("  Send this memo to the team? [y = send / or type what to change] > ").strip() or "y"
            print()
        run_input = Command(resume=answer)          # continue the same thread from the saved state

    print(f"\n--- {deployment} | {model_calls} model calls | {time.time() - start:.1f}s (includes your thinking time)")
    print("    supervisor route: " + " -> ".join(step.split(" (")[0] for step in snapshot.values["route"]))


if __name__ == "__main__":
    main()
