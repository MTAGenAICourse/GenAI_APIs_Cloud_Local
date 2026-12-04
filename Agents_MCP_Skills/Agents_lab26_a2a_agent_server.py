"""
Lab 26 - An agent that other agents can call: an A2A server (Agent2Agent protocol, official a2a-sdk).

MCP (Labs 13-18) connects an agent to TOOLS. A2A connects an agent to other AGENTS: each agent is an
HTTP service that publishes an Agent Card (who am I, what can I do, where do I listen) and accepts
messages. The caller never sees the agent's model, prompt or tools - only the card and the answers.

This one file starts either of two specialists from the pitch-review scenario (review_scenario.py):
    --agent cost      cloud model (your Foundry deployment) + one real tool, estimate_cost
    --agent privacy   local model (Qwen3-1.7B on OpenVINO): the pitch never leaves the laptop
Two different models, two different runtimes, one protocol. The caller cannot tell the difference.

What the server does for each message (see SpecialistExecutor.execute):
    1. publish a Task                      state: submitted
    2. publish progress while it works     state: working   (streamed to the caller as it happens)
    3. publish the answer as an artifact, then finish        state: completed  (or failed)

Setup: pip install -r Agents_MCP_Skills/requirements.txt
    cost     the Lab 01 .env keys (AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY, AZURE_OPENAI_DEPLOYMENT)
    privacy  the Qwen3-1.7B-int4-ov folder in the repo root (the Lab 20 download); LAB_DEVICE=GPU for the iGPU

Run from the repo root (each agent in its own terminal; Lab 27 can also start them for you):
    python Agents_MCP_Skills/Agents_lab26_a2a_agent_server.py --agent cost
    python Agents_MCP_Skills/Agents_lab26_a2a_agent_server.py --agent privacy
    python Agents_MCP_Skills/Agents_lab26_a2a_agent_server.py --agent cost --self-test    # no HTTP, one question

Look at the card in a browser: http://127.0.0.1:9101/.well-known/agent-card.json

Exercise: add a third specialist, "feasibility" (instructions FEASIBILITY in review_scenario.py), on port 9103.
You need one answer function and one entry in AGENTS; Lab 27 picks it up from its card without any change.
"""
import argparse
import asyncio
import json
import os
import re
import socket
import sys
from pathlib import Path

import uvicorn
from a2a.helpers import new_task_from_user_message, new_text_part
from a2a.server.agent_execution import AgentExecutor
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill
from dotenv import load_dotenv
from starlette.applications import Starlette

from review_scenario import COST, COST_TOOL, PITCH, PRIVACY, estimate_cost

ROOT = Path(__file__).resolve().parent.parent          # repo root: .env and the model folders live here
LOCAL_MODEL = Path(os.environ.get("LAB_MODELS_DIR", ROOT)) / "Qwen3-1.7B-int4-ov"
DEVICE = os.environ.get("LAB_DEVICE", "CPU")


# --- Specialist 1: cloud model + a real tool -------------------------------------------------------------

async def cost_agent(question, say):
    """The tool loop of Lab 17, with one tool. `say` reports progress to whoever is waiting."""
    from openai import AsyncOpenAI
    client = AsyncOpenAI(api_key=os.environ["AZURE_OPENAI_API_KEY"],
                         base_url=os.environ["AZURE_OPENAI_ENDPOINT"].rstrip("/") + "/openai/v1/")
    deployment = os.environ.get("AZURE_OPENAI_DEPLOYMENT", "gpt-6.1-sol")
    items = [{"role": "user", "content": question}]
    for _ in range(4):
        resp = await client.responses.create(model=deployment, instructions=COST, input=items,
                                             tools=[COST_TOOL], reasoning={"effort": "low"})
        calls = [o for o in resp.output if o.type == "function_call"]
        if not calls:
            return resp.output_text.strip()
        items += resp.output
        for call in calls:
            arguments = json.loads(call.arguments)
            result = estimate_cost(**arguments)
            await say(f"tool estimate_cost({arguments['model']}, {arguments['calls_per_day']} calls/day, "
                      f"{arguments['days']} days) -> {result.get('total_usd', result)} USD")
            items.append({"type": "function_call_output", "call_id": call.call_id, "output": json.dumps(result)})
    return "I could not finish the estimate in 4 tool rounds."


# --- Specialist 2: a local model, nothing leaves the laptop ----------------------------------------------

_pipe = None


def _generate_locally(question):
    """Blocking OpenVINO call; runs in a worker thread so the server stays responsive."""
    global _pipe
    if _pipe is None:
        import openvino_genai as ov_genai
        if not LOCAL_MODEL.is_dir():
            raise RuntimeError(f"Model folder not found: {LOCAL_MODEL}. Download it: "
                               "hf download OpenVINO/Qwen3-1.7B-int4-ov --local-dir Qwen3-1.7B-int4-ov")
        _pipe = ov_genai.LLMPipeline(str(LOCAL_MODEL), DEVICE)
    # "/no_think" switches off Qwen3's reasoning text, so the answer comes directly.
    text = str(_pipe.generate(PRIVACY + "\n\n" + question + " /no_think", max_new_tokens=200))
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


async def privacy_agent(question, say):
    await say(f"{LOCAL_MODEL.name} on {DEVICE}, on this laptop" + ("" if _pipe else " (first call loads the model)"))
    return await asyncio.to_thread(_generate_locally, question)


# --- What each agent tells the world about itself --------------------------------------------------------

AGENTS = {
    "cost": {
        "answer": cost_agent, "port": 9101, "name": "Cost Analyst",
        "description": "Estimates what a GenAI project plan costs in tokens and USD, compares it with the "
                       "budget and proposes a cheaper plan. Computes with a pricing tool, not by guessing.",
        "skill": AgentSkill(id="estimate_project_cost", name="Estimate project cost",
                            description="Token and USD cost of a plan: calls per day, tokens per call, days, model.",
                            tags=["cost", "tokens", "pricing", "budget"],
                            examples=["What does 18000 calls a day for 30 days cost on gpt-6.1-sol?"]),
    },
    "privacy": {
        "answer": privacy_agent, "port": 9102, "name": "Privacy Reviewer",
        "description": "Reviews a GenAI project plan for personal data, privacy risk and a mitigation. Runs on "
                       "a local model, so the plan it reviews is not sent to any cloud service.",
        "skill": AgentSkill(id="review_privacy", name="Review privacy and risk",
                            description="Personal data involved, the main risk, one concrete mitigation.",
                            tags=["privacy", "risk", "personal data", "on-device"],
                            examples=["A shop camera describes customers every 2 seconds. What is the privacy risk?"]),
    },
}


def build_card(agent, url):
    """The Agent Card, served at <url>/.well-known/agent-card.json. It is all a caller knows."""
    return AgentCard(
        name=agent["name"], description=agent["description"], version="1.0.0",
        supported_interfaces=[AgentInterface(url=url, protocol_binding="JSONRPC", protocol_version="1.0")],
        capabilities=AgentCapabilities(streaming=True),
        default_input_modes=["text/plain"], default_output_modes=["text/plain"],
        skills=[agent["skill"]])


# --- The bridge between the A2A protocol and the agent ---------------------------------------------------

class SpecialistExecutor(AgentExecutor):
    """Called by the SDK for every incoming message; publishes the task's life as events."""

    def __init__(self, answer):
        self.answer = answer

    async def execute(self, context, event_queue):
        question = context.get_user_input()

        # 1. The work may take a while, so it is a Task. The Task must be the first event.
        task = new_task_from_user_message(context.message)
        await event_queue.enqueue_event(task)
        updater = TaskUpdater(event_queue, task.id, task.context_id)

        # 2. Progress: each call is a status update with state "working"
        async def say(text):
            await updater.start_work(updater.new_agent_message([new_text_part(text)]))

        try:
            answer = await self.answer(question, say)
        except Exception as e:                  # a failed agent reports it; the caller decides what to do
            await updater.failed(updater.new_agent_message([new_text_part(f"{type(e).__name__}: {e}")]))
            return

        # 3. The result is an artifact; "completed" is a terminal state
        await updater.add_artifact([new_text_part(answer)], name="answer")
        await updater.complete()

    async def cancel(self, context, event_queue):
        await TaskUpdater(event_queue, context.task_id, context.context_id).cancel()


def port_is_free(host, port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False


async def self_test(agent):
    async def say(text):
        print("  working:", text)
    question = f"Review this plan.\n\n{PITCH}"
    print(f"{agent['name']} <- {question.splitlines()[0]} (+ the pitch)")
    print(await agent["answer"](question, say))


def main():
    parser = argparse.ArgumentParser(description="Lab 26: one specialist agent behind the A2A protocol")
    parser.add_argument("--agent", choices=list(AGENTS), default="cost")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, help="default: 9101 for cost, 9102 for privacy")
    parser.add_argument("--self-test", action="store_true", help="answer one question without starting a server")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    agent = AGENTS[args.agent]
    if args.self_test:
        asyncio.run(self_test(agent))
        return

    port = args.port or agent["port"]
    if not port_is_free(args.host, port):
        sys.exit(f"Port {port} is already in use. Stop the other program or pass --port with a free one.")
    url = f"http://{args.host}:{port}/"
    card = build_card(agent, url)

    handler = DefaultRequestHandler(agent_executor=SpecialistExecutor(agent["answer"]),
                                    task_store=InMemoryTaskStore(), agent_card=card)
    app = Starlette(routes=create_agent_card_routes(card)             # GET  /.well-known/agent-card.json
                    + create_jsonrpc_routes(handler, rpc_url="/"))    # POST /  (JSON-RPC 2.0)

    print(f"A2A agent '{card.name}' listening on {url}", flush=True)
    print(f"  card: {url}.well-known/agent-card.json   (Ctrl+C to stop)", flush=True)
    uvicorn.run(app, host=args.host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
