"""
Lab 27 - Delegating to other agents: an A2A orchestrator (the client side of Lab 26).

The orchestrator is the Lab 17 agent loop with one change: its "tools" are other AGENTS. It knows them
only from their Agent Cards and talks to them with the A2A protocol:
    1. start the two Lab 26 agents as subprocesses (or use agents that already run: --urls)
    2. discover: GET <url>/.well-known/agent-card.json  -> name, description, skills
    3. turn every card into one function tool, ask_<agent>(message)
    4. the cloud model decides whom to ask; each call is one A2A message   (JSON-RPC: SendStreamingMessage)
    5. print the remote task as it streams: submitted -> working ... -> artifact -> completed
    6. give the answers back to the model; repeat until it writes the final memo

The Cost Analyst runs on your Foundry deployment with a pricing tool; the Privacy Reviewer runs on a local
OpenVINO model. The orchestrator cannot tell: both are a card and a URL.

--with-mcp also connects the Lab 16 MCP server, so one run shows both protocols side by side:
MCP for tools (a function with a schema), A2A for agents (a peer that owns its own model, tools and state).

Setup: the Lab 01 .env keys, the Lab 26 setup, pip install -r Agents_MCP_Skills/requirements.txt
Run from the repo root:
    python Agents_MCP_Skills/Agents_lab27_a2a_orchestrator.py
    python Agents_MCP_Skills/Agents_lab27_a2a_orchestrator.py --prompt "Is ShelfWatch within budget if it sends one frame every 30 seconds?"
    python Agents_MCP_Skills/Agents_lab27_a2a_orchestrator.py --with-mcp --prompt "Review the pitch, and list the sample files in Data/ the team could test with."
    python Agents_MCP_Skills/Agents_lab27_a2a_orchestrator.py --urls http://127.0.0.1:9101 http://127.0.0.1:9102

Behind a corporate proxy with a private Foundry resource? See Agents_MCP_Skills/README_Workshop_Demo.md (NO_PROXY).
"""
import argparse
import asyncio
import json
import os
import re
import socket
import subprocess
import sys
import time
from contextlib import AsyncExitStack
from pathlib import Path
from urllib.parse import urlparse

import httpx
from a2a.client import A2ACardResolver, ClientConfig, ClientFactory
from a2a.helpers import get_artifact_text, get_message_text, new_text_message
from a2a.types import Role, SendMessageRequest, TaskState
from dotenv import load_dotenv
from openai import AsyncOpenAI

from review_scenario import PITCH

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
AGENT_SERVER = HERE / "Agents_lab26_a2a_agent_server.py"
MCP_SERVER = HERE / "Agents_lab16_mcp_openvino_server.py"
INSTRUCTIONS = ("You lead the review of a student project pitch. Remote specialist agents are available as "
                "tools: delegate to them instead of answering their topic yourself, and ask the ones you need "
                "in the same turn. A specialist cannot see this conversation, so put everything it needs into "
                "the message, including the pitch text. Then answer the user in at most 120 words, based only on "
                "what the specialists and tools returned.")


def free_port():
    """Ask the operating system for a port nobody uses."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def start_local_agents(http, log_dir):
    """Start the Lab 26 server twice and wait until both cards can be fetched."""
    procs, urls = [], []
    for name in ("cost", "privacy"):
        port = free_port()
        log = open(log_dir / f"lab27_{name}_agent.log", "w", encoding="utf-8")
        procs.append(subprocess.Popen([sys.executable, str(AGENT_SERVER), "--agent", name, "--port", str(port)],
                                      stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, env=dict(os.environ)))
        urls.append(f"http://127.0.0.1:{port}")
    for proc, url in zip(procs, urls):
        for _ in range(60):                              # up to 30 seconds
            if proc.poll() is not None:
                raise RuntimeError(f"The agent at {url} stopped while starting. See the logs in {log_dir}.")
            try:
                if (await http.get(url + "/.well-known/agent-card.json")).status_code == 200:
                    break
            except httpx.TransportError:
                pass
            await asyncio.sleep(0.5)
        else:
            raise RuntimeError(f"The agent at {url} did not answer within 30 seconds. See the logs in {log_dir}.")
    return procs, urls


async def ask_agent(client, label, text):
    """One A2A exchange: send a message, print the remote task's events as they arrive, return the answer."""
    request = SendMessageRequest(message=new_text_message(text, role=Role.ROLE_USER))
    answer, state, start = "", "", time.time()
    async for event in client.send_message(request):
        stamp = f"    [{label} {time.time() - start:4.1f}s]"
        if event.HasField("task"):                        # the agent accepted the work
            state = TaskState.Name(event.task.status.state)
            print(f"{stamp} task {event.task.id[:8]} {state}")
        elif event.HasField("status_update"):             # progress, and finally a terminal state
            state = TaskState.Name(event.status_update.status.state)
            note = get_message_text(event.status_update.status.message)
            print(f"{stamp} {state}" + (f": {note}" if note else ""))
            if state == "TASK_STATE_FAILED":
                answer = f"The agent failed: {note}"
        elif event.HasField("artifact_update"):           # the result
            answer += get_artifact_text(event.artifact_update.artifact)
            print(f"{stamp} artifact '{event.artifact_update.artifact.name}' ({len(answer)} characters)")
        elif event.HasField("message"):                   # an agent may also answer with a plain message
            answer = get_message_text(event.message)
    return answer or f"No answer; the task ended in state {state}."


async def run(args):
    load_dotenv(ROOT / ".env")
    model = AsyncOpenAI(api_key=os.environ["AZURE_OPENAI_API_KEY"],
                        base_url=os.environ["AZURE_OPENAI_ENDPOINT"].rstrip("/") + "/openai/v1/")
    deployment = os.environ.get("AZURE_OPENAI_DEPLOYMENT", "gpt-6.1-sol")

    # Agents on this machine must not be reached through a corporate proxy, so ignore the proxy variables
    # for them. Remote agents (--urls with another host) use the normal proxy settings.
    local_only = all(urlparse(u).hostname in ("127.0.0.1", "localhost") for u in args.urls or [])
    procs = []
    async with AsyncExitStack() as stack:
        http = await stack.enter_async_context(httpx.AsyncClient(timeout=300, trust_env=not local_only))
        try:
            # 1. The agents: start the two Lab 26 specialists, or use the ones that already run
            urls = args.urls
            if not urls:
                log_dir = ROOT / "output"
                log_dir.mkdir(exist_ok=True)
                procs, urls = await start_local_agents(http, log_dir)

            # 2 + 3. Discover each agent from its card; the card becomes the tool description
            handlers, tools = {}, []            # tool name -> coroutine function(arguments) -> text
            factory = ClientFactory(ClientConfig(httpx_client=http))
            for url in urls:
                card = await A2ACardResolver(http, url).get_agent_card()
                interface = card.supported_interfaces[0]
                print(f"A2A agent  {card.name:17} {interface.url}  ({interface.protocol_binding} "
                      f"{interface.protocol_version}, streaming={card.capabilities.streaming})")
                for skill in card.skills:
                    print(f"           skill: {skill.name} - {skill.description}")
                client = factory.create(card)
                stack.push_async_callback(client.close)
                tool_name = "ask_" + re.sub(r"\W+", "_", card.name.lower())
                skills = "; ".join(f"{s.name}: {s.description}" for s in card.skills)
                tools.append({"type": "function", "name": tool_name, "strict": True,
                              "description": f"Remote agent '{card.name}'. {card.description} Skills: {skills}",
                              "parameters": {"type": "object", "additionalProperties": False, "required": ["message"],
                                             "properties": {"message": {"type": "string", "description":
                                                            "Self-contained request; the agent sees nothing else."}}}})
                handlers[tool_name] = lambda a, c=client, n=card.name: ask_agent(c, n, a["message"])

            # Optional: the Lab 16 MCP server. To the model these are functions too; the other end differs.
            if args.with_mcp:
                from mcp import ClientSession
                from mcp.client.stdio import StdioServerParameters, stdio_client
                server = StdioServerParameters(command=sys.executable, args=[str(MCP_SERVER)], env=dict(os.environ))
                read, write = await stack.enter_async_context(stdio_client(server))
                session = await stack.enter_async_context(ClientSession(read, write))
                await session.initialize()

                async def call_mcp_tool(name, arguments):
                    result = await session.call_tool(name, arguments)
                    text = "\n".join(c.text for c in result.content if c.type == "text")
                    print(f"    [MCP {name}] -> {text[:100]!r}")
                    return text

                for t in (await session.list_tools()).tools:
                    print(f"MCP tool   {t.name}")
                    tools.append({"type": "function", "name": t.name, "description": t.description or "",
                                  "parameters": t.inputSchema, "strict": False})
                    handlers[t.name] = lambda a, n=t.name: call_mcp_tool(n, a)

            # 4-6. The agent loop of Lab 17; calls requested in the same turn run at the same time
            items = [{"role": "user", "content": f"{args.prompt}\n\n{PITCH}"}]
            print(f"\nUser: {args.prompt}")
            start, model_calls = time.time(), 0
            for turn in range(1, args.max_turns + 1):
                resp = await model.responses.create(model=deployment, instructions=INSTRUCTIONS, input=items,
                                                    tools=tools, reasoning={"effort": args.effort})
                model_calls += 1
                calls = [o for o in resp.output if o.type == "function_call"]
                if not calls:
                    print(f"\n{resp.output_text}")
                    break
                items += resp.output
                for call in calls:
                    print(f"  turn {turn}: {call.name}({call.arguments[:90]}{'...' if len(call.arguments) > 90 else ''})")

                async def run_call(call):
                    try:
                        return await handlers[call.name](json.loads(call.arguments or "{}"))
                    except Exception as e:              # an unreachable agent is reported back, not dropped
                        return f"Error: {type(e).__name__}: {e}"

                results = await asyncio.gather(*[run_call(call) for call in calls])
                for call, text in zip(calls, results):
                    items.append({"type": "function_call_output", "call_id": call.call_id, "output": text})
            else:
                print(f"\nStopped after {args.max_turns} turns without a final answer.")

            print(f"\n--- {deployment} | {model_calls} orchestrator model calls | {time.time() - start:.1f}s")
        finally:
            for proc in procs:                           # stop the agents this lab started
                proc.terminate()
            for proc in procs:
                proc.wait(timeout=10)


def main():
    parser = argparse.ArgumentParser(description="Lab 27: an orchestrator that delegates to A2A agents")
    parser.add_argument("--prompt", default="Review this pitch. I need the cost against the budget and the privacy risk.")
    parser.add_argument("--urls", nargs="+", help="base URLs of running A2A agents (default: start the Lab 26 agents)")
    parser.add_argument("--with-mcp", action="store_true", help="also offer the Lab 16 MCP tools")
    parser.add_argument("--effort", default="low", choices=["low", "medium", "high", "xhigh", "max"])
    parser.add_argument("--max-turns", type=int, default=6)
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
