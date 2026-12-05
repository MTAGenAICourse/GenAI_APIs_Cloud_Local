# Labs 24–27: Orchestration and Agent-to-Agent Communication

Labs 11–23 built one agent with tools. These labs put several model calls, and then several agents, to work on
one task. Lab 24 shows the five workflow patterns in plain Python. Lab 25 builds a supervisor with specialist
agents in LangGraph and pauses for a human before the final step. Labs 26–27 put two specialists behind the
A2A protocol and let an orchestrator find them and delegate to them over HTTP.

Run from the repo root (`GenAI_APIs_Cloud_Local`):

```bash
python Agents_MCP_Skills/Agents_lab24_orchestration_patterns.py --pattern all   # five patterns, timings
python Agents_MCP_Skills/Agents_lab25_supervisor_langgraph.py                   # supervisor + approval prompt
python Agents_MCP_Skills/Agents_lab26_a2a_agent_server.py --agent cost          # one A2A agent (own terminal)
python Agents_MCP_Skills/Agents_lab27_a2a_orchestrator.py                       # starts both Lab 26 agents itself
```

Presenting these labs live: [README_Orchestration_Demo.md](README_Orchestration_Demo.md) is the instructor's run sheet
(commands in order, what to point at, what to say, measured times).

---

## Setup

1. Finish the Part 1 setup in the repo root `README.md` (venv, models).
2. Install the Part 2 packages from the repo root: `pip install -r Agents_MCP_Skills/requirements.txt`.
   For these labs it adds `a2a-sdk[http-server]` and `uvicorn` (Labs 26–27); `langgraph` (Lab 25) is already there.
   `a2a-sdk` is pinned to `>=1.0,<2`: version 1.x speaks A2A protocol 1.0. The 0.x SDK used other class names
   and other JSON-RPC method names (`message/send`), so code written for it does not run here.
3. Keys in `.env` in the repo root: the same as Lab 01, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`,
   `AZURE_OPENAI_DEPLOYMENT`. All four labs use them.
4. Labs 26–27, Privacy Reviewer only: the `Qwen3-1.7B-int4-ov` folder in the repo root (the Lab 20 download):

   ```bash
   hf download OpenVINO/Qwen3-1.7B-int4-ov --local-dir Qwen3-1.7B-int4-ov
   ```

Behind a corporate proxy with a private Foundry resource, add `.openai.azure.com` to `NO_PROXY` and open a new
terminal; see [README_Reproduce_Demo.md](../README_Reproduce_Demo.md#proxy-set-check-unset) in the repo root.
Lab 27 reaches its local agents without the proxy on its own (see [Troubleshooting](#troubleshooting)).

---

## One scenario, four labs

All four labs review the same student project pitch, defined in `review_scenario.py`:

> **ShelfWatch.** A shop laptop runs Phi-3.5-vision locally and describes one camera frame every 2 seconds,
> 10 hours a day. Each description goes to the cloud model `gpt-6.1-sol` (about 260 input and 40 output tokens
> per call), which decides whether to alert the owner. Pilot: one shop, 30 days. Cloud budget: 50 USD.
> The frames show customers and staff.

The same three specialists look at it in every lab: **feasibility**, **cost** and **privacy**; a **writer**
turns their findings into a short review memo (GO, GO WITH CHANGES or NO-GO).

`review_scenario.py` also holds the one real tool of these labs:

```python
estimate_cost(model, calls_per_day, input_tokens_per_call, output_tokens_per_call, days)
# -> {"calls": 540000, "input_tokens": 140400000, "output_tokens": 21600000, "total_usd": 496.8, ...}
```

It multiplies and prices from a small table (`PRICE_PER_1M`: 2 / 10 USD per 1M input / output tokens for
`gpt-6.1-sol`, 4 / 20 for `claude-opus-5-5`, 0 for a local model). The prices are the illustrative figures from
the course slides; check the vendor's page before you rely on them. For the pitch as written the tool returns
**496.80 USD**, ten times the budget. Every lab has to find that, and none of them lets a model do the arithmetic.

Try the scenario alone: `python Agents_MCP_Skills/review_scenario.py`.

---

## Lab 24: five workflow patterns

In a **workflow** your code decides what happens next. In an **agent** the model decides. Workflows are
cheaper, faster and easier to test, so start there. Each pattern in Lab 24 is one short `async` function around
the same `llm(instructions, text, schema=None)` call.

| Pattern | `--pattern` | Shape | Use it when |
| --- | --- | --- | --- |
| Prompt chaining | `chain` | model → code check → code → model | The task splits into fixed steps, and code can check or compute between them |
| Routing | `route` | classify → one specialist prompt | Inputs fall into classes that need different instructions (or different models) |
| Parallelization | `parallel` | N calls at once → one aggregator | The subtasks are independent and known in advance |
| Orchestrator-workers | `workers` | planner → N workers at once → synthesizer | You cannot know the subtasks before you see the input |
| Evaluator-optimizer | `evaluator` | writer ⇄ judge, until pass | You can state the quality bar as a rubric, and a second look helps |

What to read in the code:

- **`chain`**: the model only extracts the numbers from the pitch (structured output). Python computes
  `calls_per_day` and calls `estimate_cost`. A gate in code stops the chain when a number is missing.
- **`route`**: the classifier returns an `enum`, so the code can use the answer as a dictionary key.
- **`parallel`**: the same three reviews run once in a `for` loop and once in `asyncio.gather`; the lab prints
  both times.
- **`workers`**: the planner's JSON decides how many workers run; the code still caps it at four.
- **`evaluator`**: the judge returns `{"passed", "issues"}`. The word limit is checked in Python, not by the
  judge. After three failed rounds the lab stops and says so.

```bash
python Agents_MCP_Skills/Agents_lab24_orchestration_patterns.py --pattern chain
python Agents_MCP_Skills/Agents_lab24_orchestration_patterns.py --pattern route --question "Are we allowed to film customers?"
python Agents_MCP_Skills/Agents_lab24_orchestration_patterns.py --pattern all
```

### Measured result

Measured on 2026-12-04 with `--pattern all` on the Foundry deployment `gpt-5.4`, reasoning effort `low`:

| Pattern | Model calls | Seconds | What happened |
| --- | --- | --- | --- |
| `chain` | 2 | 7.1 | extracted 7 facts; code computed 18,000 calls/day and 496.80 USD; verdict: 446.80 USD over budget |
| `route` | 6 | 22.8 | three questions went to feasibility, cost and privacy |
| `parallel` | 7 | 24.8 | three reviews one after the other: 16.2 s; the same three in parallel: 5.1 s |
| `workers` | 5 | 15.5 | the planner chose three subtasks (cost, privacy, feasibility) |
| `evaluator` | 4 | 15.0 | draft 1 failed two rubric rules; draft 2 passed |

One model call took roughly 2 to 10 seconds on the day, so your times will differ; the call counts will not,
except for `workers` (2 to 4 subtasks) and `evaluator` (1 to 3 rounds). Three of the seven `parallel` calls are
the one-after-the-other baseline for the timing; the pattern itself needs four.

Two things the trace shows that are worth a discussion:

- In `workers` the cost worker has no tool. It counts the tokens correctly but can only say the budget is
  "very unlikely" to hold. In `chain` the same question gets an exact answer, because code did the pricing.
- In `parallel` the wall time is the slowest of the three calls, not their sum. The cost in tokens is the same.

---

## Lab 25: a supervisor, specialists and a human in the loop

Lab 25 is a LangGraph graph with seven nodes. Only one edge is fixed in code (`START → supervisor`); every
other move is a **handoff** that a node returns at run time.

```text
supervisor --handoff--> feasibility | cost | privacy --back--> supervisor --> writer --> approval --> send --> END
                                                                                 ^            |
                                                                                 +-- change request
```

| Idea | In the code |
| --- | --- |
| Handoff | A node returns `Command(goto="cost", update={...})`: the next node and what to write to the state |
| Supervisor | A model call with a JSON schema whose `next` field is an enum of the node names |
| Shared state | `ReviewState` (a `TypedDict`). `findings` merges per key (`operator.or_`), `route` appends (`operator.add`) |
| Agent inside a node | `cost` runs a tool loop with `estimate_cost` until the model answers |
| Guard in code | A specialist that has already reported is never run again, whatever the supervisor says |
| Checkpointer | `builder.compile(checkpointer=InMemorySaver())`; each run is filed under a `thread_id` |
| Human in the loop | `approval` calls `interrupt(...)`; the script resumes with `Command(resume=answer)` |

`interrupt()` stops the run and saves the state. The script then reads the paused state with
`graph.get_state(config)`, asks you, and calls `graph.stream(Command(resume=answer), config)` on the same
thread. On resume the `approval` node starts again from its first line, and `interrupt()` returns your answer.
That is why writing the memo to disk lives in its own node, `send`: a node with an interrupt may run twice.

```bash
python Agents_MCP_Skills/Agents_lab25_supervisor_langgraph.py                 # asks: send? [y / change request]
python Agents_MCP_Skills/Agents_lab25_supervisor_langgraph.py --auto-approve  # unattended
```

At the prompt, `y` sends the memo (writes `output/lab25_review_memo.md`). Anything else is a change request:
it goes into the state as `feedback`, the writer rewrites the memo, and the graph pauses again.

### Measured result

Measured on 2026-12-04, `gpt-5.4`, `--auto-approve`:

```text
  [supervisor] handoff -> feasibility (Need laptop viability for 18,000 vision inferences daily.)
  [supervisor] handoff -> cost (Need budget check against 30-day cloud usage.)
    tool estimate_cost({"model":"gpt-6.1-sol","calls_per_day":18000,...,"days":30}) -> 496.8 USD
    tool estimate_cost({"model":"gpt-6.1-sol","calls_per_day":1800,...,"days":30}) -> 49.68 USD
  [supervisor] handoff -> privacy (Camera footage includes people; assess personal data risks first.)
  [supervisor] handoff -> writer (All key reviews completed; prepare concise review memo.)

  PAUSED before node ('approval',) | 10 checkpoints saved for thread 'shelfwatch-review'
  [approval] approved -> send
  [send] memo written to output/lab25_review_memo.md

--- gpt-5.4 | 10 model calls | 32.6s
```

Ten model calls: four by the supervisor, one each for feasibility and privacy, three in the cost tool loop, one
for the writer. With one change request the run took 11 calls (one more writer call). Compare with Lab 24
`parallel`: three reviews in 5.1 seconds and one more call for the memo, 4 calls in all, because the code
already knew the order. The supervisor buys flexibility with one extra model call per hop, and it runs the
specialists one at a time.

---

## Labs 26–27: agents that talk to each other (A2A)

### A2A in one page

MCP connects an agent to **tools**. The Agent2Agent protocol (A2A) connects an agent to other **agents**: each
agent is an HTTP service, possibly from another team or vendor, with its own model, prompt, tools and state.
The caller sees none of that.

| Concept | Meaning |
| --- | --- |
| Agent Card | JSON document the agent publishes at `/.well-known/agent-card.json`: name, description, skills, URL, protocol |
| Skill | One thing the agent can do, with a description, tags and example requests |
| Message | One turn of the conversation, made of parts (text, data, file URL). Role `ROLE_USER` or `ROLE_AGENT` |
| Task | The unit of work the agent creates for a message. It has an id and a state |
| Task state | `SUBMITTED` → `WORKING` → `COMPLETED`, or `FAILED`, `CANCELED`, `REJECTED`; `INPUT_REQUIRED` and `AUTH_REQUIRED` pause it |
| Artifact | The result of a task (here: one text part named `answer`) |
| `SendMessage` | JSON-RPC method: send a message, get the finished task back |
| `SendStreamingMessage` | The same, but the task's events arrive one by one as server-sent events |

These labs use A2A protocol **1.0** over **JSON-RPC 2.0** on HTTP, through the official `a2a-sdk` 1.x.
The SDK also offers REST and gRPC bindings; the labs do not use them.

### Lab 26: the server

One file starts either of two specialists:

| `--agent` | Port | Model | Tool |
| --- | --- | --- | --- |
| `cost` | 9101 | your Foundry deployment (cloud) | `estimate_cost` |
| `privacy` | 9102 | `Qwen3-1.7B-int4-ov` on OpenVINO (local) | none |

```bash
python Agents_MCP_Skills/Agents_lab26_a2a_agent_server.py --agent cost
python Agents_MCP_Skills/Agents_lab26_a2a_agent_server.py --agent privacy
python Agents_MCP_Skills/Agents_lab26_a2a_agent_server.py --agent cost --self-test   # no HTTP, one question
```

Options: `--agent`, `--port`, `--host` (default `127.0.0.1`), `--self-test`. `LAB_DEVICE=GPU` runs the local
model on the integrated GPU.

The server is four pieces:

1. **The agent** is an ordinary async function, `cost_agent(question, say)` or `privacy_agent(question, say)`.
   `say(text)` reports progress.
2. **The card** (`build_card`) describes it: `AgentCard`, `AgentSkill`, `AgentInterface(protocol_binding="JSONRPC")`.
3. **The executor** (`SpecialistExecutor.execute`) is what the SDK calls for each message. It publishes a
   `Task` first, then status updates through a `TaskUpdater`, then the answer as an artifact, then `complete()`.
   An exception becomes `failed(...)`.
4. **The app** is two Starlette routes served by uvicorn: `create_agent_card_routes(card)` and
   `create_jsonrpc_routes(handler, rpc_url="/")`.

Open the card in a browser while the server runs: `http://127.0.0.1:9101/.well-known/agent-card.json`.

You can talk to the agent without any SDK. This is the whole protocol for one request:

```bash
curl -s --noproxy "*" -X POST http://127.0.0.1:9101/ -H "Content-Type: application/json" -H "A2A-Version: 1.0" \
  -d '{"jsonrpc":"2.0","id":"1","method":"SendMessage","params":{"message":{"messageId":"m1","role":"ROLE_USER","parts":[{"text":"What does 1000 calls a day cost for 30 days on gpt-6.1-sol with 200 input and 50 output tokens per call?"}]}}}'
```

The answer is `{"result": {"task": {"id": ..., "status": {"state": "TASK_STATE_COMPLETED"}, "artifacts": [...],
"history": [...]}}}`; the artifact text says 27 USD. With `"method": "SendStreamingMessage"` the same request
returns four events: `task` (submitted), `statusUpdate` (working, with the tool call), `artifactUpdate`,
`statusUpdate` (completed).

### Lab 27: the orchestrator

Lab 27 is the Lab 17 agent loop. The difference is where the tools come from:

1. Start both Lab 26 agents as subprocesses on free ports and wait for their cards (or use `--urls`).
2. Fetch each card with `A2ACardResolver` and build one function tool from it: `ask_cost_analyst(message)`,
   `ask_privacy_reviewer(message)`. The tool description is the card's description and skills.
3. The cloud model picks the agents. Calls it asks for in the same turn run at the same time.
4. Each call is one A2A message; `ask_agent` prints the task's events as they stream in and returns the artifact.
5. The answers go back to the model, which writes the final answer. The agents are stopped at the end.

```bash
python Agents_MCP_Skills/Agents_lab27_a2a_orchestrator.py
python Agents_MCP_Skills/Agents_lab27_a2a_orchestrator.py --prompt "Is ShelfWatch within budget if it sends one frame every 30 seconds?"
python Agents_MCP_Skills/Agents_lab27_a2a_orchestrator.py --urls http://127.0.0.1:9101 http://127.0.0.1:9102
python Agents_MCP_Skills/Agents_lab27_a2a_orchestrator.py --with-mcp --prompt "Review the pitch, and list the sample files in Data/ the team could test with."
```

Options: `--prompt`, `--urls` (agents that already run), `--with-mcp`, `--effort`, `--max-turns` (default 6).
The agents' own console output goes to `output/lab27_cost_agent.log` and `output/lab27_privacy_agent.log`.

`--with-mcp` adds the five Lab 16 MCP tools to the same loop. To the model, an A2A agent and an MCP tool are
both functions; the lab keeps one dictionary, tool name → handler, and the handler is either `ask_agent` (A2A)
or `call_mcp_tool` (MCP).

### Measured result

Measured on 2026-12-04, default prompt, `gpt-5.4` as orchestrator, CPU for the local model:

```text
A2A agent  Cost Analyst      http://127.0.0.1:61605/  (JSONRPC 1.0, streaming=True)
A2A agent  Privacy Reviewer  http://127.0.0.1:61606/  (JSONRPC 1.0, streaming=True)

User: Review this pitch. I need the cost against the budget and the privacy risk.
  turn 1: ask_cost_analyst({"message":"Review this student project pitch for cost against budget. ...)
  turn 1: ask_privacy_reviewer({"message":"Review this student project pitch for personal data, ...)
    [Privacy Reviewer  0.1s] task c8bd6a4c TASK_STATE_SUBMITTED
    [Privacy Reviewer  0.1s] TASK_STATE_WORKING: Qwen3-1.7B-int4-ov on CPU, on this laptop (first call loads the model)
    [Cost Analyst  1.3s] task 90f4d1fe TASK_STATE_SUBMITTED
    [Cost Analyst  4.3s] TASK_STATE_WORKING: tool estimate_cost(gpt-6.1-sol, 18000 calls/day, 30 days) -> 496.8 USD
    [Cost Analyst  7.0s] TASK_STATE_WORKING: tool estimate_cost(gpt-6.1-sol, 1800 calls/day, 30 days) -> 49.68 USD
    [Privacy Reviewer 11.0s] artifact 'answer' (272 characters)
    [Privacy Reviewer 11.0s] TASK_STATE_COMPLETED
    [Cost Analyst 11.3s] artifact 'answer' (347 characters)
    [Cost Analyst 11.3s] TASK_STATE_COMPLETED

--- gpt-5.4 | 2 orchestrator model calls | 21.5s
```

The orchestrator made two model calls: one to delegate, one to write the answer. Both agents worked at the
same time, one in the cloud and one on the laptop CPU. The Cost Analyst made three more model calls of its
own, which the orchestrator never sees. With `--with-mcp` the same turn also called `list_data_files` (21.6 s).

Things to notice:

- The pitch reached the Privacy Reviewer but no cloud service saw it *from that agent*. The orchestrator is a
  cloud model, though, and it read the pitch first. Where the data goes is decided by the whole chain.
- A small local model gives a weaker review than the cloud model would. The orchestrator repeats it as is.
- When the local model folder is missing, the task ends in `TASK_STATE_FAILED` with the reason; the
  orchestrator tells the user that the privacy review is missing and still reports the cost.

---

## Which one when

| | Workflow patterns (24) | Supervisor and handoffs (25) | A2A (26–27) | MCP (13–18) |
| --- | --- | --- | --- | --- |
| Who decides the next step | Your code | A model, inside one program | A model, across programs | The model, from tool schemas |
| What is on the other end | A prompt | A node in the same graph | Another agent: own model, tools, state | A function with a JSON schema |
| Shared state | Python variables | One typed state object | None: only messages, tasks, artifacts | None: each call stands alone |
| Discovery | Not needed | Not needed | Agent Card at a well-known URL | `tools/list` |
| Transport | Function call | Function call | HTTP (JSON-RPC, REST or gRPC) | stdio or HTTP |
| Long-running work | You wait | Checkpoint + interrupt | Task states, streaming, polling | A tool call returns once |
| Best for | Known steps; lowest cost | Flexible order, one team, one codebase | Agents owned by different teams or vendors | Giving any agent access to systems and data |

Rules of thumb:

- Use the simplest thing that works: a single call, then a workflow pattern, then an agent, then several agents.
- More agents means more model calls. Lab 24 `parallel` needs 4 calls for three reviews and a memo; the Lab 25
  supervisor needed 10 for the same kind of memo.
- In-process handoffs (Lab 25) are enough while one team owns all the agents. A2A earns its cost when an agent
  must stay a black box: another team, another vendor, another machine, another security boundary.
- MCP and A2A are not alternatives. An A2A agent normally uses MCP (or plain functions) for its own tools.

---

## Exercises

1. **Lab 24.** Change the pitch in `review_scenario.py` to one frame every 30 seconds. Which patterns now
   reach a different verdict, and which reviewer text is still written for the old plan?
2. **Lab 24.** In `route`, send the cost class to a cheaper or local model and keep the others on the cloud
   model. Routing is also how you save money.
3. **Lab 24.** Add a fourth rule to `RUBRIC` that the first draft usually fails. How many rounds does it take?
4. **Lab 25.** Run without `--auto-approve` and ask for a change twice. Watch the checkpoint count grow, then
   find the saved `feedback` in `graph.get_state(config).values`.
5. **Lab 25.** Replace the supervisor's model call with a fixed order in code. Count the model calls again.
   What did the supervisor cost, and what did it give you?
6. **Lab 26.** Add a third agent, `feasibility`, on port 9103 (the instructions are in `review_scenario.py`).
   Start it and pass all three URLs to Lab 27 with `--urls`. Lab 27 needs no change.
7. **Lab 26.** Make the cost agent ask back: when the message has no token counts, finish with
   `updater.requires_input(...)` instead of an answer, and handle the state in Lab 27.
8. **Lab 27.** Stop one agent while the orchestrator runs (`--urls` mode). What does the model do with the error?

---

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `ModuleNotFoundError: a2a` | `pip install -r Agents_MCP_Skills/requirements.txt` |
| `ImportError` from `a2a...` | Check `pip show a2a-sdk`: the labs need 1.x. `pip install "a2a-sdk[http-server]>=1.0,<2"` |
| `ModuleNotFoundError: review_scenario` | Run the lab file itself (`python Agents_MCP_Skills/Agents_lab2x_....py`); `review_scenario.py` must be next to it |
| `KeyError: 'AZURE_OPENAI_API_KEY'` | Set the Lab 01 keys in `.env` in the repo root |
| `403 Public access is disabled` | Add `.openai.azure.com` to `NO_PROXY` and open a new terminal (see Setup) |
| Lab 26: "Port 9101 is already in use" | Another copy is running. Stop it or pass `--port` |
| Lab 26/27: `TASK_STATE_FAILED: ... Model folder not found` | Download `Qwen3-1.7B-int4-ov` into the repo root (see Setup), or set `LAB_MODELS_DIR` |
| Lab 27: "did not answer within 30 seconds" | Read `output/lab27_cost_agent.log` and `output/lab27_privacy_agent.log` |
| Lab 27 `--urls` to localhost fails behind a proxy | Use `127.0.0.1` or `localhost` in the URL: for those the lab ignores the proxy variables. For `curl` add `--noproxy "*"` |
| Lab 25: the run ends without asking | You passed `--auto-approve` |
| Lab 25: state is gone after a restart | `InMemorySaver` keeps checkpoints in memory only; a database checkpointer keeps them across runs |

Further reading: [A2A protocol](https://a2a-protocol.org) · [A2A Python SDK](https://github.com/a2aproject/a2a-python) ·
[LangGraph docs](https://langchain-ai.github.io/langgraph/) · [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents)
(the source of the five pattern names). Previous: `README_MCP.md` (Labs 13–18).
