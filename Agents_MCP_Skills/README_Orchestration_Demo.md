# Workshop live demo guide (PAGA-4: Orchestration and Agent Communication)

A run sheet for demoing Labs 24–27 live, in the order of the PAGA-4 deck
([PAGA-4_Orchestration_Agent_Communication.pptx](PAGA-4_Orchestration_Agent_Communication.pptx), in this folder;
slide numbers below refer to it). Each step gives the command, what to show, what students should see, how long
it takes and the talking points.

Every command and timing here was run on the instructor laptop on 2026-12-05: Foundry deployment `gpt-5.4`,
reasoning effort `low`, the local model on the CPU. One model call took 2 to 10 seconds that day, so your times
will differ; the call counts and the dollar figures will not. The wording of the model's answers changes from
run to run.

What each lab teaches and how the code works: [README_Orchestration.md](README_Orchestration.md).

---

## Reproduce every lab

Run from the repo root.

| Lab | Command | Expected | Measured |
| --- | --- | --- | --- |
| scenario | `python Agents_MCP_Skills/review_scenario.py` | the pitch, then `estimate_cost` → `total_usd: 496.8` | instant |
| 24 | `python Agents_MCP_Skills/Agents_lab24_orchestration_patterns.py --pattern chain` | 18,000 calls/day → 496.80 USD, 446.80 over budget | 2 model calls, 7.6 s |
| 24 | `... --pattern route --question "Are we allowed to film customers?"` | `[-> privacy]` | 2 calls, 6.5 s |
| 24 | `... --pattern parallel` | three reviews, one memo, two timings on the last line | 7 calls, 23.4 s |
| 24 | `... --pattern workers` | the planner writes 2 to 4 subtasks (3 here) | 5 calls, 10.8 s |
| 24 | `... --pattern evaluator` | draft 1 `FAIL`, draft 2 `PASS in round 2` | 4 calls, 15.7 s |
| 25 | `python Agents_MCP_Skills/Agents_lab25_supervisor_langgraph.py` | four handoffs, `PAUSED before node ('approval',)`, a prompt | 10 calls, 30 s + your typing |
| 26 | `python Agents_MCP_Skills/Agents_lab26_a2a_agent_server.py --agent cost --self-test` | two `estimate_cost` lines, then the answer | 11 s |
| 26 | `python Agents_MCP_Skills/Agents_lab26_a2a_agent_server.py --agent privacy --self-test` | three bullets from the local model | 9 s |
| 27 | `python Agents_MCP_Skills/Agents_lab27_a2a_orchestrator.py` | two agents discovered, both called in turn 1, task states streaming | 2 orchestrator calls, 19.4 s |

---

## Time plan

| Part | Slides | Labs | Minutes |
| --- | --- | --- | --- |
| The scenario | 4 | `review_scenario.py` | 2 |
| Workflow patterns | 5–8 | 24 | 12 |
| Supervisor and human in the loop | 9–11 | 25 | 8 |
| Agents over a protocol | 12–17 | 26, 27 | 15 |
| **Total** | | | **about 37** |

The model's waiting time in all of it adds up to about four minutes. **Short version (15 minutes):** steps
1, 2, 4, 7 and 11.

---

## Before class (10 minutes)

1. **Proxy — in every demo terminal, nowhere else.** Labs 24–27 all call Foundry. A private Foundry resource
   answers `403 Public access is disabled` to requests that go through the corporate proxy. In each
   **PowerShell** terminal you will demo from:

   ```powershell
   $env:NO_PROXY += ",.openai.azure.com"     # set (this terminal only)
   ```

   Closing the terminal is the undo. Do not use `setx` and do not delete `NO_PROXY`. Details:
   [Proxy: set, check, unset](../README_Reproduce_Demo.md#proxy-set-check-unset). Students on their own Azure
   for Students resources do not need this.
2. **Open three terminals** at the repo root with the environment active (`.venv\Scripts\activate`):
   **A** for the labs, **B** and **C** for the two A2A agents in Part 3. Do step 1 in all three.
3. **Check the two things these labs add:**

   ```powershell
   pip show a2a-sdk                 # Version: 1.x
   dir Qwen3-1.7B-int4-ov           # the local model of the Privacy Reviewer (the Lab 20 download)
   ```

4. **Dry-run once**, so you know the keys, the proxy and the local model work before anyone is watching:

   ```powershell
   python Agents_MCP_Skills/Agents_lab24_orchestration_patterns.py --pattern chain
   python Agents_MCP_Skills/Agents_lab27_a2a_orchestrator.py
   ```

   Expect 496.80 USD from the first, and both agents ending in `TASK_STATE_COMPLETED` in the second.
5. **Open in the editor:** `review_scenario.py`, and Labs 24–27 next to it. Make the terminal font large; the
   traces are the demo.

---

## Part 0: the scenario (slide 4)

### Step 1. One pitch, one real tool

```powershell
python Agents_MCP_Skills/review_scenario.py
```

- **Expect:** the ShelfWatch pitch, then
  `estimate_cost(**PITCH_NUMBERS) -> {... 'calls': 540000, ... 'total_usd': 496.8}`.
- **Say:** the budget in the pitch is 50 USD, the plan costs 496.80. Every lab today has to find that, and none
  of them lets a model do the arithmetic. One frame every 2 seconds for 10 hours is 18,000 calls a day.
- **Show in the editor:** `estimate_cost` is twelve lines of multiplication and a price table. The prices are
  the illustrative figures from the course slides.

---

## Part 1: five workflow patterns (slides 5–8)

All five are one file, `Agents_lab24_orchestration_patterns.py`. Run them one at a time, not with
`--pattern all`: the output of all five is three screens and takes 75 seconds.

### Step 2. Chain: code between the calls (slide 6)

```powershell
python Agents_MCP_Skills/Agents_lab24_orchestration_patterns.py --pattern chain
```

- **Expect:** three labelled lines and a summary. 2 model calls, 7.6 s.

  ```text
  [1 extract  model] {"model": "gpt-6.1-sol", "seconds_between_frames": 2, "hours_per_day": 10, ...
  [2 compute  code ] 18000 calls/day -> {... "total_usd": 496.8}
  [3 verdict  model] ... $496.80 ... $446.80 over the $50 budget ... 1 frame every 20 seconds ... $49.68
  ```

- **Point at:** the middle label says `code`. The model extracts numbers and explains; Python computes.
- **Say:** this is the cheapest pattern and the easiest to test: step 2 is an ordinary function with an
  ordinary unit test. A gate in code stops the chain when a number is missing from the pitch.

### Step 3. Routing: a classifier picks the prompt (slide 5)

```powershell
python Agents_MCP_Skills/Agents_lab24_orchestration_patterns.py --pattern route --question "Are we allowed to film customers?"
```

- **Expect:** `[-> privacy]` and three bullets. 2 calls, 6.5 s.
- **Live variation:** take a question from the class. `"Will this run on my laptop?"` should go to
  feasibility, `"What will the pilot cost?"` to cost.
- **Say:** the classifier returns an `enum`, so the code uses the answer as a dictionary key. Routing is also
  how you save money: send the easy class to a small or local model.

### Step 4. Parallel: the same three calls, at once (slide 6)

```powershell
python Agents_MCP_Skills/Agents_lab24_orchestration_patterns.py --pattern parallel
```

- **Expect:** `[feasibility]`, `[cost]`, `[privacy]`, `[aggregate]`, then the line to read aloud:

  ```text
  3 reviews one after the other: 11.7s   the same 3 in parallel: 8.5s
  ```

- **Say:** the parallel time is the slowest of the three calls, not their sum. The tokens, and the bill, are
  the same. The gain depends on the day: 11.7 s against 8.5 s on 2026-12-05, 16.2 s against 5.1 s the day
  before.
- **Point at:** the code is `asyncio.gather` over the same function the `for` loop called. Three of the seven
  model calls are the one-after-the-other baseline; the pattern itself needs four.

### Step 5. Orchestrator-workers: the model writes the plan (slide 5)

```powershell
python Agents_MCP_Skills/Agents_lab24_orchestration_patterns.py --pattern workers
```

- **Expect:** `[plan 1]` to `[plan 3]`, `[worker 1]` to `[worker 3]`, `[synthesize]`. 5 calls, 10.8 s.
- **The teaching moment:** read the cost worker's answer. It has no tool. On 2026-12-05 it counted the tokens
  correctly (162 million) and then wrote that the budget "likely won't" hold. Step 2 gave 496.80 USD for the
  same question, because code did the pricing.
- **Say:** the number of workers came from the planner's JSON, not from our code. The code still caps it at
  four: a model that plans can also over-plan.

### Step 6. Evaluator-optimizer: write, judge, rewrite (slide 7)

```powershell
python Agents_MCP_Skills/Agents_lab24_orchestration_patterns.py --pattern evaluator
```

- **Expect:** `[draft 1]`, `[evaluator] FAIL: ...` with the rules it broke, `[draft 2]`,
  `[evaluator] PASS in round 2`. 4 calls, 15.7 s. Some runs pass in round 1 or need round 3.
- **Point at:** the `FAIL` line names specific rules of `RUBRIC`. On 2026-12-05: "Propose a specific new
  frame-sending frequency" and "Name the privacy step done on the laptop". Draft 2 fixes exactly those.
- **Say:** the judge is a second model call with a rubric. The word limit is checked in Python, and the loop
  stops after three rounds whatever the judge says.

**Then slide 8** (which pattern, when), with the five traces still in the terminal's scrollback.

---

## Part 2: a supervisor and a human in the loop (slides 9–11)

### Step 7. Watch the handoffs, then stop the graph and change the memo

```powershell
python Agents_MCP_Skills/Agents_lab25_supervisor_langgraph.py
```

- **Expect, in about 30 s:**

  ```text
  [supervisor] handoff -> feasibility (Need laptop viability for local vision every two seconds.)
  [supervisor] handoff -> cost (Need token and USD estimate against the $50 pilot budget.)
    tool estimate_cost({"model":"gpt-6.1-sol","calls_per_day":18000,...}) -> 496.8 USD
    tool estimate_cost({"model":"gpt-6.1-sol","calls_per_day":1800,...}) -> 49.68 USD
  [supervisor] handoff -> privacy (...)
  [supervisor] handoff -> writer (All specialist reviews completed; ready for review memo.)

  PAUSED before node ('approval',) | 10 checkpoints saved for thread 'shelfwatch-review'
  Send this memo to the team? [y = send / or type what to change] >
  ```

- **While it runs, say:** each `handoff ->` line is a model's decision, with its reason in brackets. The order
  is not in our code. It was feasibility, cost, privacy in one run on 2026-12-05 and cost, privacy,
  feasibility in the next.
- **At the prompt, stop talking to the model and talk to the class.** The program is paused. The state is
  saved under a thread id. Nothing has been sent.
- **Type a change request** (this one worked in testing):

  ```text
  Add one line at the top with the cost in USD against the budget.
  ```

- **Expect:** `[approval] change requested -> writer`, a new memo that starts with the cost
  (`GO WITH CHANGES — Cost: $496.80 for 30 days vs $50 budget, over by $446.80`), and
  `PAUSED ... | 12 checkpoints saved`.
- **Type `y`.** Expect `[approval] approved -> send` and `[send] memo written to output/lab25_review_memo.md`.
  Last line: `gpt-5.4 | 11 model calls` and the supervisor's route.
- **Show in the editor** (slide 10): a specialist ends with `return Command(goto="supervisor", update={...})`.
  That return value is the handoff. Then `approval`: one call to `interrupt(...)`.
- **Say:**
  - Compare the bill. Step 4 produced three reviews and a memo with 4 model calls, because the code knew the
    order. The supervisor needed 10, and it ran the specialists one at a time.
  - Writing the file lives in its own node, `send`. On resume the `approval` node starts again from its first
    line, so a node with an interrupt may run twice. Never put a side effect in it.
- **If you are short of time:** `--auto-approve` runs the same graph without the prompt (10 calls, 30.1 s).

---

## Part 3: agents that talk to each other (slides 12–17)

### Step 8. An agent is an ordinary function (slide 15)

Terminal **A**:

```powershell
python Agents_MCP_Skills/Agents_lab26_a2a_agent_server.py --agent cost --self-test
```

- **Expect:** in 11 s, no HTTP involved:

  ```text
  Cost Analyst <- Review this plan. (+ the pitch)
    working: tool estimate_cost(gpt-6.1-sol, 18000 calls/day, 30 days) -> 496.8 USD
    working: tool estimate_cost(gpt-6.1-sol, 1800 calls/day, 30 days) -> 49.68 USD
  As written, the cloud plan costs $496.80 for 30 days, versus a $50 budget ...
  ```

- **Say:** this is the cost specialist of Lab 25, alone. The next step puts it behind a URL.

### Step 9. Start two agents and read a card (slides 14–15)

Terminal **B**, then terminal **C**. Leave both running:

```powershell
python Agents_MCP_Skills/Agents_lab26_a2a_agent_server.py --agent cost        # terminal B, port 9101
python Agents_MCP_Skills/Agents_lab26_a2a_agent_server.py --agent privacy     # terminal C, port 9102
```

- **Expect in each:** `A2A agent 'Cost Analyst' listening on http://127.0.0.1:9101/` and the card URL. They
  are up in a few seconds; the local model loads on the first question, not at start.
- **Open in a browser:** `http://127.0.0.1:9101/.well-known/agent-card.json`
- **Point at, in the card:** `name`, `description`, `skills[0].description` and `examples`,
  `supportedInterfaces` (`JSONRPC`, protocol `1.0`), `capabilities.streaming: true`.
- **Say:** this JSON is everything a caller knows about the agent. Which model it uses, its prompt, its tool:
  none of that is in the card. Open port 9102 as well: same format, a different agent, and nothing says that
  this one runs a small model on the laptop.

### Step 10. Talk to the agent without any SDK (slide 14)

Terminal **A** (PowerShell):

```powershell
$body = '{"jsonrpc":"2.0","id":"1","method":"SendMessage","params":{"message":{"messageId":"m1","role":"ROLE_USER","parts":[{"text":"What does 1000 calls a day cost for 30 days on gpt-6.1-sol with 200 input and 50 output tokens per call?"}]}}}'
$r = Invoke-RestMethod -Uri http://127.0.0.1:9101/ -Method Post -ContentType "application/json" -Headers @{ "A2A-Version" = "1.0" } -Body $body
$r.result.task.status.state
$r.result.task.artifacts[0].parts[0].text
$r.result.task | ConvertTo-Json -Depth 8
```

- **Expect:** after about 5 s, `TASK_STATE_COMPLETED`, then a sentence with **$27**, then the whole task: `id`,
  `status`, `artifacts`, and a `history` with the user message and the agent's tool call.
- **Say:** one HTTP POST, one JSON-RPC method, `SendMessage`. The answer is not a string. It is a **task**
  with a state and an **artifact**. That is the difference from a tool call: a task can take minutes, pause
  for input, fail, or be cancelled.
- **In Git Bash**, the same request with `curl` is in
  [README_Orchestration.md](README_Orchestration.md#lab-26-the-server). With
  `"method":"SendStreamingMessage"` it returns four events: task submitted, working (with the tool call),
  the artifact, completed.

### Step 11. The orchestrator discovers its team (slides 16–17)

Terminal **A**, with both agents still running in B and C:

```powershell
python Agents_MCP_Skills/Agents_lab27_a2a_orchestrator.py --urls http://127.0.0.1:9101 http://127.0.0.1:9102
```

- **Expect:** 2 orchestrator model calls, 16.4 s.

  ```text
  A2A agent  Cost Analyst      http://127.0.0.1:9101/  (JSONRPC 1.0, streaming=True)
  A2A agent  Privacy Reviewer  http://127.0.0.1:9102/  (JSONRPC 1.0, streaming=True)

  User: Review this pitch. I need the cost against the budget and the privacy risk.
    turn 1: ask_cost_analyst({"message":"Review this student project pitch for cost against budget. ...
    turn 1: ask_privacy_reviewer({"message":"Review this student project pitch for privacy risk. ...
      [Privacy Reviewer  0.0s] TASK_STATE_WORKING: Qwen3-1.7B-int4-ov on CPU, on this laptop (first call loads the model)
      [Cost Analyst  3.8s] TASK_STATE_WORKING: tool estimate_cost(gpt-6.1-sol, 18000 calls/day, 30 days) -> 496.8 USD
      [Privacy Reviewer  6.7s] TASK_STATE_COMPLETED
      [Cost Analyst  6.8s] TASK_STATE_COMPLETED
  ```

- **Point at:**
  - The two `turn 1:` lines. The model asked for both agents in the same turn, so they run at the same time.
  - The seconds in brackets. The lines of the two agents interleave: one works in the cloud, one on this CPU.
  - The tool names `ask_cost_analyst` and `ask_privacy_reviewer`. Nobody wrote them: the lab built one
    function tool from each card.
- **Say:**
  - This is the agent loop of Lab 17. The only new thing is where the tools come from.
  - The orchestrator made two model calls. The Cost Analyst made three more of its own, and the orchestrator
    never sees them. That is what a black box means here.
  - Read the privacy answer. A 1.7-billion-parameter model gives a weaker review than the cloud model would
    (on 2026-12-05 it suggested end-to-end encryption, which does not address filming customers). The
    orchestrator repeats it as is.
  - Where did the pitch go? The privacy agent kept it on the laptop, but the orchestrator is a cloud model and
    read it first. Privacy is a property of the whole chain.

### Step 12. The model chooses who to ask (slide 16)

```powershell
python Agents_MCP_Skills/Agents_lab27_a2a_orchestrator.py --urls http://127.0.0.1:9101 http://127.0.0.1:9102 --prompt "Is ShelfWatch within budget if it sends one frame every 30 seconds?"
```

- **Expect:** only `ask_cost_analyst` is called; `estimate_cost(gpt-6.1-sol, 1200 calls/day, 30 days) -> 33.12 USD`;
  the answer is yes, with 16.88 USD left. About 17 s.
- **Say:** the Privacy Reviewer was available and was not asked. The descriptions in the cards decided that.
  A vague card description is a routing bug.

### Step 13. A2A and MCP in the same loop (slide 13)

```powershell
python Agents_MCP_Skills/Agents_lab27_a2a_orchestrator.py --with-mcp --prompt "Review the pitch, and list the sample files in Data/ the team could test with."
```

- **Expect:** the two `A2A agent` lines, five `MCP tool` lines (`list_data_files`, `describe_image`,
  `transcribe_audio`, `generate_image`, `calculate`), then three calls in turn 1: two agents and
  `list_data_files`. About 23 s. Without `--urls` the lab starts its own two agents on free ports, so this
  works whether or not B and C are still running.
- **Say:** to the model all three are functions. In the code it is one dictionary, tool name → handler; the
  handler is `ask_agent` for A2A and `call_mcp_tool` for MCP. MCP gives an agent tools; A2A gives it
  colleagues. They are not alternatives.

### Step 14 (optional). An agent fails, and the orchestrator says so (slide 18)

Stop the privacy agent in terminal **C** (Ctrl+C) and start it again without its model:

```powershell
$env:LAB_MODELS_DIR = "C:\no_such_models"
python Agents_MCP_Skills/Agents_lab26_a2a_agent_server.py --agent privacy
```

Terminal **A**: repeat the command of step 11.

- **Expect:**
  `[Privacy Reviewer  0.6s] TASK_STATE_FAILED: RuntimeError: Model folder not found: C:\no_such_models\Qwen3-1.7B-int4-ov ...`,
  the Cost Analyst completing as before, and a final answer that reports the cost and says that no privacy
  review was obtained. About 21 s.
- **Say:** `FAILED` is a task state, not an exception in our program. The other agent's work is not lost, and
  the model is told the reason, so it can tell the user.
- **Afterwards:** Ctrl+C in terminal C, then `Remove-Item Env:LAB_MODELS_DIR` (or close the terminal).
- Tested on 2026-12-05 with the agent started from Git Bash (`LAB_MODELS_DIR=/c/no_such_models python ...`). The
  PowerShell form above was checked with `--self-test`: it gives the same `Model folder not found` error.

**Then slide 18** (what goes wrong with several agents) and slide 19 (the lab map).

---

## After class

1. Ctrl+C in terminals B and C. Check that nothing still listens: `netstat -ano | findstr ":9101 :9102"`
   prints no `LISTENING` line.
2. Close the demo terminals: that undoes the session-only `NO_PROXY` setting and `LAB_MODELS_DIR`.
3. The runs wrote `output/lab25_review_memo.md`, `output/lab27_cost_agent.log` and
   `output/lab27_privacy_agent.log`. The `output/` folder is not committed.

---

## If something goes wrong

| Symptom | Fix |
| --- | --- |
| `403 Public access is disabled` | This terminal still uses the corporate proxy: `$env:NO_PROXY += ",.openai.azure.com"`, then re-run |
| `KeyError: 'AZURE_OPENAI_API_KEY'` | The Lab 01 keys are missing from `.env` in the repo root |
| `ModuleNotFoundError: a2a`, or an `ImportError` from `a2a...` | `pip install -r Agents_MCP_Skills/requirements.txt`; the labs need `a2a-sdk` 1.x |
| Lab 26: `Port 9101 is already in use` | A copy from an earlier step is still running. Stop it, or pass `--port` |
| Lab 27 with `--urls` ends in a long traceback, last line `AgentCardResolutionError ... All connection attempts failed` | One of the agents is not running. Start it (step 9), or drop `--urls` and let the lab start its own |
| `TASK_STATE_FAILED: ... Model folder not found` (when you did not ask for it) | `hf download OpenVINO/Qwen3-1.7B-int4-ov --local-dir Qwen3-1.7B-int4-ov`, or unset `LAB_MODELS_DIR` |
| Lab 27: "did not answer within 30 seconds" | Read `output/lab27_cost_agent.log` and `output/lab27_privacy_agent.log` |
| Lab 25 ends without asking | You passed `--auto-approve` |
| Lab 24 `evaluator` passes in round 1 | It happens. Run it again, or show the `FAIL` line in step 6 of this guide |
| A step takes much longer than listed | The cloud model is slow today. Keep talking through the trace; the call counts are what matters |
| Step 10: the request hangs or returns an HTML error page | A proxy is in the way. Use `127.0.0.1`, not the machine name; in Git Bash add `--noproxy "*"` to `curl` |
