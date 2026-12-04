"""
review_scenario.py - the shared scenario of Labs 24-27: reviewing a student project pitch.

The four labs look at the same pitch with the same specialists, so you can compare the orchestration
styles and not the task:
    Lab 24  the specialists are prompts inside five workflow patterns
    Lab 25  the specialists are LangGraph nodes under a supervisor
    Lab 26  two specialists become stand-alone A2A agents
    Lab 27  an orchestrator delegates to those agents over the network

Contents:
    PITCH, PITCH_NUMBERS      the project pitch and the numbers stated in it
    estimate_cost(...)        a real tool: exact token and USD arithmetic from a price list
    COST_TOOL                 its JSON schema, in the Responses API function-tool format
    FEASIBILITY, COST, PRIVACY, WRITER   the instructions of each specialist

The price list is illustrative (the per-1M-token figures used on the course slides). Check the vendor's
pricing page before you rely on a number in your own project.
"""

PITCH = """Project pitch: ShelfWatch (team of 3 students)
A small shop wants to know when a shelf runs empty or an item is taken without paying.
Plan: a laptop in the shop runs Phi-3.5-vision locally and describes one camera frame every 2 seconds,
10 hours a day. Each description is sent to the cloud model gpt-6.1-sol (about 260 input tokens per call
with the instructions, about 40 output tokens), which decides whether to alert the owner.
Pilot: one shop for 30 days. Cloud budget: 50 USD. Camera frames show customers and staff."""

# The numbers stated in the pitch, as arguments for estimate_cost.
PITCH_NUMBERS = {"model": "gpt-6.1-sol", "calls_per_day": 18000, "input_tokens_per_call": 260,
                 "output_tokens_per_call": 40, "days": 30}

# USD per 1 million tokens: (input, output). A local model costs nothing per token.
PRICE_PER_1M = {
    "gpt-6.1-sol": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
    "local-openvino": (0.00, 0.00),
}


def estimate_cost(model: str, calls_per_day: int, input_tokens_per_call: int,
                  output_tokens_per_call: int, days: int = 30) -> dict:
    """Exact cost of a plan: calls per day x tokens per call x days, priced from PRICE_PER_1M."""
    if model not in PRICE_PER_1M:
        return {"error": f"Unknown model '{model}'. Known models: {', '.join(PRICE_PER_1M)}"}
    price_in, price_out = PRICE_PER_1M[model]
    calls = calls_per_day * days
    input_tokens = calls * input_tokens_per_call
    output_tokens = calls * output_tokens_per_call
    cost = input_tokens / 1e6 * price_in + output_tokens / 1e6 * price_out
    return {"model": model, "calls": calls, "input_tokens": input_tokens, "output_tokens": output_tokens,
            "usd_per_1m_input": price_in, "usd_per_1m_output": price_out, "total_usd": round(cost, 2)}


COST_TOOL = {
    "type": "function", "name": "estimate_cost", "strict": True,
    "description": "Exact token count and USD cost of calling a model many times. Use it for every cost "
                   "figure; never do the arithmetic yourself. Known models: " + ", ".join(PRICE_PER_1M) + ".",
    "parameters": {
        "type": "object",
        "properties": {
            "model": {"type": "string", "enum": list(PRICE_PER_1M)},
            "calls_per_day": {"type": "integer", "description": "Model calls per day"},
            "input_tokens_per_call": {"type": "integer"},
            "output_tokens_per_call": {"type": "integer"},
            "days": {"type": "integer", "description": "Length of the period in days"},
        },
        "required": ["model", "calls_per_day", "input_tokens_per_call", "output_tokens_per_call", "days"],
        "additionalProperties": False,
    },
}

# Instructions of the specialists. Short answers keep the labs fast and the traces readable.
FEASIBILITY = ("You are a technical reviewer of student GenAI projects. Judge whether the plan can work on a "
               "laptop: model choice, speed, accuracy risks. Other reviewers cover cost and privacy. Give exactly "
               "3 bullet points, at most 20 words each.")
COST = ("You are a cost analyst for student GenAI projects. State the cost of the plan as written, compare it "
        "with the budget, and propose one change that fits the budget. Use only cost figures you were given "
        "or that a tool returned. At most 70 words.")
PRIVACY = ("You are a privacy and risk reviewer of student GenAI projects. Name the personal data involved, "
           "the main risk, and one concrete mitigation. Other reviewers cover cost and feasibility. Give exactly "
           "3 bullet points, at most 20 words each.")
WRITER = ("You write the review memo that goes back to the student team. Use only the findings you are given. "
          "Format: a one-line verdict (GO, GO WITH CHANGES or NO-GO), then 'Must fix' with at most 3 bullets, "
          "then 'Keep' with at most 2 bullets. At most 120 words. Plain text, no markdown headings.")


if __name__ == "__main__":
    print(PITCH, "\n")
    print("estimate_cost(**PITCH_NUMBERS) ->", estimate_cost(**PITCH_NUMBERS))
