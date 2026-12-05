"""
ReAct agent from scratch: Thought -> Action -> Action Input -> Observation ... -> Final Answer
Solves the exact interview question: discounted total, is 97 prime, 4-hour marathon pace.

  python react_agent.py          # offline: a scripted "LLM" plays the model so you can see the loop
  python react_agent.py --live   # real LLM via an OpenAI-compatible API (OPENAI_API_KEY, OPENAI_BASE_URL, MODEL)

Practise: rewrite this from a blank file in 20 minutes while explaining each part out loud.
"""
import ast
import json
import operator
import os
import re
import sys

# ---------------- 1. Tool registry ----------------
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg}


def calculator(expression: str) -> str:
    """Safe arithmetic evaluator (never use eval() on model output)."""
    def ev(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp):
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp):
            return _OPS[type(node.op)](ev(node.operand))
        raise ValueError("unsupported expression")
    return str(round(ev(ast.parse(expression, mode="eval").body), 6))


def is_prime(n: int) -> str:
    n = int(n)
    if n < 2:
        return "false"
    return str(all(n % d for d in range(2, int(n ** 0.5) + 1))).lower()


FACTS = {"marathon distance km": "42.195", "marathon distance miles": "26.219"}


def lookup_fact(query: str) -> str:
    return FACTS.get(query.lower().strip(), "not found")


TOOLS = {
    "calculator": (calculator, "Evaluate arithmetic. Input: {\"expression\": \"7*2*0.8\"}"),
    "is_prime": (is_prime, "Check primality. Input: {\"n\": 97}"),
    "lookup_fact": (lookup_fact, "Look up a fact. Input: {\"query\": \"marathon distance km\"}"),
}

# ---------------- 2. ReAct prompt (the 5 elements + tools + stop rule) ----------------
SYSTEM_PROMPT = f"""You answer questions by reasoning step by step and using tools.
Never do arithmetic in your head: always use the calculator.

Tools:
{chr(10).join(f"- {name}: {desc}" for name, (_, desc) in TOOLS.items())}

Use EXACTLY this format, one step per reply:
Thought: <what you need next>
Action: <one tool name>
Action Input: <JSON arguments>

You will then receive:
Observation: <tool result>

When you have everything, reply instead with:
Thought: I have all the information.
Final Answer: <answer to every part of the question>
"""

MAX_ITERATIONS = 8  # termination guard: no infinite loops / runaway cost


# ---------------- 3. Model backends ----------------
def live_llm(messages):
    from openai import OpenAI
    client = OpenAI(base_url=os.getenv("OPENAI_BASE_URL") or None)
    r = client.chat.completions.create(model=os.getenv("MODEL", "gpt-4o-mini"), messages=messages,
                                       temperature=0, max_tokens=300, stop=["Observation:"])
    return r.choices[0].message.content


SCRIPT = [  # what a good model would emit, step by step (offline demo)
    'Thought: First the subtotal: 7 items at $2.\nAction: calculator\nAction Input: {"expression": "7*2"}',
    'Thought: 7 > 5 items, so the 20% discount applies.\nAction: calculator\nAction Input: {"expression": "14*0.8"}',
    'Thought: Now check whether 97 is prime.\nAction: is_prime\nAction Input: {"n": 97}',
    'Thought: I need the marathon distance.\nAction: lookup_fact\nAction Input: {"query": "marathon distance km"}',
    'Thought: Pace = 240 minutes / 42.195 km.\nAction: calculator\nAction Input: {"expression": "240/42.195"}',
    "Thought: I have all the information.\nFinal Answer: Total is $11.20 (14 minus 20%). 97 is prime. "
    "4-hour marathon pace is about 5.69 min/km, i.e. roughly 5:41 per km.",
]


def scripted_llm(messages, _state={"i": 0}):
    out = SCRIPT[min(_state["i"], len(SCRIPT) - 1)]
    _state["i"] += 1
    return out


# ---------------- 4. The loop ----------------
def run_agent(question, llm):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}]
    seen_actions = set()
    for step in range(1, MAX_ITERATIONS + 1):
        reply = llm(messages).strip()
        print(f"\n--- step {step} ---\n{reply}")
        messages.append({"role": "assistant", "content": reply})

        final = re.search(r"Final Answer:\s*(.*)", reply, re.S)
        if final:                                             # termination condition #1
            return final.group(1).strip()

        action = re.search(r"Action:\s*(\w+)", reply)
        arg_text = re.search(r"Action Input:\s*(\{.*\})", reply, re.S)
        if not action or not arg_text:
            observation = "Error: reply did not follow the format. Give Action and Action Input, or Final Answer."
        elif action.group(1) not in TOOLS:
            observation = f"Error: unknown tool '{action.group(1)}'. Available: {list(TOOLS)}"
        else:
            key = (action.group(1), arg_text.group(1))
            if key in seen_actions:                           # loop detection
                observation = "Error: you already ran this exact action. Use the earlier result or finish."
            else:
                seen_actions.add(key)
                try:
                    fn = TOOLS[action.group(1)][0]
                    observation = fn(**json.loads(arg_text.group(1)))
                except Exception as e:                         # tool failure -> feed back, don't crash
                    observation = f"Error: tool failed: {e}"
        print(f"Observation: {observation}")
        messages.append({"role": "user", "content": f"Observation: {observation}"})
    return "Stopped: reached max iterations without a final answer."  # termination condition #2


if __name__ == "__main__":
    q = ("What is the total if I buy 7 items at $2 each with a 20% discount for orders over 5 items? "
         "Is 97 a prime number? What is the marathon pace for a 4-hour finish?")
    llm = live_llm if "--live" in sys.argv else scripted_llm
    answer = run_agent(q, llm)
    print(f"\n=== FINAL ===\n{answer}")
    print(f"\nLLM calls made: count the steps above. That is why ReAct is slower than one CoT call.")
