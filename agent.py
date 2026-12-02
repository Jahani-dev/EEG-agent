import json

from dotenv import load_dotenv

load_dotenv()

import anthropic

from tools import TOOLS, compute_band_power

client = anthropic.Anthropic()
MODEL = "claude-sonnet-5-5"

# Tool name (what the LLM says) -> real Python function
from tools import TOOLS, compute_band_power

TOOL_FUNCTIONS = {"compute_band_power": compute_band_power}

SYSTEM = (
    "You are an EEG analysis assistant. Always use the tools to get "
    "numbers. Never guess values. Report the numbers you used."
)


def run_agent(question, max_turns=5):
    messages = [{"role": "user", "content": question}]
    calls = []   # record of every tool call

    for turn in range(max_turns):
        reply = client.messages.create(
            model=MODEL, max_tokens=4000, system=SYSTEM,   # was 1000
            tools=TOOLS, messages=messages,
        )
        print(f"[turn {turn + 1}] stop_reason = {reply.stop_reason}")

        # 1. Save the LLM's reply in the history
        messages.append({"role": "assistant", "content": reply.content})

        # 2a. Cut off -> say so clearly
        if reply.stop_reason == "max_tokens":
            return {"answer": "Stopped: the reply was cut off. Raise max_tokens.",
                    "tool_calls": calls}

        # 2b. No tool requested -> it's done
        if reply.stop_reason != "tool_use":
            return {"answer": "".join(b.text for b in reply.content
                                      if b.type == "text"),
                    "tool_calls": calls}

        # 3. Run every tool it asked for
        results = []
        for block in reply.content:
            if block.type == "tool_use":
                print(f"[turn {turn + 1}] running {block.name} {block.input}")
                func = TOOL_FUNCTIONS.get(block.name)
                try:
                    output = func(**block.input) if func else \
                             {"error": f"unknown tool {block.name}"}
                except Exception as e:
                    output = {"error": f"{type(e).__name__}: {e}"}
                results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": json.dumps(output),
                    "is_error": "error" in output,   # tells the LLM it failed
                })
                calls.append({"name": block.name, "input": block.input,
                              "output": output})

        # 4. Send all results back in one message
        messages.append({"role": "user", "content": results})

    return {"answer": "Stopped: reached max_turns.", "tool_calls": calls}


if __name__ == "__main__":
    import sys
    q = sys.argv[1] if len(sys.argv) > 1 else \
        "Is alpha power higher with eyes closed than with eyes open?"
    print("\nANSWER:\n", run_agent(q))
