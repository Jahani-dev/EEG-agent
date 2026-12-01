import json

from dotenv import load_dotenv

load_dotenv()

import anthropic

from tools import TOOLS, compute_alpha_power

client = anthropic.Anthropic()
MODEL = "claude-sonnet-5-5"

# Tool name (what the LLM says) -> real Python function
TOOL_FUNCTIONS = {"compute_alpha_power": compute_alpha_power}

SYSTEM = (
    "You are an EEG analysis assistant. Always use the tools to get "
    "numbers. Never guess values. Report the numbers you used."
)


def run_agent(question, max_turns=5):
    messages = [{"role": "user", "content": question}]

    for turn in range(max_turns):
        reply = client.messages.create(
            model=MODEL,
            max_tokens=1000,
            system=SYSTEM,
            tools=TOOLS,
            messages=messages,
        )

        # 1. Save the LLM's reply in the history
        messages.append({"role": "assistant", "content": reply.content})

        # 2. No tool requested -> it's done
        if reply.stop_reason != "tool_use":
            return "".join(b.text for b in reply.content if b.type == "text")

        # 3. Run every tool it asked for
        results = []
        for block in reply.content:
            if block.type == "tool_use":
                print(f"[turn {turn + 1}] running {block.name} {block.input}")
                func = TOOL_FUNCTIONS[block.name]
                output = func(**block.input)
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": json.dumps(output),
                    }
                )

        # 4. Send all results back in one message
        messages.append({"role": "user", "content": results})

    return "Stopped: reached max_turns."


if __name__ == "__main__":
    q = (
        "Is alpha power higher with eyes closed than with eyes open? "
        "Use the occipital channels."
    )
    print("\nANSWER:\n", run_agent(q))
