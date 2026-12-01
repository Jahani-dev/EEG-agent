from dotenv import load_dotenv

load_dotenv()

import anthropic

client = anthropic.Anthropic()



reply = client.messages.create(
    model="claude-sonnet-5-5",
    max_tokens=1000,
    tools=TOOLS,
    messages=[
        {
            "role": "user",
            "content": "Is alpha power higher with eyes closed than "
            "with eyes open? Use the occipital channels.",
        }
    ],
)

print("stop_reason:", reply.stop_reason)
for block in reply.content:
    if block.type == "text":
        print("TEXT:", block.text)
    elif block.type == "tool_use":
        print("TOOL REQUEST:", block.name, block.input, "id =", block.id)
