from dotenv import load_dotenv
load_dotenv()   # copies the values in .env into the environment

import anthropic
client = anthropic.Anthropic()


reply = client.messages.create(
    model="claude-sonnet-5-5",
    max_tokens=200,
    messages=[{"role": "user", "content": "In one sentence, what is the alpha rhythm in EEG?"}],
)
print(reply.content[0].text)
