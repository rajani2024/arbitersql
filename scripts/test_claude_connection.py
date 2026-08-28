"""
Day 3 — Step 0: Sanity check the Anthropic API connection.

Just confirms the API key, billing, and network path all work before we
build anything real on top of it. If this fails, nothing downstream will
work either -- better to catch that here with a clear error than debug it
buried inside agent code later.

Usage:
    python scripts/test_claude_connection.py
"""

import os
from dotenv import load_dotenv
import anthropic

load_dotenv()

api_key = os.getenv("ANTHROPIC_API_KEY")
if not api_key or api_key.startswith("sk-ant-xxxx"):
    raise ValueError(
        "ANTHROPIC_API_KEY is missing or still the placeholder value from "
        ".env.example -- check your .env file."
    )

client = anthropic.Anthropic(api_key=api_key)

print("Sending a test message to Claude...")
response = client.messages.create(
    model="claude-sonnet-4-6",
    max_tokens=100,
    messages=[
        {"role": "user", "content": "In one short sentence, confirm you're working."}
    ],
)

print("\nResponse from Claude:")
print(response.content[0].text)

print("\nToken usage:")
print(f"  input_tokens:  {response.usage.input_tokens}")
print(f"  output_tokens: {response.usage.output_tokens}")

print("\nConnection, key, and billing all confirmed working.")
