import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    api_key=os.getenv("GEMINI_API_KEY"),
)

MODEL = "gemini-4-hydrogen"

# The SYSTEM prompt: the AI's permanent role and rules
SYSTEM_PROMPT = """You are a patient, expert teacher.
You explain concepts clearly, accurately and step by step.
You adapt your language and depth to the learner's level.
If you are not sure about something, say so instead of guessing."""


def explain(topic, level):
    # The USER prompt template: {topic} and {level} get filled in each time
    user_prompt = f"""Explain "{topic}" to a {level} learner.

Use these sections:
1. In one sentence
2. Simple analogy
3. How it works (step by step)
4. Example
5. Common mistakes
6. What to learn next"""

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.4,
    )
    return response.choices[0].message.content


# Ask the user what to learn, then print the explanation
topic = input("What do you want to learn? ")
level = input("Your level (beginner / intermediate / advanced): ")

print(explain(topic, level))