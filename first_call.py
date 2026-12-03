import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()  # reads the secret values from the .env file

client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=os.getenv("GROQ_API_KEY"),  # key comes from .env, not the code
)

response = client.chat.completions.create(
    MODEL = "openai/gpt-oss-120b",
    messages=[
        {"role": "user", "content": "Tell me about harness in AI clearly in few lines"}
    ],
)

print(response.choices[0].message.content)