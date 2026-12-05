
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("Clé API Groq manquante.")

client = OpenAI(
    api_key=api_key,
    base_url="https://api.groq.com/openai/v1"
)

models = [
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-120b"
]

messages = [
    {
        "role": "system",
        "content": (
            "Tu es un assistant spécialisé "
            "en intelligence artificielle explicable."
        )
    },
    {
        "role": "user",
        "content": (
            "Explique en deux phrases simples "
            "la différence entre une prédiction "
            "et une certitude."
        )
    }
]

for model in models:

    print(f"\n--- {model} ---")

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.2
    )

    print(response.choices[0].message.content)

    print("\nInformations sur les tokens :")
    print(response.usage)
