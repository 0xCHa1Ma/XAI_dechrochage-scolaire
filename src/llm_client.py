
import os
import time
import requests

from datetime import datetime, timezone
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(override=True)

TEMPERATURE = 0.2

GENERATORS = {
    "qwen": {
        "provider": "groq",
        "model": "qwen/qwen3.8-27b"
    },

    "gpt_oss": {
        "provider": "groq",
        "model": "openai/gpt-oss-120b"
    },

    "gemini": {
        "provider": "google",
        "model": "gemini-3.5-flash-lite"
    }
}

def generate_groq(model, messages):
    """Génère une explication avec un modèle Groq."""

    api_key = os.getenv("GROQ_API_KEY", "").strip()

    if not api_key:
        raise ValueError("Clé API Groq manquante.")

    client = OpenAI(
        api_key=api_key,
        base_url="https://api.groq.com/openai/v1",
        timeout=120,
        max_retries=0
    )

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=TEMPERATURE
    )

    return {
        "text": response.choices[0].message.content,
        "input_tokens": response.usage.prompt_tokens,
        "output_tokens": response.usage.completion_tokens,
        "total_tokens": response.usage.total_tokens,
        "finish_reason": response.choices[0].finish_reason
    }

def generate_gemini(model, messages):
    """Génère une explication avec Gemini."""

    api_key = os.getenv("GEMINI_API_KEY", "").strip()

    if not api_key:
        raise ValueError("Clé API Gemini manquante.")

    url = (
        "https://generativelanguage.googleapis.com"
        f"/v1beta/models/{model}:generateContent"
    )

    headers = {
        "x-goog-api-key": api_key,
        "Content-Type": "application/json"
    }

    payload = {
        "systemInstruction": {
            "parts": [
                {"text": messages[0]["content"]}
            ]
        },

        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": messages[1]["content"]}
                ]
            }
        ],

        "generationConfig": {
            "temperature": TEMPERATURE
        }
    }

    response = requests.post(
        url,
        headers=headers,
        json=payload,
        timeout=120
    )

    response.raise_for_status()

    result = response.json()

    candidate = result["candidates"][0]

    text = "".join(
        part.get("text", "")
        for part in candidate["content"]["parts"]
        if not part.get("thought", False)
    )

    usage = result.get("usageMetadata", {})

    return {
        "text": text,
        "input_tokens": usage.get("promptTokenCount"),
        "output_tokens": usage.get("candidatesTokenCount"),
        "total_tokens": usage.get("totalTokenCount"),
        "finish_reason": candidate.get("finishReason")
    }

def generate_explanation(generator, messages):
    """Interface commune pour les trois générateurs."""

    if generator not in GENERATORS:
        raise ValueError(
            f"Générateur inconnu : {generator}"
        )

    config = GENERATORS[generator]

    provider = config["provider"]

    model = config["model"]

    timestamp = datetime.now(
        timezone.utc
    ).isoformat()

    start = time.perf_counter()

    if provider == "groq":

        result = generate_groq(
            model, messages
        )

    elif provider == "google":

        result = generate_gemini(
            model, messages
        )

    else:
        raise ValueError(
            f"Fournisseur inconnu : {provider}"
        )

    latency = time.perf_counter() - start

    if not result["text"] or not result["text"].strip():
        raise ValueError("Réponse vide du LLM.")

    result.update({
        "generator": generator,
        "provider": provider,
        "model": model,
        "temperature": TEMPERATURE,
        "timestamp": timestamp,
        "latency_seconds": latency
    })

    return result


if __name__ == "__main__":

    from pprint import pprint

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

    for generator in GENERATORS:

        print(f"\n--- {generator} ---")

        result = generate_explanation(
            generator,
            messages
        )

        pprint(result)
