"""Trois familles de générateurs : Qwen, GPT-OSS et Gemini.

Les SDK et les clés ne sont chargés qu'au moment d'un véritable appel API.
Un dry run peut donc fonctionner avec les seules dépendances locales.
"""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from pathlib import Path

TEMPERATURE = 0.2
ROOT = Path(__file__).resolve().parents[1]

# Identifiants prévus dans le protocole v6 ; la disponibilité dépend du compte.
GENERATORS = {
    "qwen": {"provider": "groq", "model": "qwen/qwen3.8-27b"},
    "gpt_oss": {"provider": "groq", "model": "openai/gpt-oss-120b"},
    "gemini": {"provider": "google", "model": "gemini-3.5-flash-lite"},
}


def load_credentials():
    try:
        from dotenv import load_dotenv
    except ImportError as exc:
        raise RuntimeError(
            "Installer python-dotenv dans .venv-legacy pour l'exécution API."
        ) from exc
    # N'écrase pas une clé déjà définie dans le terminal.
    load_dotenv(ROOT / ".env", override=False)


def generate_groq(model, messages):
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        raise ValueError("GROQ_API_KEY manquante dans .env ou l'environnement.")
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError(
            "Installer le paquet 'openai' dans .venv-legacy avant --execute."
        ) from exc
    client = OpenAI(
        api_key=key,
        base_url="https://api.groq.com/openai/v1",
        timeout=120,
        max_retries=0,  # Les tentatives sont contrôlées dans generation_manager.
    )
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=TEMPERATURE,
    )
    usage = response.usage
    return {
        "text": response.choices[0].message.content,
        "input_tokens": getattr(usage, "prompt_tokens", None),
        "output_tokens": getattr(usage, "completion_tokens", None),
        "total_tokens": getattr(usage, "total_tokens", None),
        "finish_reason": response.choices[0].finish_reason,
    }


def generate_gemini(model, messages):
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        raise ValueError("GEMINI_API_KEY manquante dans .env ou l'environnement.")
    try:
        import requests
    except ImportError as exc:
        raise RuntimeError("Installer le paquet 'requests' avant --execute.") from exc
    response = requests.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        headers={"x-goog-api-key": key, "Content-Type": "application/json"},
        json={
            "systemInstruction": {"parts": [{"text": messages[0]["content"]}]},
            "contents": [{"role": "user", "parts": [{"text": messages[1]["content"]}]}],
            "generationConfig": {"temperature": TEMPERATURE},
        },
        timeout=120,
    )
    response.raise_for_status()
    body = response.json()
    if not body.get("candidates"):
        raise ValueError("Gemini n'a renvoyé aucun candidat. Vérifier les filtres et quotas.")
    candidate = body["candidates"][0]
    parts = candidate.get("content", {}).get("parts", [])
    answer = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    usage = body.get("usageMetadata", {})
    return {
        "text": answer,
        "input_tokens": usage.get("promptTokenCount"),
        "output_tokens": usage.get("candidatesTokenCount"),
        "total_tokens": usage.get("totalTokenCount"),
        "finish_reason": candidate.get("finishReason"),
    }


def generate_explanation(generator, messages):
    if generator not in GENERATORS:
        raise ValueError(f"Générateur inconnu : {generator}")
    if len(messages) != 2 or [m["role"] for m in messages] != ["system", "user"]:
        raise ValueError("Le protocole exige un message system et un message user.")
    load_credentials()
    config = GENERATORS[generator]
    started_at = datetime.now(timezone.utc).isoformat()
    begin = time.perf_counter()
    if config["provider"] == "groq":
        answer = generate_groq(config["model"], messages)
    else:
        answer = generate_gemini(config["model"], messages)
    if not isinstance(answer["text"], str) or not answer["text"].strip():
        raise ValueError("Le fournisseur a renvoyé une réponse vide.")
    answer.update({
        "generator": generator,
        "provider": config["provider"],
        "model": config["model"],
        "temperature": TEMPERATURE,  # Paramètre demandé ; certains modèles peuvent l'ignorer.
        "timestamp": started_at,
        "latency_seconds": time.perf_counter() - begin,
    })
    return answer


if __name__ == "__main__":
    print("Générateurs configurés (aucun appel API) :")
    for name, config in GENERATORS.items():
        print(name, config["provider"], config["model"])
