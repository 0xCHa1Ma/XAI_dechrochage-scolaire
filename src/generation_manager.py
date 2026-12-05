
from curses import error
import json
import random
import time

from pathlib import Path
from datetime import datetime, timezone

import requests

from openai import (
    APIStatusError,
    APIConnectionError,
    APITimeoutError
)

from src.llm_client import (
    generate_explanation,
    GENERATORS,
    TEMPERATURE
)

from src.llm_cache import (
    create_cache_key,
    read_cache,
    write_cache
)

from src.prompt_builder import PROMPT_VERSION

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"

LOG_FILE = OUT / "llm_calls_v2.jsonl"

MAX_ATTEMPTS = 6


def append_log(entry, path=LOG_FILE):
    """Ajoute un événement au journal JSONL."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with path.open("a", encoding="utf-8") as file:

        file.write(
            json.dumps(
                entry,
                ensure_ascii=False,
                allow_nan=False
            ) + "\n"
        )


def get_status_code(error):
    """Récupère le code HTTP d'une erreur."""

    if isinstance(error, APIStatusError):
        return error.status_code

    if isinstance(error, requests.HTTPError):

        if error.response is not None:
            return error.response.status_code

    return None


def is_retryable(error):
    """Détermine si une nouvelle tentative est utile."""

    status = get_status_code(error)

    if status is not None:
        return status == 429 or 500 <= status < 600

    return isinstance(
        error,
        (
            APIConnectionError,
            APITimeoutError,
            requests.ConnectionError,
            requests.Timeout
        )
    )


def get_retry_after(error):
    """Récupère le délai recommandé par le fournisseur."""

    response = getattr(error, "response", None)

    if response is None:
        return None

    value = response.headers.get("retry-after")

    if value is None:
        return None

    try:
        delay = float(value)

        if delay >= 0:
            return delay

    except (ValueError, TypeError):
        pass

    return None

def generate_with_retry(
    generator,
    messages,
    metadata=None
):
    """Génère une réponse avec cache et nouvelles tentatives."""

    metadata = metadata or {}

    cache_key = create_cache_key(
        generator, messages
    )

    cached = read_cache(cache_key)

    if cached is not None:

        return {
            **cached,
            "cache_hit": True,
            "cache_key": cache_key
        }

    for attempt in range(1, MAX_ATTEMPTS + 1):

        start = time.perf_counter()

        log_entry = {
            "metadata": metadata,
            "generator": generator,
            "provider": GENERATORS[generator]["provider"],
            "model": GENERATORS[generator]["model"],
            "temperature": TEMPERATURE,
            "prompt_version": PROMPT_VERSION,
            "cache_key": cache_key,
            "attempt": attempt,
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),
            "messages": messages
        }

        try:

            result = generate_explanation(
                generator, messages
            )

            if result["finish_reason"] not in (
                "stop", "STOP"
            ):
                raise ValueError(
                    "Génération incomplète."
                )

        except Exception as error:

            retryable = is_retryable(error)
            print("Type d'erreur :", type(error).__name__)
            print("Code HTTP :", get_status_code(error))
            log_entry.update({
                "status": "error",
                "error_type": type(error).__name__,
                "http_status": get_status_code(error),
                "retryable": retryable,
                "latency_seconds":
                    time.perf_counter() - start
            })

            append_log(log_entry)

            if not retryable or attempt == MAX_ATTEMPTS:
                raise


            delay = 2 ** attempt + random.uniform(0, 1)

            recommended_delay = get_retry_after(error)

            if recommended_delay is not None:

                delay = max(
                    delay,
                    recommended_delay + 1
                )

            # Ne pas attendre indéfiniment en cas de quota épuisé
            if delay > 120:

                print(
                    "Quota temporairement épuisé. "
                    "Reprendre la campagne ultérieurement."
                )

                raise

            print(
                f"Erreur temporaire. "
                f"Nouvelle tentative dans {delay:.1f} s."
            )

            time.sleep(delay)

        else:

            log_entry.update({
                "status": "success",
                "response": result
            })

            append_log(log_entry)

            write_cache(cache_key, result)

            return {
                **result,
                "cache_hit": False,
                "cache_key": cache_key
            }


if __name__ == "__main__":

    messages = [
        {
            "role": "system",
            "content": "Tu es un assistant pédagogique."
        },
        {
            "role": "user",
            "content": (
                "Explique simplement ce qu'est SHAP "
                "en deux phrases."
            )
        }
    ]

    print("--- PREMIER APPEL ---")

    result1 = generate_with_retry(
        "qwen",
        messages,
        metadata={"test": True}
    )

    print(result1["text"])
    print("Cache hit:", result1["cache_hit"])

    print("\n--- DEUXIÈME APPEL ---")

    result2 = generate_with_retry(
        "qwen",
        messages,
        metadata={"test": True}
    )

    print(result2["text"])
    print("Cache hit:", result2["cache_hit"])

    assert result1["text"] == result2["text"]

    assert result2["cache_hit"] is True

    print("\nTest du gestionnaire : OK")
