"""Requêtes LLM avec journal complet, cache exact et reprises contrôlées."""

from __future__ import annotations

import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

from src.llm_cache import create_cache_key, read_cache, write_cache
from src.llm_client import GENERATORS, TEMPERATURE, generate_explanation
from src.prompt_builder import PROMPT_VERSION

OUT = Path(__file__).resolve().parents[1] / "outputs"
LOG_FILE = OUT / "llm_calls.jsonl"
MAX_ATTEMPTS = 5


def append_log(record, path=LOG_FILE):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def get_status_code(exc):
    code = getattr(exc, "status_code", None)
    if code is not None:
        return int(code)
    response = getattr(exc, "response", None)
    if response is not None:
        return getattr(response, "status_code", None)
    return None


def is_retryable(exc):
    code = get_status_code(exc)
    if code is not None:
        return code == 429 or 500 <= code < 600
    # N'importe quelle bibliothèque peut se retrouver à produire un échec réseau.
    return type(exc).__name__ in {
        "APIConnectionError", "APITimeoutError", "ConnectTimeout", "ReadTimeout",
        "ConnectionError", "Timeout", "TimeoutError", "ConnectError",
    }


def retry_after_seconds(exc):
    response = getattr(exc, "response", None)
    if response is None:
        return None
    value = getattr(response, "headers", {}).get("retry-after")
    try:
        return max(0.0, float(value)) if value is not None else None
    except (ValueError, TypeError):
        return None


def generate_with_retry(generator, messages, metadata=None):
    metadata = dict(metadata or {})
    if generator not in GENERATORS:
        raise ValueError(f"Générateur inconnu : {generator}")
    prompt_version = metadata.get("prompt_version", PROMPT_VERSION)
    cache_key = create_cache_key(generator, messages, prompt_version)
    cached = read_cache(cache_key)
    if cached is not None:
        append_log({
            "status": "cache_hit",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "cache_key": cache_key,
            "metadata": metadata,
            "generator": generator,
            "provider": GENERATORS[generator]["provider"],
            "model": GENERATORS[generator]["model"],
            "prompt_version": prompt_version,
            "temperature_requested": TEMPERATURE,
            "messages": messages,
            "response": cached,
        })
        return {**cached, "cache_hit": True, "cache_key": cache_key}

    for attempt in range(1, MAX_ATTEMPTS + 1):
        begin = time.perf_counter()
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "generator": generator,
            "provider": GENERATORS[generator]["provider"],
            "model": GENERATORS[generator]["model"],
            "temperature_requested": TEMPERATURE,
            "prompt_version": prompt_version,
            "cache_key": cache_key,
            "attempt": attempt,
            "metadata": metadata,
            "messages": messages,
        }
        try:
            result = generate_explanation(generator, messages)
            if result.get("finish_reason") not in ("stop", "STOP"):
                raise ValueError(
                    "Réponse incomplète ou interrompue ; vérifier finish_reason."
                )
            entry.update(status="success", response=result)
            append_log(entry)
            write_cache(cache_key, result)
            return {**result, "cache_hit": False, "cache_key": cache_key}
        except Exception as exc:
            code = get_status_code(exc)
            retry = is_retryable(exc)
            entry.update({
                "status": "error",
                "error_type": type(exc).__name__,
                "error_message": str(exc)[:500],
                "http_status": code,
                "retryable": retry,
                "latency_seconds": time.perf_counter() - begin,
            })
            append_log(entry)
            if not retry or attempt >= MAX_ATTEMPTS:
                raise
            delay = 2 ** attempt + random.random()
            suggested = retry_after_seconds(exc)
            if suggested is not None:
                delay = max(delay, suggested)
            if delay > 120:
                raise RuntimeError(
                    "Quota limité : campagne interrompue proprement. "
                    "Reprendre ultérieurement avec le même fichier JSONL."
                ) from exc
            print(f"Erreur temporaire ({code}); nouvelle tentative contrôlée.")
            time.sleep(delay)
    raise RuntimeError("Boucle de tentatives terminée sans résultat.")
