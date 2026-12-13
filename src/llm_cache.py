"""Cache immuable par fournisseur, modèle, paramètres et messages exacts."""

import hashlib
import json
from pathlib import Path

from src.llm_client import GENERATORS, TEMPERATURE

OUT = Path(__file__).resolve().parents[1] / "outputs"
CACHE_DIR = OUT / "llm_cache"


def create_cache_key(generator, messages, prompt_version="v6"):
    config = GENERATORS[generator]
    payload = {
        "provider": config["provider"],
        "model": config["model"],
        "temperature_requested": TEMPERATURE,
        "prompt_version": prompt_version,
        "messages": messages,
    }
    text = json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_cache(key):
    path = CACHE_DIR / f"{key}.json"
    if not path.exists():
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(record.get("text"), str) or not record["text"].strip():
        raise ValueError(f"Cache corrompu ou incomplet : {path}")
    return record


def write_cache(key, result):
    if not result.get("text"):
        raise ValueError("Ne jamais mettre en cache une réponse vide.")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    target = CACHE_DIR / f"{key}.json"
    if target.exists():
        if read_cache(key) != result:
            raise ValueError(f"Conflit de cache : {target}")
        return
    temp = CACHE_DIR / f".{key}.tmp"
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(target)


if __name__ == "__main__":
    msgs = [{"role": "system", "content": "Test"}, {"role": "user", "content": "Bonjour"}]
    assert create_cache_key("qwen", msgs) == create_cache_key("qwen", msgs)
    assert create_cache_key("qwen", msgs) != create_cache_key("gemini", msgs)
    print("Clés de cache : OK. Aucun fichier écrit.")
