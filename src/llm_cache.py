
import hashlib
import json
from pathlib import Path

from src.llm_client import GENERATORS, TEMPERATURE

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"

CACHE_DIR = OUT / "llm_cache_v2"

CACHE_DIR.mkdir(parents=True, exist_ok=True)


def create_cache_key(generator, messages):
    """Crée un identifiant unique pour une requête."""

    configuration = {
        "provider": GENERATORS[generator]["provider"],
        "model": GENERATORS[generator]["model"],
        "temperature": TEMPERATURE,
        "messages": messages
    }

    serialized = json.dumps(
        configuration,
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


def read_cache(cache_key):
    """Récupère une réponse déjà sauvegardée."""

    path = CACHE_DIR / f"{cache_key}.json"

    if not path.exists():
        return None

    with path.open(encoding="utf-8") as file:
        return json.load(file)


def write_cache(cache_key, result):
    """Sauvegarde une réponse dans le cache."""

    path = CACHE_DIR / f"{cache_key}.json"

    temporary_path = path.with_suffix(".tmp")

    with temporary_path.open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(
            result,
            file,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        )

    temporary_path.replace(path)


if __name__ == "__main__":

    messages = [
        {
            "role": "system",
            "content": "Assistant de test."
        },
        {
            "role": "user",
            "content": "Bonjour."
        }
    ]

    key1 = create_cache_key("qwen", messages)

    key2 = create_cache_key("qwen", messages)

    key3 = create_cache_key("gemini", messages)

    assert key1 == key2

    assert key1 != key3

    print("Même requête : même clé.")
    print("Modèle différent : clé différente.")

    test_key = "test_" + key1

    test_result = {
        "text": "Réponse fictive pour tester le cache."
    }

    write_cache(test_key, test_result)

    recovered = read_cache(test_key)

    assert recovered == test_result

    # Supprimer le fichier de test

    (CACHE_DIR / f"{test_key}.json").unlink()

    print("Écriture du cache : OK")
    print("Lecture du cache : OK")

    print("\nTous les tests du cache sont validés.")
