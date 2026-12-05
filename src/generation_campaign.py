
import argparse
import json
import time

from src.llm_pipeline import OUT, load_jsonl
from src.prepare_xai import load_instances
from src.prompt_builder import build_prompt, PROMPT_VERSION
from src.llm_client import GENERATORS
from src.generation_manager import generate_with_retry


METHODS = [
    "shap",
    "anchors",
    "counterfactual"
]

CONFIGURATIONS = [
    ("N1", None),
    ("N2", None),
    ("N3", "etudiant"),
    ("N3", "famille"),
    ("N3", "enseignant")
]


CAMPAIGNS = {
    "debug": {
        "instances": "debug_instances.csv",
        "xai": "debug_xai_explanations.jsonl",
        "output": "debug_generations_v5.jsonl",
        "expected": 135
    },

    "final": {
        "instances": "selected_instances.csv",
        "xai": "xai_explanations_corrected.jsonl",
        "output": "llm_generations_v5.jsonl",
        "expected": 675
    }
}


def build_campaign(campaign):
    """Construit toutes les requêtes de la campagne."""

    config = CAMPAIGNS[campaign]

    instances = load_instances(
        config["instances"]
    )

    records = load_jsonl(
        OUT / config["xai"]
    )

    for record in records:

        for method in METHODS:

            for level, profile in CONFIGURATIONS:

                messages = build_prompt(
                    record,
                    instances,
                    method,
                    level,
                    profile
                )

                for generator in GENERATORS:

                    metadata = {
                        "campaign": campaign,
                        "instance_id": record["instance_id"],
                        "method": method,
                        "level": level,
                        "profile": profile,
                        "generator": generator,
                        "prompt_version": PROMPT_VERSION
                    }

                    yield {
                        "metadata": metadata,
                        "messages": messages
                    }


def dry_run(campaign):
    """Vérifie la campagne sans effectuer d'appel API."""

    from collections import Counter

    total = 0

    seen = set()

    by_generator = Counter()

    by_method = Counter()

    by_level = Counter()

    for job in build_campaign(campaign):

        meta = job["metadata"]

        identifier = (
            meta["instance_id"],
            meta["method"],
            meta["level"],
            meta["profile"],
            meta["generator"]
        )

        assert identifier not in seen, (
            "Combinaison dupliquée."
        )

        seen.add(identifier)

        assert len(job["messages"]) == 2

        total += 1

        by_generator[meta["generator"]] += 1
        by_method[meta["method"]] += 1
        by_level[meta["level"]] += 1

    expected = CAMPAIGNS[campaign]["expected"]

    assert total == expected, (
        f"Attendu : {expected}, obtenu : {total}"
    )

    print(f"\n--- Campagne {campaign} ---")

    print("Nombre total de requêtes :", total)

    print("\nPar générateur :")
    print(dict(by_generator))

    print("\nPar méthode XAI :")
    print(dict(by_method))

    print("\nPar niveau :")
    print(dict(by_level))

    print("\nAucun doublon détecté.")

    print("Aucun appel API effectué.")

    print("Dry run : OK")


def generation_id(metadata):
    """Identifie une combinaison expérimentale."""

    return "|".join([
        metadata["campaign"],
        metadata["instance_id"],
        metadata["method"],
        metadata["level"],
        metadata["profile"] or "general",
        metadata["generator"],
        metadata["prompt_version"]
    ])


def load_completed(path):
    """Récupère les générations déjà terminées."""

    if not path.exists():
        return set()

    completed = set()

    with path.open(encoding="utf-8") as file:

        for line in file:

            if line.strip():

                record = json.loads(line)

                completed.add(
                    record["generation_id"]
                )

    return completed


def run_campaign(campaign, limit=None):
    """Exécute une campagne avec reprise automatique."""

    config = CAMPAIGNS[campaign]

    output_path = OUT / config["output"]

    completed = load_completed(output_path)

    expected = config["expected"]

    new_generations = 0

    print(f"Campagne : {campaign}")
    print(f"Déjà terminées : {len(completed)}")
    print(f"Objectif : {expected}")

    for job in build_campaign(campaign):

        metadata = job["metadata"]

        identifier = generation_id(metadata)

        if identifier in completed:
            continue

        if limit is not None:

            if new_generations >= limit:
                break

        print(
            f"\n[{len(completed) + 1}/{expected}] "
            f"{metadata['instance_id']} | "
            f"{metadata['method']} | "
            f"{metadata['level']} | "
            f"{metadata['profile'] or '-'} | "
            f"{metadata['generator']}"
        )

        try:

            result = generate_with_retry(
                metadata["generator"],
                job["messages"],
                metadata
            )

        except Exception as error:

            print(
                "Campagne interrompue :",
                type(error).__name__
            )

            print(
                "Les résultats précédents "
                "sont conservés."
            )

            raise

        record = {
            "generation_id": identifier,
            **metadata,
            **result
        }

        with output_path.open(
            "a", encoding="utf-8"
        ) as file:

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    allow_nan=False
                ) + "\n"
            )

        completed.add(identifier)

        new_generations += 1

        print("Tokens :", result["total_tokens"])
        print("Cache :", result["cache_hit"])
        print("Sauvegarde : OK")

        if not result["cache_hit"]:

            time.sleep(20)

    print("\n--- Bilan ---")

    print("Nouvelles générations :", new_generations)

    print(
        f"Total terminé : "
        f"{len(completed)}/{expected}"
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Campagne de démocratisation XAI"
    )

    parser.add_argument(
        "--campaign",
        choices=["debug", "final"],
        required=True
    )

    parser.add_argument(
        "--execute",
        action="store_true"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit doit être positif.")

    if args.execute:

        run_campaign(
            args.campaign,
            args.limit
        )

    else:

        dry_run(args.campaign)
