"""Campagne LLM reproductible : 15 x 3 x 5 x 3 = 675 générations.

La commande SANS --execute est un contrôle 100 % hors ligne.
La reprise vérifie le contenu exact des prompts pour ne jamais mélanger v5/v6.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path

from src.llm_client import GENERATORS, TEMPERATURE
from src.prompt_builder import (
    build_prompt, PROMPT_VERSION, METHODS, CONFIGURATIONS,
)

OUT = Path(__file__).resolve().parents[1] / "outputs"
CAMPAIGNS = {
    "debug": {
        "xai": "debug_xai_explanations.jsonl",
        "output": "debug_llm_generations.jsonl",
        "expected": 3 * 3 * 5 * 3,
    },
    "final": {
        "xai": "xai_explanations.jsonl",
        "output": "llm_generations.jsonl",
        "expected": 15 * 3 * 5 * 3,
    },
}


def load_jsonl(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Fichier absent : {path}. Générer d'abord la référence XAI de cette campagne."
        )
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def request_id(metadata, messages):
    """ID stable incluant le vrai prompt, pas seulement la combinaison expérimentale."""
    payload = {"metadata": metadata, "messages": messages}
    return sha256_text(json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False))


def build_campaign(campaign):
    if campaign not in CAMPAIGNS:
        raise ValueError(f"Campagne inconnue : {campaign}")
    records = load_jsonl(OUT / CAMPAIGNS[campaign]["xai"])
    wanted = 15 if campaign == "final" else 3
    ids = [row["instance_id"] for row in records]
    if len(records) != wanted or len(set(ids)) != wanted:
        raise ValueError(f"{campaign} : {wanted} étudiants distincts attendus.")
    if len(GENERATORS) != 3:
        raise ValueError("La campagne exige trois familles génératrices distinctes.")
    families = {"qwen": "qwen", "gpt_oss": "gpt-oss", "gemini": "gemini"}
    if set(GENERATORS) != set(families):
        raise ValueError("Les trois modèles fixés par le protocole ont changé.")

    for record in records:
        for method in METHODS:
            for level, profile in CONFIGURATIONS:
                messages = build_prompt(record, method, level, profile)
                for generator, config in GENERATORS.items():
                    metadata = {
                        "campaign": campaign,
                        "instance_id": record["instance_id"],
                        "method": method,
                        "level": level,
                        "profile": profile,
                        "generator": generator,
                        "provider": config["provider"],
                        "model": config["model"],
                        "temperature_requested": TEMPERATURE,
                        "prompt_version": PROMPT_VERSION,
                    }
                    metadata["prompt_sha256"] = sha256_text(
                        json.dumps(messages, sort_keys=True, ensure_ascii=False, allow_nan=False)
                    )
                    yield {
                        "generation_id": request_id(metadata, messages),
                        "metadata": metadata,
                        "messages": messages,
                    }


def dry_run(campaign):
    jobs = list(build_campaign(campaign))
    ids = [j["generation_id"] for j in jobs]
    if len(ids) != CAMPAIGNS[campaign]["expected"] or len(set(ids)) != len(ids):
        raise ValueError("Effectifs incorrects ou doublons de requêtes.")
    print(f"=== DRY RUN {campaign.upper()} ===")
    print("Total :", len(jobs))
    for key in ("generator", "method", "level"):
        print(key, dict(Counter(j["metadata"][key] for j in jobs)))
    assert all(len(j["messages"]) == 2 for j in jobs)
    assert all('"true_class"' not in j["messages"][1]["content"] for j in jobs)
    assert all("true_class_for_evaluation_only" not in j["messages"][1]["content"] for j in jobs)
    print("Aucun doublon ; pas de vérité terrain ; aucun appel API.")
    print("Dry run : OK")


def load_completed(path):
    if not path.exists():
        return {}
    rows = load_jsonl(path)
    done = {}
    for row in rows:
        identifier = row.get("generation_id")
        if not identifier or not row.get("prompt_sha256"):
            raise ValueError(
                f"Ancien format de génération dans {path}. "
                "Archiver ce fichier hors d'outputs avant une nouvelle campagne."
            )
        if identifier in done:
            raise ValueError(f"Génération dupliquée dans {path} : {identifier}")
        if not isinstance(row.get("text"), str) or not row["text"].strip():
            raise ValueError(f"Réponse incomplète dans {path}: {identifier}")
        done[identifier] = row
    return done


def run_campaign(campaign, limit=None, instance=None, method=None, level=None):
    from src.generation_manager import generate_with_retry  # Import réel seulement à l'exécution.

    if limit is not None and limit < 1:
        raise ValueError("--limit doit être un entier positif.")
    jobs = list(build_campaign(campaign))
    expected = CAMPAIGNS[campaign]["expected"]
    if len(jobs) != expected or len({j["generation_id"] for j in jobs}) != expected:
        raise ValueError("Le nombre de jobs a changé ; ne rien envoyer.")
    output = OUT / CAMPAIGNS[campaign]["output"]
    output.parent.mkdir(parents=True, exist_ok=True)
    completed = load_completed(output)
    known = {job["generation_id"] for job in jobs}
    if set(completed) - known:
        raise ValueError(
            f"Fichier {output} contenant des prompts anciens ou non reconnus. "
            "Déplacer le fichier hors d'outputs avant un nouveau lot ; ne pas le supprimer."
        )
    for job in jobs:
        old = completed.get(job["generation_id"])
        if old is not None and old["prompt_sha256"] != job["metadata"]["prompt_sha256"]:
            raise ValueError("Reprise incohérente : hash du prompt différent.")

    chosen_jobs = [
        job for job in jobs
        if (instance is None or job["metadata"]["instance_id"] == instance)
        and (method is None or job["metadata"]["method"] == method)
        and (level is None or job["metadata"]["level"] == level)
    ]
    if not chosen_jobs:
        raise ValueError("Aucune requête correspondant aux filtres demandés.")
    count = 0
    print(f"Campagne {campaign} : {len(completed)}/{expected} déjà terminées.")
    print(f"Sélection : {len(chosen_jobs)} requêtes prévues ; "
          f"instance={instance or '*'}, méthode={method or '*'}, niveau={level or '*'}.")
    for job in chosen_jobs:
        if job["generation_id"] in completed:
            continue
        if limit is not None and count >= limit:
            break
        meta = job["metadata"]
        print(f"[{len(completed)+1}/{expected}] {meta['instance_id']} "
              f"{meta['method']} {meta['level']} {meta['profile'] or '-'} {meta['generator']}", flush=True)
        result = generate_with_retry(meta["generator"], job["messages"], meta)
        record = {
            "generation_id": job["generation_id"],
            **meta,
            **result,
        }
        if not record.get("text"):
            raise ValueError("Réponse vide : ne pas enregistrer comme terminée.")
        with output.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        completed[job["generation_id"]] = record
        count += 1
        print("Tokens :", record.get("total_tokens"), "| cache :", record.get("cache_hit"))
        if not result.get("cache_hit"):
            delay = float(os.environ.get("XAI_API_COOLDOWN_SECONDS", "20"))
            if delay > 0:
                time.sleep(delay)
    print(f"Nouvelles générations : {count} ; total : {len(completed)}/{expected}")


def main():
    parser = argparse.ArgumentParser(description="Campagnes LLM XAI")
    parser.add_argument("--campaign", choices=CAMPAIGNS, required=True)
    parser.add_argument("--execute", action="store_true", help="Autoriser des appels API réels")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--instance", default=None, help="Un cas précis, par exemple test_0356")
    parser.add_argument("--method", choices=METHODS, default=None,
                        help="Méthode SHAP, Anchors ou contrefactuel")
    parser.add_argument("--level", choices=("N1", "N2", "N3"), default=None,
                        help="Limiter les appels à un niveau de prompt")
    args = parser.parse_args()
    if args.execute:
        run_campaign(args.campaign, args.limit, args.instance, args.method, args.level)
    else:
        dry_run(args.campaign)


if __name__ == "__main__":
    main()
