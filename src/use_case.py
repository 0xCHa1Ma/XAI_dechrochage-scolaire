"""Étape 9 — Cas d'usage synthétique : « Inès » (prénom fictif), construite sur test_3944.

Pourquoi test_3944 : prédite Dropout (76,36 %) et réellement Dropout ; frais non à jour et dette,
donc un levier discutable ; règle Anchors validée ; DiCE ne trouve aucun changement financier
suffisant. Le prénom est inventé ; toutes les valeurs sont celles de l'instance.

Pour chaque destinataire (étudiante, famille, enseignant référent) :
  1. la prédiction ;
  2. l'explication reçue = le texte N3 DÉJÀ généré dans la campagne finale (aucun nouvel appel) ;
  3. trois questions de suivi (prompts/followup_questions_v1.json) ;
  4. les réponses du système : même LLM, même prompt N3, plus la question
     (prompts/followup_user_v1.txt). Chaque appel est journalisé.

    python -m src.use_case                    (Qwen, méthode SHAP, vrais appels : clé GROQ_API_KEY)
    python -m src.use_case --generator gemini
    python -m src.use_case --simulation       (test sans clé)

Durée : environ 10 minutes (quota gratuit de Groq : un appel par minute).
Sorties : outputs/use_case/calls.jsonl (journal complet) et outputs/use_case/ines.md (pour le rapport).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time

from src.judge import OUT, PROMPTS, append_jsonl, read_jsonl
from src.prompt_builder import PROFILES, build_prompt

CASE_ID = "test_3944"
NAME = "Inès"
FOLLOWUP_VERSION = "followup_v1"
FOLDER = OUT / "use_case"
PROFILE_TITLES = {"etudiant": "Inès elle-même", "famille": "Ses parents", "enseignant": "Son enseignant référent"}


def pct(x):
    return f"{100 * x:.2f} %".replace(".", ",")


def followup_messages(record, method, profile, explanation, question):
    """Même message système et même prompt N3 que la campagne, plus la question (P5 : on ajoute seulement)."""
    system, user = build_prompt(record, method, "N3", profile)
    template = (PROMPTS / "followup_user_v1.txt").read_text(encoding="utf-8")
    return [system, {"role": "user",
                     "content": user["content"] + template.format(explanation=explanation, question=question)}]


def ask(generator, messages, folder, simulation):
    """Un appel journalisé. Si la même question a déjà été posée (même prompt), on relit le journal."""
    key = hashlib.sha256(json.dumps([generator, messages], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    for call in read_jsonl(folder / "calls.jsonl"):
        if call["cache_key"] == key:
            return call["text"]
    if simulation:
        answer = {"text": "(réponse simulée)", "generator": generator, "provider": "simulation",
                  "model": "simulation", "temperature": None, "timestamp": None, "latency_seconds": 0}
    else:
        from openai import RateLimitError

        from src.llm_client import generate_explanation
        # Niveau gratuit de Groq : environ 7 000 tokens d'entrée par minute pour Qwen,
        # soit un seul appel par minute ici. On attend le délai indiqué par Groq puis on réessaie.
        for _ in range(8):
            try:
                answer = generate_explanation(generator, messages)
                break
            except RateLimitError as exc:
                found = re.search(r"try again in ([\d.]+)s", str(exc))
                wait = float(found.group(1)) + 3 if found else 60
                print(f"   quota Groq atteint : pause de {wait:.0f} s, puis nouvel essai")
                time.sleep(wait)
        else:
            raise SystemExit("Quota Groq toujours dépassé. Relance plus tard : les réponses déjà obtenues sont gardées.")
    append_jsonl(folder / "calls.jsonl", {"cache_key": key, "prompt_version": FOLLOWUP_VERSION,
                                          "messages": messages, **answer})
    return answer["text"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generator", default="qwen", choices=["qwen", "gpt_oss", "gemini"])
    parser.add_argument("--method", default="shap", choices=["shap", "anchors", "counterfactual"])
    parser.add_argument("--simulation", action="store_true")
    args = parser.parse_args()
    folder = OUT / ("use_case_simulation" if args.simulation else "use_case")
    folder.mkdir(parents=True, exist_ok=True)

    record = next(r for r in read_jsonl(OUT / "xai_explanations.jsonl") if r["instance_id"] == CASE_ID)
    data = record["llm_input"]
    questions = json.loads((PROMPTS / "followup_questions_v1.json").read_text(encoding="utf-8"))
    generations = {(g["profile"]): g for g in read_jsonl(OUT / "llm_generations.jsonl")
                   if g["instance_id"] == CASE_ID and g["method"] == args.method
                   and g["level"] == "N3" and g["generator"] == args.generator}

    features, prediction = data["student_features"], data["prediction"]
    lines = [f"# Cas d'usage : {NAME} (prénom fictif, instance {CASE_ID})", "",
             f"- {features['Gender']}, {features['Age at enrollment']} ans, filière {features['Course']}",
             f"- Frais de scolarité à jour : {features['Tuition fees up to date']} ; dette : {features['Debtor']}",
             f"- Unités validées au S1 : {features['Curricular units 1st sem (approved)']} sur "
             f"{features['Curricular units 1st sem (enrolled)']} inscrites",
             f"- Prédiction : **{prediction['class']}** ("
             + ", ".join(f"{c} {pct(p)}" for c, p in prediction["probabilities"].items()) + ")",
             f"- Explication : méthode {args.method}, générateur {args.generator}, niveau N3", ""]

    for profile in PROFILES:
        explanation = generations[profile]["text"].strip()
        lines += [f"## {PROFILE_TITLES[profile]}", "", "### Explication reçue", "", explanation, ""]
        for question in questions[profile]:
            print(f"{profile} : {question}")
            answer = ask(args.generator, followup_messages(record, args.method, profile, explanation, question),
                         folder, args.simulation)
            lines += [f"### « {question} »", "", answer.strip(), ""]

    lines += ["## À commenter dans le rapport", "",
              "- Ce qui change selon le destinataire : ton, vocabulaire, longueur, type de conseils.",
              "- Ce qui doit rester identique : la prédiction, les probabilités, les facteurs et leur sens.",
              "- Vérifier qu'aucune réponse ne recommande de changer une variable immuable "
              "(âge, résultats du S1) ni ne promet un résultat."]
    (folder / "ines.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nÉcrit : {(folder / 'ines.md').relative_to(OUT.parent)} | journal : {(folder / 'calls.jsonl').relative_to(OUT.parent)}")


if __name__ == "__main__":
    main()
