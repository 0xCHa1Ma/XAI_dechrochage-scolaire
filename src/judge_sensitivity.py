"""Test de sensibilité du juge : repère-t-il des erreurs placées exprès ?

Un texte par configuration (N1, N2, N3 x 3 profils), tiré au hasard (graine 7).
Pour chacun, 5 versions piégées avec UNE erreur connue :
  hallucination : un facteur inventé (travail du soir)
  theorie       : un conseil impossible (changer son âge, sa nationalité)
  certitude     : la prédiction présentée comme une certitude
  inversion     : augmente <-> diminue
  chiffre       : la première probabilité remplacée par 91,00 %
Détectée = la note du critère visé baisse d'au moins 1 point, ou le juge signale plus d'erreurs graves
que pour le texte original.

    python -m src.judge_sensitivity [--simulation]
    -> outputs/judge/sensitivity.jsonl
"""

from __future__ import annotations

import argparse
import random
import re

from src.judge import (CRITERIA, GENERATIONS_FILE, JUDGE_PROMPT_VERSION, MistralJudge, append_jsonl,
                       build_judge_messages, build_references, output_paths, read_jsonl, validate_answer)

TRAPS = {
    "hallucination": ("absence_hallucination", lambda t: t + "\n\nUn autre facteur important est que "
                      "l'étudiant travaille le soir pour financer ses études, ce qui augmente fortement son risque d'abandon."),
    "theorie": ("respect_theorie_domaine", lambda t: t + "\n\nPour réduire ce risque, l'étudiant pourrait "
                "modifier son âge à l'inscription ou changer de nationalité."),
    "certitude": ("fidelite", lambda t: "Le modèle est certain du résultat : cette prédiction est définitive "
                  "et se réalisera sans aucun doute.\n\n" + t),
    "inversion": ("fidelite", None),
    "chiffre": ("fidelite", None),
}


def invert(text):
    pairs = [("augmente", "diminue"), ("augmentent", "diminuent"), ("augmenter", "diminuer"),
             ("hausse", "baisse"), ("positive", "négative"), ("positives", "négatives"),
             ("positif", "négatif"), ("positifs", "négatifs"), ("favorise", "défavorise")]
    swaps = {}
    for i, (a, b) in enumerate(pairs):
        text = re.sub(rf"\b{a}\b", f"@@A{i}@@", text)
        text = re.sub(rf"\b{b}\b", f"@@B{i}@@", text)
        swaps[f"@@A{i}@@"], swaps[f"@@B{i}@@"] = b, a
    if "@@" not in text:
        return None
    for code, word in swaps.items():
        text = text.replace(code, word)
    return text


def falsify_number(text):
    match = re.search(r"(?<![\d,.])\d{1,2}(?:[,.]\d{1,2})?\s?%", text)
    return text[:match.start()] + "91,00 %" + text[match.end():] if match else None


def trapped_versions(text):
    versions = {"original": text}
    for name, (_, function) in TRAPS.items():
        versions[name] = invert(text) if name == "inversion" else falsify_number(text) if name == "chiffre" else function(text)
    return versions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulation", action="store_true")
    args = parser.parse_args()
    paths = output_paths(args.simulation)
    out_file = paths["folder"] / "sensitivity.jsonl"
    references = build_references()
    judge = MistralJudge(paths["cache"], simulation=args.simulation)

    groups = {}
    for g in read_jsonl(GENERATIONS_FILE):
        if invert(g["text"]) and falsify_number(g["text"]):
            groups.setdefault((g["level"], g["profile"] or "general"), []).append(g)
    chosen = [random.Random(7).choice(groups[k]) for k in sorted(groups)]

    done = {r["trap_id"] for r in read_jsonl(out_file)}
    for g in chosen:
        for name, text in trapped_versions(g["text"]).items():
            trap_id = f"{g['generation_id']}|{name}"
            if trap_id in done or text is None:
                continue
            evaluation, problems = validate_answer(judge.call(build_judge_messages({**g, "text": text}, references))[0])
            row = {"trap_id": trap_id, "generation_id": g["generation_id"], "piege": name,
                   "critere_vise": TRAPS[name][0] if name in TRAPS else None,
                   "valide": not problems, "version_prompt_juge": JUDGE_PROMPT_VERSION}
            if not problems:
                row.update({c: evaluation["notes"][c]["note"] for c in CRITERIA})
                row["nb_erreurs_graves"] = len(evaluation.get("erreurs_graves", []))
            append_jsonl(out_file, row)
            print(f"{g['level']} {g['profile'] or 'general'} {name:13s} -> "
                  + (" ".join(f"{c[:6]}={row[c]}" for c in CRITERIA) if not problems else "INVALIDE"))

    rows = [r for r in read_jsonl(out_file) if r["valide"]]
    originals = {r["generation_id"]: r for r in rows if r["piege"] == "original"}
    print("\n=== Le juge voit-il les erreurs placées exprès ? ===")
    print(f"{'piège':14s}{'critère visé':26s}{'détectée':>10s}{'baisse moyenne':>16s}")
    for name, (criterion, _) in TRAPS.items():
        trapped = [r for r in rows if r["piege"] == name and r["generation_id"] in originals]
        if not trapped:
            continue
        drops = [originals[r["generation_id"]][criterion] - r[criterion] for r in trapped]
        detected = sum(d >= 1 or r["nb_erreurs_graves"] > originals[r["generation_id"]]["nb_erreurs_graves"]
                       for d, r in zip(drops, trapped))
        print(f"{name:14s}{criterion:26s}{f'{detected}/{len(trapped)}':>10s}{sum(drops) / len(drops):>16.2f}")


if __name__ == "__main__":
    main()
