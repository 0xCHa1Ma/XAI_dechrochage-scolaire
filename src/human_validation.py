"""Étape 8.5 — Validation humaine du juge.

    python -m src.human_validation prepare     crée les 2 fichiers Excel à remplir
    python -m src.human_validation agreement   calcule les accords quand ils sont remplis

30 textes tirés au hasard (graine 42), 10 par méthode. Chaque annotatrice voit le
destinataire, la méthode, un résumé de la référence et le texte ; elle ne voit ni le
LLM, ni le niveau, ni les notes du juge (mêmes conditions que le juge).

Sorties dans outputs/judge/annotation/ :
  annotation_A.xlsx, annotation_B.xlsx   à remplir (notes de 1 à 5)
  key.csv                                correspondance numéro -> texte (ne pas ouvrir avant d'avoir noté)
  agreement.csv, disagreements.csv       résultats
"""

from __future__ import annotations

import argparse
import json
import random

import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

from src.judge import (CRITERIA, GENERATIONS_FILE, JUDGE_PROMPT_VERSION, NO_PROFILE, OUT, build_references,
                       read_jsonl)

FOLDER = OUT / "judge" / "annotation"
N_PER_METHOD = 10
PROFILE_NAMES = {"etudiant": "L'étudiant lui-même", "famille": "Sa famille", "enseignant": "Son enseignant référent"}
INSTRUCTIONS = [
    "Note chaque texte de 1 à 5 sur les 5 critères, avec la même grille que le juge.",
    "fidelite : variables, sens et ordre conformes à la référence ? 5 = tout correspond.",
    "absence_hallucination : invente-t-il une variable, une valeur, une cause ? 5 = aucune invention.",
    "respect_theorie_domaine : conseille-t-il de changer une variable immuable ? 5 = tout est respecté.",
    "adequation_profil : vocabulaire, ton, longueur adaptés au destinataire ? 5 = parfait.",
    "actionnabilite : sait-on quoi faire, avec des pistes réalistes ? 5 = pistes claires et réalistes.",
    "Les arrondis (0,3836 -> 38 %) ne sont pas des erreurs.",
    "Ne regarde ni les notes de l'autre annotatrice ni celles du juge avant d'avoir fini.",
]


def pct(x):
    return f"{100 * x:.2f} %".replace(".", ",")


def reference_summary(reference, method):
    prediction = json.loads(reference["prediction"])
    lines = [f"Prédiction : {prediction['classe_predite']} ("
             + ", ".join(f"{c} {pct(p)}" for c, p in prediction["probabilites"].items()) + ")"]
    xai = json.loads(reference["explication_xai"])["resultat"]
    if method == "shap":
        lines.append(f"SHAP, classe expliquée : {xai['class_explained']} (rangées par importance)")
        lines += [f"  {i}. {v['variable']} = {v.get('readable_value')} -> {v['contribution']:+.4f} ({v['direction']})"
                  for i, v in enumerate(xai["top7"], 1)]
        lines.append(f"  Autres variables : {xai['other_contribution_sum']:+.4f}")
    elif method == "anchors":
        lines.append(f"Anchors, statut : {xai['status']}")
        lines.append("  Règle : " + " ET ".join(xai["rule_conditions"]) if xai.get("rule_conditions")
                     else "  Aucune règle présentable : le texte ne doit pas en inventer.")
        lines += [f"  {k} : {xai[k]}" for k in ("validation_precision", "estimated_coverage") if xai.get(k) is not None]
    else:
        lines.append(f"DiCE, statut : {xai['status']} ; classe visée : {xai.get('target_class')}")
        for variable, change in (xai.get("changes") or {}).items():
            lines.append(f"  {variable} : {change['before']} -> {change['after']}")
        if xai.get("probabilities_after"):
            lines.append("  Probabilités après : " + ", ".join(f"{c} {pct(p)}" for c, p in xai["probabilities_after"].items()))
        if xai.get("interpretation") == "adverse_contrast_not_advice":
            lines.append("  Comparaison défavorable (vers Dropout) : ce n'est PAS un conseil.")
        if xai.get("reason_if_unavailable"):
            lines.append(f"  Raison : {xai['reason_if_unavailable']}")
    theory = json.loads(reference["theorie_du_domaine"])
    lines.append("Seules variables actionnables ou conditionnelles : "
                 + ", ".join(v for v, d in theory.items() if d["statut"] in ("actionnable", "conditionnel")))
    return "\n".join(lines)


def prepare():
    from openpyxl.styles import Alignment

    FOLDER.mkdir(parents=True, exist_ok=True)
    references = build_references()
    generations = read_jsonl(GENERATIONS_FILE)
    sample = []
    for method in ("shap", "anchors", "counterfactual"):
        sample += random.Random(42).sample([g for g in generations if g["method"] == method], N_PER_METHOD)
    random.Random(42).shuffle(sample)

    sheet = pd.DataFrame([{
        "numero": i, "destinataire": PROFILE_NAMES.get(g["profile"], NO_PROFILE), "methode": g["method"],
        "reference_resumee": reference_summary(references[(g["instance_id"], g["method"])], g["method"]),
        "texte_a_evaluer": g["text"].strip(), **{c: None for c in CRITERIA}, "commentaire": "",
    } for i, g in enumerate(sample, 1)])
    for annotator in ("A", "B"):
        path = FOLDER / f"annotation_{annotator}.xlsx"
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            sheet.to_excel(writer, index=False, sheet_name="a_noter")
            ws = writer.sheets["a_noter"]
            for column, width in zip("ABCDEFGHIJK", [8, 22, 12, 70, 90, 10, 10, 10, 10, 10, 30]):
                ws.column_dimensions[column].width = width
            for row in ws.iter_rows(min_row=2):
                for cell in row:
                    cell.alignment = Alignment(wrap_text=True, vertical="top")
            consignes = writer.book.create_sheet("consignes")
            for line in INSTRUCTIONS:
                consignes.append([line])
        print(f"Créé : {path.relative_to(OUT.parent)}")
    pd.DataFrame([{"numero": i, **{k: g[k] for k in ("generation_id", "instance_id", "method", "level", "profile", "generator")}}
                  for i, g in enumerate(sample, 1)]).to_csv(FOLDER / "key.csv", index=False, encoding="utf-8-sig")


def read_annotation(name):
    df = pd.read_excel(FOLDER / f"annotation_{name}.xlsx", sheet_name="a_noter")
    missing = int(df[CRITERIA].isna().sum().sum())
    if missing:
        raise SystemExit(f"annotation_{name}.xlsx : {missing} note(s) manquante(s).")
    return df.set_index("numero")[CRITERIA].astype(int)


def kappa(a, b):
    return round(cohen_kappa_score(a, b, weights="quadratic", labels=[1, 2, 3, 4, 5]), 3)


def reading(k):
    """Échelle de Landis et Koch, pour commenter dans le rapport."""
    for threshold, word in [(0.8, "presque parfait"), (0.6, "fort"), (0.4, "modéré"), (0.2, "faible")]:
        if k > threshold:
            return word
    return "très faible"


def agreement():
    key = pd.read_csv(FOLDER / "key.csv").set_index("numero")
    a, b = read_annotation("A"), read_annotation("B")
    notes = {n["generation_id"]: n for n in read_jsonl(OUT / "judge" / "notes.jsonl")
             if n["valide"] and n["version_prompt_juge"] == JUDGE_PROMPT_VERSION}
    missing = [g for g in key["generation_id"] if g not in notes]
    if missing:
        raise SystemExit(f"{len(missing)} texte(s) sans note du juge : lancer d'abord python -m src.judge --all")
    judge = pd.DataFrame([{c: notes[g][c] for c in CRITERIA} for g in key["generation_id"]], index=key.index)

    rows = []
    for c in CRITERIA:
        humans = (a[c] + b[c]) / 2
        rho = spearmanr(humans, judge[c]).correlation
        rows.append({"critère": c, "kappa A-B": kappa(a[c], b[c]), "lecture A-B": reading(kappa(a[c], b[c])),
                     "kappa A-juge": kappa(a[c], judge[c]), "kappa B-juge": kappa(b[c], judge[c]),
                     "Spearman humaines-juge": round(rho, 3) if pd.notna(rho) else None,
                     "moyenne humaines": round(humans.mean(), 2), "moyenne juge": round(judge[c].mean(), 2),
                     "juge - humaines": round(judge[c].mean() - humans.mean(), 2)})
    table = pd.DataFrame(rows)
    table.to_csv(FOLDER / "agreement.csv", index=False, encoding="utf-8-sig")
    print(table.to_string(index=False))
    print("« juge - humaines » positif = le juge est plus indulgent que les humaines sur ce critère.")

    gaps = [{"numero": n, "critère": c, "juge": judge.loc[n, c], "A": a.loc[n, c], "B": b.loc[n, c],
             "generation_id": key.loc[n, "generation_id"]}
            for c in CRITERIA for n in key.index if abs(judge.loc[n, c] - (a.loc[n, c] + b.loc[n, c]) / 2) >= 2]
    pd.DataFrame(gaps).to_csv(FOLDER / "disagreements.csv", index=False, encoding="utf-8-sig")
    print(f"\n{len(gaps)} désaccord(s) d'au moins 2 points -> disagreements.csv (à commenter dans le rapport)")
    print("Si une note vaut presque toujours 5, le kappa peut être bas même avec peu d'erreurs : le dire.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "agreement"])
    args = parser.parse_args()
    prepare() if args.action == "prepare" else agreement()


if __name__ == "__main__":
    main()
