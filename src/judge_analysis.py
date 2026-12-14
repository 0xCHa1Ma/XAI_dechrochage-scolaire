"""Étape 8.4 — Analyses des notes du juge.

    python -m src.judge_analysis [--simulation]

Produit dans outputs/judge/analysis/ :
  1_levels_by_method.csv + fig_levels_<méthode>.png  N1 / N2 / N3 par critère et par méthode
  2_generators.csv + 2_practical.csv                  comparaison des 3 LLMs (+ quotas, latence, longueur)
  3_incorrect_claims.csv + 3_hallucination_types.csv  types d'hallucinations, avec exemples
  4_domain_theory.csv                                 N1 vs N2 : recommandations impossibles
"""

from __future__ import annotations

import argparse
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import warnings

from scipy.stats import wilcoxon

warnings.filterwarnings("ignore", message="Exact p-value calculation")

from src.judge import CRITERIA, GENERATIONS_FILE, JUDGE_PROMPT_VERSION, output_paths, read_jsonl

NAMES = {"fidelite": "Fidélité", "absence_hallucination": "Absence d'hallucination",
         "respect_theorie_domaine": "Théorie du domaine", "adequation_profil": "Adéquation au profil",
         "actionnabilite": "Actionnabilité"}
METHODS = {"shap": "SHAP", "anchors": "Anchors", "counterfactual": "DiCE"}
COLORS = {"N1": "#B4B2A9", "N2": "#378ADD", "N3": "#1D9E75"}

# Classement AUTOMATIQUE et approximatif des affirmations incorrectes : à relire à la main.
TYPES = [
    ("Variable immuable ou non actionnable utilisée comme levier", r"immuable|non.actionnable|ne peut pas être modifi|levier"),
    ("Sens d'influence inversé", r"invers|sens d.influence|signe"),
    ("Règle Anchors inventée ou modifiée", r"règle|condition|anchor|seuil"),
    ("Contrefactuel présenté comme un conseil", r"contrefactuel|dice|défavorable"),
    ("Mélange de méthodes", r"méthode"),
    ("Causalité ou certitude", r"caus|certitude|certain|garanti"),
    ("Valeur, chiffre ou ordre faux", r"valeur|chiffre|probabilit|ordre|contribution|%|\d"),
]
IMPOSSIBLE = TYPES[0][1]


def mean_sd(series):
    series = series.dropna()
    return f"{series.mean():.2f} ± {series.std():.2f}" if len(series) else ""


def save(df, name, folder):
    df.to_csv(folder / name, index=False, encoding="utf-8-sig")
    print(f"\n=== {name} ===\n{df.to_string(index=False)}")


def claim_type(text):
    return next((name for name, pattern in TYPES if re.search(pattern, text)), "Autre")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulation", action="store_true")
    args = parser.parse_args()
    paths = output_paths(args.simulation)
    folder = paths["folder"] / "analysis"
    folder.mkdir(parents=True, exist_ok=True)

    notes = pd.DataFrame(read_jsonl(paths["notes"]))
    notes = notes[notes["version_prompt_juge"] == JUDGE_PROMPT_VERSION].drop_duplicates("generation_id", keep="last")
    gens = pd.DataFrame(read_jsonl(GENERATIONS_FILE))
    v = notes[notes["valide"]].copy()
    print(f"Notes : {len(notes)} | valides : {len(v)} | invalides : {len(notes) - len(v)}")

    # 1. N1 / N2 / N3 ---------------------------------------------------------------
    rows = []
    for (method, level), g in v.groupby(["methode", "niveau"]):
        rows.append({"méthode": METHODS[method], "niveau": level, "textes": len(g),
                     **{NAMES[c]: mean_sd(g[c]) for c in CRITERIA}, "cohérence": mean_sd(g["coherence"])})
    save(pd.DataFrame(rows), "1_levels_by_method.csv", folder)

    for method, gm in v.groupby("methode"):
        fig, ax = plt.subplots(figsize=(9, 4))
        for i, level in enumerate(["N1", "N2", "N3"]):
            g = gm[gm["niveau"] == level]
            ax.bar([k + (i - 1) * 0.26 for k in range(len(CRITERIA))], [g[c].mean() for c in CRITERIA], 0.26,
                   yerr=[g[c].std() for c in CRITERIA], color=COLORS[level], label=level, capsize=3)
        ax.set_xticks(range(len(CRITERIA)))
        ax.set_xticklabels([NAMES[c] for c in CRITERIA], fontsize=9)
        ax.set_ylim(1, 5.4)
        ax.set_ylabel("Note moyenne du juge (1 à 5)")
        ax.set_title(f"{METHODS[method]} : notes moyennes par niveau (barres = écart-type)")
        ax.legend(title="Niveau")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        fig.savefig(folder / f"fig_levels_{method}.png", dpi=150)
        plt.close(fig)

    # 2. Les 3 LLMs générateurs ----------------------------------------------------
    rows = []
    for generator, g in v.groupby("generateur"):
        rows.append({"générateur": generator, "textes": len(g), **{NAMES[c]: mean_sd(g[c]) for c in CRITERIA},
                     "profil (N3 seulement)": mean_sd(g[g["niveau"] == "N3"]["adequation_profil"]),
                     "cohérence": mean_sd(g["coherence"]),
                     "affirmations incorrectes / texte": round(g["nb_incorrectes"].mean(), 2),
                     "textes avec erreur grave": int((g["erreurs_graves"].map(len) > 0).sum())})
    save(pd.DataFrame(rows), "2_generators.csv", folder)

    gens["mots"] = gens["text"].str.split().str.len()
    practical = gens.groupby("generator").agg(
        modele=("model", "first"), fournisseur=("provider", "first"),
        latence_mediane_s=("latency_seconds", "median"), mots_median=("mots", "median"),
        plus_de_180_mots=("mots", lambda s: int((s > 180).sum())),
        tokens_sortie_median=("output_tokens", "median"),
        fins_anormales=("finish_reason", lambda s: int((s.str.lower() != "stop").sum())),
    ).reset_index()
    invalid = notes.groupby("generateur")["valide"].apply(lambda s: int((~s.astype(bool)).sum()))
    practical["reponses_juge_invalides"] = practical["generator"].map(invalid).fillna(0).astype(int)
    save(practical.round(2), "2_practical.csv", folder)

    # 3. Types d'hallucinations ----------------------------------------------------
    claims = []
    for _, r in v.iterrows():
        for c in r["evaluation"]["affirmations"]:
            if c["verdict"] == "incorrecte":
                claims.append({"type (automatique)": claim_type(f"{c['texte']} {c.get('justification', '')}".lower()),
                               "méthode": METHODS[r["methode"]], "niveau": r["niveau"], "générateur": r["generateur"],
                               "affirmation": c["texte"], "justification du juge": c.get("justification", ""),
                               "generation_id": r["generation_id"]})
    claims = pd.DataFrame(claims)
    claims.to_csv(folder / "3_incorrect_claims.csv", index=False, encoding="utf-8-sig")
    if not claims.empty:
        types = (claims.groupby("type (automatique)")
                 .agg(nombre=("affirmation", "size"), exemple=("affirmation", "first")).reset_index()
                 .sort_values("nombre", ascending=False))
        save(types, "3_hallucination_types.csv", folder)
    print("Classement automatique : relire 3_incorrect_claims.csv avant de conclure.")

    # 4. La théorie du domaine réduit-elle les recommandations impossibles ? ---------
    v["impossible"] = v["evaluation"].map(lambda ev: any(
        c["verdict"] == "incorrecte" and re.search(IMPOSSIBLE, f"{c['texte']} {c.get('justification', '')}".lower())
        for c in ev["affirmations"]))
    rows = []
    for method in ["shap", "anchors", "counterfactual", None]:
        g = v if method is None else v[v["methode"] == method]
        key = ["instance_id", "methode", "generateur"]
        pairs = g[g["niveau"] == "N1"].merge(g[g["niveau"] == "N2"], on=key, suffixes=("_n1", "_n2"))
        a, b = pairs["respect_theorie_domaine_n1"], pairs["respect_theorie_domaine_n2"]
        p_value = wilcoxon(a, b).pvalue if len(pairs) and (a != b).any() else None
        rows.append({"méthode": "Toutes" if method is None else METHODS[method], "paires N1/N2": len(pairs),
                     "N1 : textes avec reco impossible": int(pairs["impossible_n1"].sum()),
                     "N2 : textes avec reco impossible": int(pairs["impossible_n2"].sum()),
                     "note théorie N1": round(a.mean(), 2), "note théorie N2": round(b.mean(), 2),
                     "p-value Wilcoxon": round(p_value, 4) if p_value is not None else None})
    save(pd.DataFrame(rows), "4_domain_theory.csv", folder)
    print("\nPaire = même étudiant, même méthode, même LLM : seule la théorie du domaine change (P5).")


if __name__ == "__main__":
    main()
