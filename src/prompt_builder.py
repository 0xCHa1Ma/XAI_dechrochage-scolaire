"""Prompts N1/N2/N3 du protocole final (15 cas, 3 méthodes, 5 configurations).

N1 = modèle + instance + prédiction + XAI ; N2 = N1 + théorie ;
N3 = N2 + profil du destinataire. N'envoyez jamais la vérité terrain.
"""

from __future__ import annotations

import json
from pathlib import Path

from src.domain_theory import build_domain_theory
from src.recipient_profiles import load_profile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
PROMPTS = ROOT / "prompts"
PROMPT_VERSION = "v6"

METHODS = ("shap", "anchors", "counterfactual")
PROFILES = ("etudiant", "famille", "enseignant")
CONFIGURATIONS = (
    ("N1", None),
    ("N2", None),
    ("N3", "etudiant"),
    ("N3", "famille"),
    ("N3", "enseignant"),
)


def load_model_information():
    """Métadonnées déjà évaluées du Random Forest : aucun réentraînement."""
    path = OUT / "evaluation_results.json"
    results = json.loads(path.read_text(encoding="utf-8"))
    return {
        "type": results["modele"],
        "hyperparametres": results["meilleurs_parametres"],
        "classes": ["Dropout", "Enrolled", "Graduate"],
        "accuracy_test": results["accuracy_test"],
        "f1_macro_test": results["f1_macro_test"],
        "rappel_par_classe": results["rappel_test_par_classe"],
        "moment_prediction": "Après le premier semestre",
        "variables_utilisees": 30,
    }


def compact_domain_theory(theory):
    """Conserver la représentation de la théorie déjà retenue pour N2/N3."""
    compact = {}
    for variable, info in theory.items():
        entry = {
            "statut": info["statut"],
            "justification": info["justification"],
        }
        if "Catégorielle" in info["type"]:
            if variable == "Application order":
                entry["bornes"] = "Entier de 0 à 9."
            elif "binaire" in info["type"].lower():
                entry["bornes"] = "0 ou 1"
            else:
                entry["bornes"] = (
                    "Catégories documentées uniquement. "
                    "Utiliser les valeurs décodées fournies."
                )
        else:
            entry["bornes"] = info["bornes"]
        if info["dependances"] != "Aucune dépendance explicite définie.":
            entry["dependances"] = info["dependances"]
        compact[variable] = entry
    return compact


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def build_prompt(record, method, level, profile=None):
    """Construire un prompt à partir du SEUL bloc llm_input validé.

    La classe réelle est conservée à part pour le juge indépendant.
    """
    if method not in METHODS:
        raise ValueError(f"Méthode XAI inconnue : {method}")
    if level not in ("N1", "N2", "N3"):
        raise ValueError(f"Niveau inconnu : {level}")
    if (level == "N3") != (profile is not None):
        raise ValueError("Un profil est obligatoire pour N3, interdit pour N1/N2.")
    if profile is not None and profile not in PROFILES:
        raise ValueError(f"Profil inconnu : {profile}")

    payload = record.get("llm_input")
    if not isinstance(payload, dict) or payload.get("instance_id") != record.get("instance_id"):
        raise ValueError("Cas XAI non consolidé, ou identifiants incohérents.")
    if "true_class" in payload or "true_class_for_evaluation_only" in payload:
        raise ValueError("Fuite de la vérité terrain dans llm_input.")

    prediction_data = payload["prediction"]
    method_keys = {"shap": "shap", "anchors": "anchors", "counterfactual": "dice"}
    explanation = {
        "methode": method,
        "resultat": payload["xai"][method_keys[method]],
    }
    prediction = {
        "classe_predite": prediction_data["class"],
        "probabilites": prediction_data["probabilities"],
        "confiance": prediction_data["confidence"],
        "incertain": prediction_data["is_uncertain"],
    }
    features = payload["student_features"]
    if len(features) != 30:
        raise ValueError("La présentation d'une instance doit avoir 30 variables.")

    system_prompt = (PROMPTS / "generator_system.txt").read_text(encoding="utf-8")
    # Modèle de texte utilisateur validé dans la campagne précédente ; ne pas le modifier.
    user_template = (PROMPTS / "generator_user_v5.txt").read_text(encoding="utf-8")
    user_prompt = user_template.format(
        model=_json(load_model_information()),
        instance=_json(features),
        prediction=_json(prediction),
        explanation=_json(explanation),
    )
    if level in ("N2", "N3"):
        theory = compact_domain_theory(build_domain_theory())
        user_prompt += (
            "\n\n<theorie_du_domaine>\n" + _json(theory)
            + "\n</theorie_du_domaine>\n"
            + "Respecte les contraintes du domaine. "
            + "Ne recommande jamais de modifier "
            + "une variable immuable ou non actionnable. "
            + "Pour les variables conditionnelles, "
            + "précise les conditions nécessaires."
        )
    if level == "N3":
        user_prompt += (
            "\n\n<profil_destinataire>\n" + load_profile(profile)
            + "\n</profil_destinataire>"
        )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def self_test(campaign="final"):
    """Contrôler tous les prompts sans importer de client API."""
    name = "xai_explanations.jsonl" if campaign == "final" else "debug_xai_explanations.jsonl"
    path = OUT / name
    if not path.exists():
        raise FileNotFoundError(f"Exécuter d'abord src.serialize_xai : {path}")
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    expected = 15 if campaign == "final" else 3
    if len(records) != expected or len({r["instance_id"] for r in records}) != expected:
        raise ValueError("Effectifs ou identifiants du lot incorrects.")
    count = 0
    for record in records:
        for method in METHODS:
            prompts = {}
            for level, profile in CONFIGURATIONS:
                messages = build_prompt(record, method, level, profile)
                user = messages[1]["content"]
                if '"true_class"' in user or "true_class_for_evaluation_only" in user:
                    raise ValueError("Fuite de la vérité terrain dans le texte générateur.")
                prompts[(level, profile)] = messages
                count += 1
            n1 = prompts[("N1", None)]
            n2 = prompts[("N2", None)]
            assert n1[0] == n2[0] and n2[1]["content"].startswith(n1[1]["content"])
            for profile in PROFILES:
                n3 = prompts[("N3", profile)]
                assert n3[0] == n1[0] and n3[1]["content"].startswith(n2[1]["content"])
            if method == "anchors":
                if record["instance_id"] == "test_1454":
                    assert "insufficient_support" in n1[1]["content"]
                if record["instance_id"] == "test_3240":
                    assert "search_criterion_not_met" in n1[1]["content"]
    assert count == expected * 3 * 5
    print(f"Campagne {campaign} : {count} prompts validés ; aucun appel API.")


if __name__ == "__main__":
    self_test("final")
