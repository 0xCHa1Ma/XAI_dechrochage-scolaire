
import json
from pathlib import Path
import re

from src.prepare_xai import (
    load_instances,
    get_instance,
    prepare_record
)

from src.domain_theory import (
    build_domain_theory,
    decode_value
)

from src.recipient_profiles import load_profile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
PROMPTS = ROOT / "prompts"

PROMPT_VERSION = "v5"


def load_model_information():
    """Charge les informations du modèle final."""

    path = OUT / "evaluation_results.json"

    with open(path, encoding="utf-8") as file:
        results = json.load(file)

    return {
        "type": results["modele"],
        "hyperparametres":
            results["meilleurs_parametres"],
        "classes": [
            "Dropout", "Enrolled", "Graduate"
        ],
        "accuracy_test": results["accuracy_test"],
        "f1_macro_test": results["f1_macro_test"],
        "rappel_par_classe":
            results["rappel_test_par_classe"],
        "moment_prediction":
            "Après le premier semestre",
        "variables_utilisees": 30
    }


def prepare_instance(instance, theory):
    """Sélectionne et décode les variables du modèle."""

    cleaned = {}

    for variable in theory:

        value = instance[variable]

        cleaned[variable] = {
            "valeur_originale": value,
            "valeur_lisible": decode_value(
                variable, value, theory
            )
        }

    return cleaned


def decode_anchor_condition(condition, theory):
    """Décode les conditions catégorielles d'Anchors."""

    match = re.fullmatch(
        r"(.+?)\s*=\s*(-?\d+(?:\.\d+)?)",
        condition
    )

    if match is None:
        return condition

    variable = match.group(1).strip()

    value = float(match.group(2))

    if variable not in theory:
        return condition

    decoded = decode_value(
        variable, value, theory
    )

    if isinstance(decoded, str):
        return f"{condition} ({decoded})"

    return condition

def prepare_explanation(prepared, method, theory):
    """Sélectionne et décode une explication XAI."""

    if method not in ["shap", "anchors", "counterfactual"]:
        raise ValueError(f"Méthode inconnue : {method}")

    explanation = prepared[method]

    if method == "shap":

        for feature in explanation["top7"]:

            variable = feature["variable"]

            feature["valeur_lisible"] = decode_value(
                variable,
                feature["original_value"],
                theory
            )

            if "category_explained" in feature:

                feature["categorie_lisible"] = decode_value(
                    variable,
                    feature["category_explained"],
                    theory
                )

    elif method == "anchors":

        if explanation["status"] == "ok":

            explanation["conditions"] = [
                decode_anchor_condition(
                    condition, theory
                )
                for condition in explanation["conditions"]
            ]

    elif method == "counterfactual":

        for change in explanation.get("changes", []):

            variable = change["variable"]

            change["avant_lisible"] = decode_value(
                variable,
                change["before"],
                theory
            )

            change["apres_lisible"] = decode_value(
                variable,
                change["after"],
                theory
            )

    return {
        "methode": method,
        "resultat": explanation
    }


def compact_domain_theory(theory):
    """Construit une théorie compacte pour les LLMs."""

    compact = {}

    for variable, information in theory.items():

        entry = {
            "statut": information["statut"],
            "justification": information["justification"]
        }

        if "Catégorielle" in information["type"]:

            if variable == "Application order":

                entry["bornes"] = "Entier de 0 à 9."

            elif "binaire" in information["type"].lower():

                entry["bornes"] = "0 ou 1"

            else:

                entry["bornes"] = (
                    "Catégories documentées uniquement. "
                    "Utiliser les valeurs décodées fournies."
                )

        else:

            entry["bornes"] = information["bornes"]

        dependencies = information["dependances"]

        if dependencies != "Aucune dépendance explicite définie.":

            entry["dependances"] = dependencies

        compact[variable] = entry

    return compact


def build_prompt(
    record,
    instances,
    method,
    level,
    profile=None
):
    """Construit automatiquement un prompt N1, N2 ou N3."""

    if level not in ["N1", "N2", "N3"]:
        raise ValueError(f"Niveau inconnu : {level}")

    if level == "N3" and profile is None:
        raise ValueError("N3 nécessite un profil.")

    if level != "N3" and profile is not None:
        raise ValueError(
            "Le profil est réservé au niveau N3."
        )

    theory = build_domain_theory()

    model = load_model_information()

    instance = get_instance(
        record["instance_id"],
        instances
    )

    cleaned_instance = prepare_instance(
        instance, theory
    )

    prepared = prepare_record(
        record, instances
    )

    explanation = prepare_explanation(
        prepared, method, theory
    )

    prediction = {
        "classe_predite": record["predicted_class"],
        "probabilites": record["probabilities"]
    }

    system_prompt = (
        PROMPTS / "generator_system_v5.txt"
    ).read_text(encoding="utf-8")

    user_template = (
        PROMPTS / "generator_user_v5.txt"
    ).read_text(encoding="utf-8")


    user_prompt = user_template.format(
        model=json.dumps(
            model,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False
        ),
        instance=json.dumps(
            cleaned_instance,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False
        ),
        prediction=json.dumps(
            prediction,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False
        ),
        explanation=json.dumps(
            explanation,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False
        )
    )

    # N2 = N1 + théorie du domaine

    if level in ["N2", "N3"]:

        user_prompt += (
            "\n\n<theorie_du_domaine>\n"
            + json.dumps(
                compact_domain_theory(theory),
                ensure_ascii=False,
                separators=(",", ":")
            )
            + "\n</theorie_du_domaine>\n"
            + "Respecte les contraintes du domaine. "
            + "Ne recommande jamais de modifier "
            + "une variable immuable ou non actionnable. "
            + "Pour les variables conditionnelles, "
            + "précise les conditions nécessaires."
        )

    # N3 = N2 + profil destinataire

    if level == "N3":

        user_prompt += (
            "\n\n<profil_destinataire>\n"
            + load_profile(profile)
            + "\n</profil_destinataire>"
        )

    return [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": user_prompt
        }
    ]


if __name__ == "__main__":

    from src.llm_pipeline import load_jsonl

    instances = load_instances()

    data = load_jsonl(
        OUT / "xai_explanations.jsonl"
    )

    record = data[0]

    n1 = build_prompt(
        record, instances, "shap", "N1"
    )

    n2 = build_prompt(
        record, instances, "shap", "N2"
    )

    n3 = build_prompt(
        record, instances, "shap", "N3",
        profile="etudiant"
    )

    # Vérifier que le système reste identique

    assert (
        n1[0]["content"]
        == n2[0]["content"]
        == n3[0]["content"]
    )

    # Vérifier que N2 contient exactement N1
    # avant l'ajout du domaine

    assert n2[1]["content"].startswith(
        n1[1]["content"]
    )

    # Vérifier que N3 contient exactement N2
    # avant l'ajout du profil

    assert n3[1]["content"].startswith(
        n2[1]["content"]
    )

    for level, messages in [
        ("N1", n1),
        ("N2", n2),
        ("N3", n3)
    ]:

        content = messages[1]["content"]

        print(f"\n--- {level} ---")

        print("Caractères :", len(content))

        print(
            "Théorie du domaine :",
            "<theorie_du_domaine>" in content
        )

        print(
            "Profil destinataire :",
            "<profil_destinataire>" in content
        )

    print("\nLes trois niveaux sont validés.")
