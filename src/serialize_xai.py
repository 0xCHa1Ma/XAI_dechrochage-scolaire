
import argparse
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
TARGET = OUT / "xai_explanations.jsonl"
CLASSES = ("Dropout", "Enrolled", "Graduate")
METADATA = {
    "instance_id", "true_class", "predicted_class",
    "probability_Dropout", "probability_Enrolled", "probability_Graduate",
    "confidence", "probability_margin", "is_correct", "is_uncertain",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_jsonl(name, expected):
    path = OUT / name
    data = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    ids = [row["instance_id"] for row in data]
    require(len(data) == expected and len(set(ids)) == expected,
            f"{name} : {expected} identifiants distincts requis")
    return {row["instance_id"]: row for row in data}


def plain(value):
    return value.item() if hasattr(value, "item") else value


def main(campaign="final"):
    require(campaign in ("final", "debug"), "Campagne inconnue")
    is_final = campaign == "final"
    expected = 15 if is_final else 3
    instance_file = "selected_instances.csv" if is_final else "debug_instances.csv"
    readable_file = ("selected_instances_readable_v6.csv" if is_final
                     else "debug_instances_readable_v6.csv")
    selected = pd.read_csv(OUT / instance_file, float_precision="round_trip")
    readable = pd.read_csv(OUT / readable_file, float_precision="round_trip")
    require(len(selected) == len(readable) == expected, f"{expected} cas attendus")
    require(selected["instance_id"].is_unique and readable["instance_id"].is_unique,
            "Identifiants dupliqués")
    require(set(selected["instance_id"]) == set(readable["instance_id"]),
            "Les tableaux ne concernent pas les mêmes étudiants")
    require(set(selected.columns) == set(readable.columns),
            "Colonnes incohérentes entre les tableaux")
    features = [name for name in selected.columns if name not in METADATA]
    require(len(features) == 30, "30 variables attendues")

    readable = readable.set_index("instance_id")
    shap = load_jsonl("shap_v6.jsonl" if is_final else "debug_shap_v6.jsonl", expected)
    anchors = load_jsonl("anchors_llm.jsonl" if is_final else "debug_anchors_llm.jsonl", expected)
    dice = load_jsonl("dice_v6.jsonl" if is_final else "debug_dice_v6.jsonl", expected)
    expected_ids = set(selected["instance_id"])
    for name, source in [("SHAP", shap), ("Anchors", anchors), ("DiCE", dice)]:
        require(set(source) == expected_ids, f"{name} : étudiants différents de la sélection")

    results = []
    counts = {"shap_ok": 0, "anchors_accepted": 0,
              "dice_ok": 0, "dice_infeasible": 0}

    for _, row in selected.iterrows():
        identifier = row["instance_id"]
        predicted = str(row["predicted_class"])
        truth = str(row["true_class"])
        require(predicted in CLASSES and truth in CLASSES, "Classe inconnue")

        probabilities = {label: float(row[f"probability_{label}"]) for label in CLASSES}
        require(abs(sum(probabilities.values()) - 1.0) < 1e-9,
                f"{identifier} : probabilités non normalisées")
        require(max(probabilities, key=probabilities.get) == predicted,
                f"{identifier} : prédiction et probabilités incohérentes")
        require(abs(max(probabilities.values()) - float(row["confidence"])) < 1e-9,
                f"{identifier} : confiance incohérente")

        # Vérifier que la présentation conserve l'identité et la prédiction.
        text_row = readable.loc[identifier]
        require(str(text_row["predicted_class"]) == predicted and
                str(text_row["true_class"]) == truth,
                f"{identifier} : présentation incohérente")
        for label in CLASSES:
            require(abs(float(text_row[f"probability_{label}"]) -
                        probabilities[label]) < 1e-9,
                    f"{identifier} : probabilité de présentation différente")

        for name, source in [("SHAP", shap), ("Anchors", anchors), ("DiCE", dice)]:
            require(source[identifier]["predicted_class"] == predicted,
                    f"{identifier} : prédiction divergente dans {name}")

        s = shap[identifier]["shap"]
        require(s["status"] == "ok" and s["class_explained"] == predicted,
                f"{identifier} : SHAP invalide")
        top = s["top7"]
        require(len(top) == 7 and len({entry["variable"] for entry in top}) == 7,
                f"{identifier} : les 7 variables SHAP doivent être distinctes")
        reconstructed = (float(s["base_value"]) +
                         sum(float(item["contribution"]) for item in top) +
                         float(s["other_contribution_sum"]))
        require(abs(reconstructed - probabilities[predicted]) < 1e-6,
                f"{identifier} : additivité SHAP incorrecte")
        counts["shap_ok"] += 1

        a = anchors[identifier]
        a_ok = a["presentation_status"] == "validated_for_presentation"
        require(bool(a["validated_for_presentation"]) == a_ok,
                f"{identifier} : statut Anchors contradictoire")
        require(bool(a["rule_conditions_readable"]) == a_ok,
                f"{identifier} : règle Anchors incorrectement exposée")
        if a_ok:
            counts["anchors_accepted"] += 1

        cf = dice[identifier]["counterfactual"]
        status = cf["status"]
        require(status in ("ok", "infeasible_under_constraints"),
                f"{identifier} : statut DiCE à examiner : {status}")
        target = "Dropout" if predicted == "Graduate" else "Graduate"
        require(cf["target_class"] == target,
                f"{identifier} : classe cible DiCE incorrecte")
        if status == "ok":
            require(cf["found"] and cf["prediction_after"] == target and
                    cf["changes"], f"{identifier} : contrefactuel non vérifié")
            counts["dice_ok"] += 1
        else:
            require(not cf["found"], f"{identifier} : état DiCE contradictoire")
            counts["dice_infeasible"] += 1

        # Un générateur LLM reçoit uniquement ce bloc, jamais true_class.
        llm_input = {
            "instance_id": identifier,
            "student_features": {name: plain(text_row[name]) for name in features},
            "prediction": {
                "class": predicted,
                "probabilities": probabilities,
                "confidence": float(row["confidence"]),
                "is_uncertain": bool(row["is_uncertain"]),
            },
            "xai": {
                "shap": {
                    "class_explained": predicted,
                    "top7": top,
                    "other_contribution_sum": s["other_contribution_sum"],
                    "base_value": s["base_value"],
                    "unseen_categories": s["unseen_categories"],
                    "interpretation_warning": "Contributions au modèle, pas des causes prouvées.",
                },
                "anchors": {
                    "status": a["presentation_status"],
                    "validated_for_presentation": a_ok,
                    "rule_conditions": a["rule_conditions_readable"],
                    "message": a["message_for_llm"],
                    "warnings": a["warnings"],
                    "search_precision": a["precision_search"],
                    "validation_precision": a["precision_validation"],
                    "estimated_coverage": a["coverage_estimated"],
                    "training_support": a["training_support"],
                    "training_agreement": a["empirical_agreement_training"],
                    "sampling_limitation": a["sampling_limitation"],
                    "rounding_note": a["numeric_display_note"],
                },
                "dice": {
                    "status": status,
                    "target_class": target,
                    "permitted_features": cf["features_to_vary"],
                    "changes": cf.get("changes", {}),
                    "reason_if_unavailable": cf.get("reason"),
                    "probabilities_after": cf.get("probabilities_after"),
                    "is_uncertain_after": cf.get("is_uncertain_after"),
                    "interpretation": cf["interpretation"],
                    "assumptions": cf["assumptions"],
                    "warning": "Scénario hypothétique, pas de garantie causale ni de conseil.",
                },
            },
        }
        results.append({
            "instance_id": identifier,
            "true_class_for_evaluation_only": truth,
            "llm_input": llm_input,
        })

    require(counts["shap_ok"] == expected, "SHAP incomplet")
    require(counts["dice_ok"] + counts["dice_infeasible"] == expected,
            "DiCE incomplet")
    if is_final:
        require(counts == {"shap_ok": 15, "anchors_accepted": 5,
                           "dice_ok": 4, "dice_infeasible": 11},
                f"Bilan XAI final inattendu : {counts}")
    text = "".join(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n"
                   for item in results)
    target = TARGET if is_final else OUT / "debug_xai_explanations.jsonl"
    target.write_text(text, encoding="utf-8")

    print(f"=== RÉFÉRENCE XAI UNIFIÉE {campaign.upper()} ===")
    print("Étudiants :", len(results))
    print("SHAP :", counts["shap_ok"], "vérifiés")
    print("Anchors :", counts["anchors_accepted"], "présentés comme validés")
    print("DiCE :", counts["dice_ok"], "vérifiés ;",
          counts["dice_infeasible"], "infaisables sous contraintes")
    print("Vérité terrain séparée des données destinées au LLM : OK")
    print("Écrit :", target)
    print("Important : les anciennes générations LLM ne correspondent plus à ces instances.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--campaign", choices=("final", "debug"), default="final")
    args = parser.parse_args()
    main(args.campaign)
