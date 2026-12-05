
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def load_instances(filename="selected_instances.csv"):
    """Charge les instances avec leurs valeurs originales."""

    df = pd.read_csv(OUT / filename)

    return df.set_index("instance_id")


def get_instance(instance_id, instances):
    """Récupère les données originales d'une instance."""

    return instances.loc[instance_id].to_dict()


def decode_feature(feature, instance):
    """Retrouve la variable et sa valeur originale."""

    prefix, name = feature.split("__", 1)

    if prefix == "categorical":
        variable, category = name.rsplit("_", 1)

        return {
            "variable": variable,
            "original_value": instance[variable],
            "category_explained": int(category),
            "category_present": int(
                instance[variable] == int(category)
            )
        }

    return {
        "variable": name,
        "original_value": instance[name]
    }


def prepare_shap(shap_data, instance):
    """Prépare une explication SHAP lisible."""

    cleaned = []

    for item in shap_data["top7"]:

        feature = decode_feature(
            item["feature"], instance
        )

        contribution = item["contribution"]

        feature["contribution"] = contribution

        if contribution > 0:
            feature["direction"] = "augmente"
        elif contribution < 0:
            feature["direction"] = "diminue"
        else:
            feature["direction"] = "neutre"

        cleaned.append(feature)

    return {
        "class_explained": shap_data["class_explained"],
        "top7": cleaned,
        "other_contribution_sum":
            shap_data["other_contribution_sum"]
    }


def prepare_anchors(anchors_data, predicted_class):
    """Prépare une explication Anchors lisible."""

    if anchors_data["status"] != "ok":
        return {
            "status": anchors_data["status"],
            "class_explained": predicted_class,
            "reason": anchors_data.get("reason")
        }

    precision = anchors_data["precision"]
    coverage = anchors_data["coverage"]

    return {
        "status": "ok",
        "class_explained": predicted_class,
        "conditions": anchors_data["rule"]["names"],
        "precision": precision,
        "coverage": coverage,
        "threshold": 0.95,
        "threshold_met": precision >= 0.95
    }




def prepare_counterfactual(cf_data, predicted_class):
    """Prépare une explication contrefactuelle lisible."""

    result = {
        "status": cf_data["status"],
        "original_class": predicted_class,
        "target_class": cf_data["target_class"],
        "actionable_features": cf_data["actionable_features"]
    }

    if cf_data["status"] != "ok":

        result["reason"] = cf_data.get("reason")

        return result

    changes = []

    for variable, values in cf_data["changes"].items():

        changes.append({
            "variable": variable,
            "before": values["before"],
            "after": values["after"]
        })

    result["changes"] = changes

    return result


def prepare_record(record, instances):
    """Regroupe les trois explications XAI d'une instance."""

    instance_id = record["instance_id"]

    instance = get_instance(instance_id, instances)

    predicted_class = record["predicted_class"]

    return {
        "instance_id": instance_id,

        "predicted_class": predicted_class,

        "probabilities": record["probabilities"],

        "shap": prepare_shap(
            record["shap"], instance
        ),

        "anchors": prepare_anchors(
            record["anchors"], predicted_class
        ),

        "counterfactual": prepare_counterfactual(
            record["counterfactual"], predicted_class
        )
    }



if __name__ == "__main__":
    from src.llm_pipeline import load_jsonl
    import json

    instances = load_instances()

    data = load_jsonl(
        OUT / "xai_explanations.jsonl"
    )

    prepared_records = []

    for record in data:

        prepared = prepare_record(
            record, instances
        )

        assert len(prepared["shap"]["top7"]) == 7

        # Vérifier que le résultat est sérialisable
        json.dumps(prepared, allow_nan=False)

        prepared_records.append(prepared)

        print(
            f"{prepared['instance_id']}: "
            "SHAP OK | Anchors processed | DiCE processed"
        )

    print(
        f"\n{len(prepared_records)} instances "
        "prepared successfully."
    )
