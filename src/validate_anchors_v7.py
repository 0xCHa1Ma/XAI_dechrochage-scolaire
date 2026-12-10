

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.anchor_inputs_v6 import load_inputs
from src.anchors_v6 import raw_rule_mask


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"

PRECISION_THRESHOLD = 0.95
MINIMUM_SUPPORT = 30


def main():
    adapter, _, _ = load_inputs()

    source = OUT / "anchors_v6.jsonl"

    records = [
        json.loads(line)
        for line in source.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    assert len(records) == 15

    train = adapter.train_raw
    model = adapter.model

    results = []

    for record in records:
        identifier = record["instance_id"]
        anchor = record["anchors"]
        rule = anchor.get("rule")

        if rule is None:
            continue

        mask = raw_rule_mask(
            train,
            rule["conditions"]
        )

        matching = train.loc[mask]
        support = len(matching)

        assert support == anchor["training_matching_count"]

        empirical_coverage = support / len(train)

        if support > 0:
            predictions = model.predict(matching)

            successes = int(
                (predictions == record["predicted_class"]).sum()
            )

            agreement = successes / support

        else:
            successes = 0
            agreement = None

        adequate_support = support >= MINIMUM_SUPPORT

        meets_empirical_threshold = (
            agreement is not None
            and agreement >= PRECISION_THRESHOLD
        )

        meets_synthetic_threshold = (
            anchor.get("validation_precision") is not None
            and anchor["validation_precision"]
            >= PRECISION_THRESHOLD
        )

        if not adequate_support:
            status = "insufficient_support"

        elif not meets_empirical_threshold:
            status = "empirical_agreement_below_threshold"

        elif not meets_synthetic_threshold:
            status = "synthetic_validation_below_threshold"

        elif anchor["status"] != "ok":
            status = "search_not_accepted"

        else:
            status = "passes_all_descriptive_checks"

        results.append({
            "instance_id": identifier,
            "original_status": anchor["status"],
            "rule_length": anchor["length"],
            "alibi_precision": anchor["precision"],
            "synthetic_validation": anchor.get(
                "validation_precision"
            ),
            "train_support": support,
            "train_agreement_count": successes,
            "empirical_agreement": agreement,
            "empirical_coverage": empirical_coverage,
            "support_threshold": MINIMUM_SUPPORT,
            "validation_status_v7": status,
        })

    result = pd.DataFrame(results)

    print("\n=== VALIDATION ANCHORS V7 ===")

    display = result[
        [
            "instance_id",
            "rule_length",
            "train_support",
            "alibi_precision",
            "synthetic_validation",
            "empirical_agreement",
            "validation_status_v7",
        ]
    ].copy()

    print(
        display.to_string(
            index=False,
            float_format=lambda x: f"{x:.3f}",
        )
    )

    print("\n=== SYNTHÈSE ===")

    print(
        "Règles calculées :",
        len(result),
    )

    print(
        "Règles avec support >= 30 :",
        int((result["train_support"] >= MINIMUM_SUPPORT).sum()),
    )

    print(
        "Règles passant tous les contrôles descriptifs :",
        int(
            (
                result["validation_status_v7"]
                == "passes_all_descriptive_checks"
            ).sum()
        ),
    )

    print(
        "\nAttention : les accords calculés sur le train "
        "ne constituent pas une validation indépendante."
    )

    print(
        "La procédure de recherche Anchors n'a pas "
        "été modifiée dans cette étape."
    )

    output = OUT / "anchors_validation_v7.json"

    output.write_text(
        json.dumps(
            {
                "version": "v7_descriptive_validation",
                "precision_threshold": PRECISION_THRESHOLD,
                "minimum_support": MINIMUM_SUPPORT,
                "evaluation_data": "training_set",
                "limitation": (
                    "Accord empirique calculé sur les données "
                    "d'entraînement ; non indépendant du modèle. "
                    "Critères descriptifs supplémentaires et "
                    "non garanties statistiques."
                ),
                "results": results,
            },
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )

    print("\nÉcrit :", output)
    print("Aucun fichier Anchors v6 modifié.")


if __name__ == "__main__":
    main()