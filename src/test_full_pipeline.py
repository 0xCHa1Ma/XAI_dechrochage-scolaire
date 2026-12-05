
import pandas as pd

from src.domain_theory import build_domain_theory
from src.prompt_builder import build_prompt
from src.generation_manager import generate_with_retry
from src.llm_client import GENERATORS
import time

def create_synthetic_case():
    """Crée un cas entièrement fictif pour les tests."""

    theory = build_domain_theory()

    instance = {}

    for variable in theory:
        instance[variable] = 0

    instance.update({
        "Age at enrollment": 20,
        "Course": 9119,
        "Admission grade": 120,
        "Previous qualification (grade)": 125,
        "Curricular units 1st sem (enrolled)": 6,
        "Curricular units 1st sem (approved)": 2,
        "Curricular units 1st sem (evaluations)": 8,
        "Curricular units 1st sem (grade)": 9,
        "Tuition fees up to date": 0,
        "Scholarship holder": 1
    })

    instance["instance_id"] = "synthetic_001"

    instances = pd.DataFrame(
        [instance]
    ).set_index("instance_id")

    record = {
        "instance_id": "synthetic_001",
        "predicted_class": "Dropout",

        "probabilities": {
            "Dropout": 0.55,
            "Enrolled": 0.30,
            "Graduate": 0.15
        },

        "shap": {
            "class_explained": "Dropout",
            "top7": [],
            "other_contribution_sum": -0.02
        },

        "anchors": {
            "status": "ok",
            "rule": {
                "names": [
                    "Curricular units 1st sem (approved) <= 3",
                    "Tuition fees up to date = 0"
                ]
            },
            "precision": 0.96,
            "coverage": 0.12
        },

        "counterfactual": {
            "status": "ok",
            "target_class": "Graduate",
            "actionable_features": [
                "Tuition fees up to date"
            ],
            "changes": {
                "Tuition fees up to date": {
                    "before": 0,
                    "after": 1
                }
            }
        }
    }

    features = [
        ("Curricular units 1st sem (approved)", 0.12),
        ("Curricular units 1st sem (grade)", 0.08),
        ("Tuition fees up to date", 0.06),
        ("Scholarship holder", -0.04),
        ("Age at enrollment", -0.03),
        ("Admission grade", 0.02),
        ("Curricular units 1st sem (evaluations)", -0.01)
    ]

    for variable, contribution in features:

        prefix = (
            "binary"
            if variable in [
                "Tuition fees up to date",
                "Scholarship holder"
            ]
            else "numeric"
        )

        record["shap"]["top7"].append({
            "feature": f"{prefix}__{variable}",
            "value": instance[variable],
            "contribution": contribution
        })

    return record, instances


def main():

    record, instances = create_synthetic_case()

    configurations = [
        ("N1", None),
        ("N2", None),
        ("N3", "etudiant")
    ]

    for generator in GENERATORS:

        for level, profile in configurations:

            messages = build_prompt(
                record,
                instances,
                "shap",
                level,
                profile
            )

            print(
                f"\n--- {generator} | "
                f"{level} | {profile or '-'} ---"
            )

            result = generate_with_retry(
                generator,
                messages,
                metadata={
                    "campaign": "synthetic_test",
                    "instance_id": "synthetic_001",
                    "method": "shap",
                    "level": level,
                    "profile": profile
                }
            )

            print(result["text"])

            print("\nTokens:", result["total_tokens"])
            print("Cache hit:", result["cache_hit"])
            if not result["cache_hit"]:
                time.sleep(20)

    print("\nTest complet terminé.")


if __name__ == "__main__":
    main()
