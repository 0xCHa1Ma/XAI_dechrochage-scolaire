
import numpy as np

from src.llm_pipeline import OUT, load_jsonl

before = load_jsonl(
    OUT / "xai_explanations_before_fix.jsonl"
)

after = load_jsonl(
    OUT / "xai_explanations_corrected.jsonl"
)

original = {
    record["instance_id"]: record
    for record in before
}

same_features = 0
same_ranking = 0
same_directions = 0
numerically_close = 0

all_differences = []

for record in after:

    instance_id = record["instance_id"]

    old = original[instance_id]["shap"]

    new = record["shap"]

    old_features = [
        item["feature"]
        for item in old["top7"]
    ]

    new_features = [
        item["feature"]
        for item in new["top7"]
    ]

    old_values = {
        item["feature"]: item["contribution"]
        for item in old["top7"]
    }

    new_values = {
        item["feature"]: item["contribution"]
        for item in new["top7"]
    }

    features_match = (
        set(old_features) == set(new_features)
    )

    ranking_match = old_features == new_features

    common_features = (
        set(old_features) & set(new_features)
    )

    differences = [
        abs(old_values[f] - new_values[f])
        for f in common_features
    ]

    directions_match = features_match and all(
        np.sign(old_values[f]) == np.sign(new_values[f])
        for f in common_features
    )

    close = features_match and all(
        np.isclose(
            old_values[f],
            new_values[f],
            atol=1e-8,
            rtol=0
        )
        for f in common_features
    )

    same_features += int(features_match)
    same_ranking += int(ranking_match)
    same_directions += int(directions_match)
    numerically_close += int(close)

    all_differences.extend(differences)

    print(f"\n--- {instance_id} ---")
    print("Mêmes variables :", features_match)
    print("Même classement :", ranking_match)
    print("Mêmes directions :", directions_match)
    print("Contributions proches :", close)

    print(
        "Écart maximal :",
        max(differences, default=None)
    )

print("\n--- BILAN SHAP ---")

print("Mêmes variables :", same_features, "/15")
print("Même classement :", same_ranking, "/15")
print("Mêmes directions :", same_directions, "/15")
print("Contributions proches :", numerically_close, "/15")

print(
    "Écart maximal global :",
    max(all_differences, default=None)
)
