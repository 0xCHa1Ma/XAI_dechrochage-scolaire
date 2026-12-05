
from collections import Counter
from src.llm_pipeline import OUT, load_jsonl

before = load_jsonl(
    OUT / "xai_explanations_before_fix.jsonl"
)

after = load_jsonl(
    OUT / "xai_explanations_corrected.jsonl"
)

assert len(before) == len(after) == 15

original = {
    record["instance_id"]: record
    for record in before
}

assert set(original) == {
    record["instance_id"] for record in after
}

same_predictions = 0
same_shap = 0
anchors_valid = 0

counterfactual_status = Counter()

for record in after:

    instance_id = record["instance_id"]

    old = original[instance_id]

    if old["predicted_class"] == record["predicted_class"]:
        same_predictions += 1

    if old["shap"] == record["shap"]:
        same_shap += 1

    anchor = record["anchors"]

    if (
        anchor["status"] == "ok"
        and anchor.get("precision", 0) >= 0.95
    ):
        anchors_valid += 1

    status = record["counterfactual"]["status"]

    counterfactual_status[status] += 1

    print(f"{instance_id}: vérifié")

print("\n--- BILAN ---")

print("Prédictions identiques :", same_predictions, "/15")
print("SHAP identiques :", same_shap, "/15")
print("Anchors >= 95 % :", anchors_valid, "/15")
print("Statuts DiCE :", dict(counterfactual_status))

assert same_predictions == 15
