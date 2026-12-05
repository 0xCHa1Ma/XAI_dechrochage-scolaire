
from src.llm_pipeline import OUT, load_jsonl

before = load_jsonl(
    OUT / "debug_xai_explanations_before_fix.jsonl"
)

after = load_jsonl(
    OUT / "debug_xai_explanations.jsonl"
)

before_by_id = {
    record["instance_id"]: record
    for record in before
}

assert set(before_by_id) == {
    record["instance_id"] for record in after
}

for new in after:

    instance_id = new["instance_id"]

    old = before_by_id[instance_id]

    print(f"\n--- {instance_id} ---")

    print(
        "Même prédiction :",
        old["predicted_class"] == new["predicted_class"]
    )

    print(
        "SHAP identique :",
        old["shap"] == new["shap"]
    )

    print("\nAnchors :")

    print(
        "Précision avant :",
        old["anchors"].get("precision")
    )

    print(
        "Précision après :",
        new["anchors"].get("precision")
    )

    print(
        "Couverture avant :",
        old["anchors"].get("coverage")
    )

    print(
        "Couverture après :",
        new["anchors"].get("coverage")
    )

    print("\nDiCE :")

    print(
        "Statut avant :",
        old["counterfactual"]["status"]
    )

    print(
        "Statut après :",
        new["counterfactual"]["status"]
    )

    print(
        "Modifications après :",
        new["counterfactual"].get("changes", {})
    )
