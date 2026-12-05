
from src.llm_pipeline import OUT, load_jsonl

from src.prepare_xai import load_instances

from src.prompt_builder import build_prompt


def main():

    instances = load_instances(
        "debug_instances.csv"
    )

    records = load_jsonl(
        OUT / "debug_xai_explanations.jsonl"
    )

    methods = [
        "shap",
        "anchors",
        "counterfactual"
    ]

    configurations = [
        ("N1", None),
        ("N2", None),
        ("N3", "etudiant"),
        ("N3", "famille"),
        ("N3", "enseignant")
    ]

    count = 0

    for record in records:

        for method in methods:

            for level, profile in configurations:

                messages = build_prompt(
                    record,
                    instances,
                    method,
                    level,
                    profile
                )

                assert len(messages) == 2

                assert messages[0]["role"] == "system"

                assert messages[1]["role"] == "user"

                count += 1

                print(
                    record["instance_id"],
                    method,
                    level,
                    profile or "-",
                    "OK"
                )

    assert count == 45

    print(f"\n{count} prompts de mise au point validés.")


if __name__ == "__main__":
    main()
