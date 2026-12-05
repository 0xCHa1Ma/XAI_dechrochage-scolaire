
from src.generation_campaign import (
    build_campaign,
    generation_id,
    load_completed
)

from src.generation_manager import (
    generate_with_retry,
    append_log
)

from src.llm_pipeline import OUT

from src.prompt_builder import PROMPT_VERSION

import time


TEST_CASES = {
    ("test_2615", "shap", "N3", "enseignant"),

    ("test_2615", "anchors", "N3", "etudiant"),

    ("test_2615", "counterfactual", "N3", "etudiant"),

    ("test_1400", "counterfactual", "N3", "famille"),

    ("test_0356", "anchors", "N2", None)
}


def main(execute=False):

    assert PROMPT_VERSION == "v5"

    output_path = OUT / "validation_v5.jsonl"

    completed = load_completed(output_path)

    jobs = []

    for job in build_campaign("debug"):

        meta = job["metadata"]

        case = (
            meta["instance_id"],
            meta["method"],
            meta["level"],
            meta["profile"]
        )

        if case in TEST_CASES:
            jobs.append(job)

    assert len(jobs) == 15

    print("Nombre de tests :", len(jobs))

    for job in jobs:

        meta = job["metadata"]

        identifier = generation_id(meta)

        print(
            meta["instance_id"],
            meta["method"],
            meta["level"],
            meta["profile"] or "-",
            meta["generator"]
        )

        if not execute:
            continue

        if identifier in completed:
            print("Déjà terminé.")
            continue

        result = generate_with_retry(
            meta["generator"],
            job["messages"],
            meta
        )

        record = {
            "generation_id": identifier,
            **meta,
            **result
        }

        append_log(record, path=output_path)

        completed.add(identifier)

        print("\n", result["text"])

        print("Tokens :", result["total_tokens"])
        print("Sauvegarde : OK\n")

        if not result["cache_hit"]:
            time.sleep(20)

    if execute:
        print("Tests terminés :", len(completed), "/15")
    else:
        print("Dry run : OK")
        print("Aucun appel API effectué.")


if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--execute",
        action="store_true"
    )

    args = parser.parse_args()

    main(execute=args.execute)
