
"""Génération XAI pour les instances de mise au point."""

from src.explain import main


if __name__ == "__main__":

    main(
        input_filename="debug_instances.csv",
        output_filename="debug_xai_explanations.jsonl"
    )
