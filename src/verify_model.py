
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"

model = joblib.load(OUT / "model.joblib")

features = list(model.feature_names_in_)


def verify_predictions(filename):
    """Compare les prédictions avec les résultats sauvegardés."""

    df = pd.read_csv(OUT / filename)

    X = df[features]

    predictions = model.predict(X)

    probabilities = model.predict_proba(X)

    saved_predictions = df["predicted_class"].to_numpy()

    probability_columns = [
        f"probability_{label}"
        for label in model.classes_
    ]

    saved_probabilities = df[
        probability_columns
    ].to_numpy()

    matching = predictions == saved_predictions

    max_difference = np.max(
        np.abs(probabilities - saved_probabilities)
    )

    print(f"\n--- {filename} ---")

    print("Instances :", len(df))

    print(
        "Prédictions identiques :",
        int(matching.sum()),
        "/",
        len(df)
    )

    print(
        "Écart maximal des probabilités :",
        max_difference
    )

    assert matching.all(), "Prédictions différentes."

    assert np.allclose(
        probabilities,
        saved_probabilities,
        atol=1e-8,
        rtol=0
    ), "Probabilités différentes."

    print("Vérification : OK")


if __name__ == "__main__":

    verify_predictions("selected_instances.csv")

    verify_predictions("debug_instances.csv")

    print("\nLes 18 instances sont vérifiées.")
