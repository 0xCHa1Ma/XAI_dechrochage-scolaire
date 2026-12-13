"""Compte les catégories du test sans sélectionner de cas ni écrire de fichiers."""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.data_pipeline import X_test, X_train, y_test

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["Dropout", "Enrolled", "Graduate"]

# Plan fixé avant la sélection des cas.
QUOTAS = {
    "correct_confident": 6,
    "correct_uncertain": 4,
    "wrong_uncertain": 3,
    "wrong_confident": 2,
}


def build_test_table():
    model = joblib.load(ROOT / "outputs/model.joblib")

    # Vérifier les variables et la séparation entraînement/test.
    features = list(model.feature_names_in_)

    if len(features) != 30 or set(features) != set(X_test.columns):
        raise ValueError(
            "Les variables du test ne correspondent pas au modèle."
        )

    if not X_test.index.is_unique or not y_test.index.is_unique:
        raise ValueError("Les identifiants du test ne sont pas uniques.")

    if set(X_test.index) & set(X_train.index):
        raise ValueError("Chevauchement entre entraînement et test.")

    # Utiliser les variables dans l'ordre attendu par le modèle.
    X = X_test.loc[:, features]
    classes = np.asarray(model.classes_)

    if set(classes) != set(CLASSES):
        raise ValueError("Les classes du modèle sont inattendues.")

    # Calculer et contrôler les probabilités.
    probabilities = np.asarray(model.predict_proba(X))

    if (
        probabilities.shape != (len(X), 3)
        or not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or (probabilities > 1).any()
        or not np.allclose(
            probabilities.sum(axis=1), 1.0, atol=1e-8, rtol=0
        )
    ):
        raise ValueError("Les probabilités ne sont pas valides.")

    predictions = model.predict(X)

    if not np.array_equal(
        predictions, classes[probabilities.argmax(axis=1)]
    ):
        raise ValueError(
            "Incohérence entre classes prédites et probabilités."
        )

    # Construire le tableau des étudiants du test.
    table = X.copy()
    table.insert(
        0,
        "instance_id",
        [f"test_{i:04d}" for i in X.index],
    )

    table["true_class"] = y_test.loc[X.index].to_numpy()
    table["predicted_class"] = predictions

    # L'ordre des probabilités vient du modèle, pas d'une supposition.
    for column, label in enumerate(classes):
        table[f"probability_{label}"] = probabilities[:, column]

    table["confidence"] = probabilities.max(axis=1)
    table["is_correct"] = (
        table["true_class"] == table["predicted_class"]
    )
    table["is_uncertain"] = table["confidence"] < 0.6

    correct = table["is_correct"]
    uncertain = table["is_uncertain"]

    # ~ signifie « non » : ~uncertain correspond à confiance >= 0,6.
    table["case_type"] = np.select(
        [
            correct & ~uncertain,
            correct & uncertain,
            ~correct & uncertain,
            ~correct & ~uncertain,
        ],
        list(QUOTAS),
        default="invalid",
    )

    return table


def main():
    print("Python :", sys.version.split()[0])
    print("scikit-learn :", sklearn.__version__)

    table = build_test_table()

    print("\n=== ENSEMBLE DU TEST ===")
    print("Nombre d'étudiants :", len(table))
    print(
        table["case_type"]
        .value_counts()
        .reindex(QUOTAS, fill_value=0)
        .to_string()
    )

    # Les trois cas de mise au point restent distincts des cas finaux.
    debug = pd.read_csv(ROOT / "outputs/debug_instances.csv")
    debug_ids = set(debug["instance_id"])

    if (
        len(debug) != 3
        or len(debug_ids) != 3
        or not debug_ids <= set(table["instance_id"])
    ):
        raise ValueError(
            "Les trois cas de mise au point sont invalides."
        )

    candidates = table.loc[
        ~table["instance_id"].isin(debug_ids)
    ].copy()

    print("\n=== CANDIDATS APRÈS EXCLUSION DES TROIS CAS DEBUG ===")
    print("Cas exclus :", ", ".join(sorted(debug_ids)))
    print("Nombre de candidats :", len(candidates))

    # Examiner les groupes par classe prédite et par classe réelle.
    for label_column in ["predicted_class", "true_class"]:
        print("\nRépartition par", label_column)

        counts = pd.crosstab(
            candidates["case_type"],
            candidates[label_column],
        )

        print(
            counts.reindex(
                index=list(QUOTAS),
                columns=CLASSES,
                fill_value=0,
            ).to_string()
        )

    # Vérifier uniquement les effectifs nécessaires aux quatre quotas.
    available = (
        candidates["case_type"]
        .value_counts()
        .reindex(QUOTAS, fill_value=0)
    )

    check = pd.DataFrame(
        {
            "Disponibles": available,
            "Demandés": pd.Series(QUOTAS),
        }
    )

    check["Effectif suffisant"] = (
        check["Disponibles"] >= check["Demandés"]
    )

    print("\n=== DISPONIBILITÉ POUR LES QUATRE QUOTAS ===")
    print(check.to_string())

    print(
        "\nLes autres contraintes de sélection "
        "restent à vérifier ensemble."
    )
    print(
        "Diagnostic terminé : aucun cas sélectionné, "
        "aucun fichier de sortie modifié."
    )


if __name__ == "__main__":
    main()