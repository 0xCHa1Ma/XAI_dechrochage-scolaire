"""Reconstruit le modèle sous scikit-learn 1.1.3 après vérification d'équivalence."""

import hashlib
import importlib.metadata
import json
import platform
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import sklearn
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score

from src.data_pipeline import X_test, X_train, y_test, y_train

ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dense(values):
    if hasattr(values, "toarray"):
        return values.toarray()
    return np.asarray(values)


def main():
    # Utiliser explicitement l'environnement choisi pour le projet.
    require(
        sklearn.__version__ == "1.1.3",
        "Utiliser .venv-legacy avec scikit-learn 1.1.3.",
    )
    require(
        len(X_train) == 3096 and len(X_test) == 1328,
        "Tailles de partition inattendues.",
    )
    require(
        X_train.index.is_unique and X_test.index.is_unique,
        "Indices source répétés.",
    )
    require(
        not set(X_train.index) & set(X_test.index),
        "Chevauchement entraînement/test.",
    )

    # Charger le modèle existant comme référence de comparaison.
    model_path = ROOT / "outputs/model.joblib"
    previous_hash = sha256(model_path)
    previous = joblib.load(model_path)

    reference = json.loads(
        (ROOT / "outputs/evaluation_results.json")
        .read_text(encoding="utf-8")
    )

    for name, value in reference["meilleurs_parametres"].items():
        require(
            previous.get_params()[name] == value,
            f"Paramètre incohérent : {name}",
        )

    require(
        previous.named_steps["model"].random_state == 42,
        "Graine du modèle inattendue.",
    )
    require(
        np.array_equal(
            previous.feature_names_in_,
            X_train.columns,
        ),
        "Ordre des variables incohérent.",
    )
    require(
        X_train.columns.equals(X_test.columns),
        "Variables train/test différentes.",
    )

    # Refaire l'apprentissage avec les paramètres déjà fixés.
    print("\n=== RECONSTRUCTION ===", flush=True)
    print(
        "Apprentissage sur les 3 096 observations du train uniquement.",
        flush=True,
    )
    print(
        "Paramètres conservés ; aucune nouvelle recherche d'hyperparamètres.",
        flush=True,
    )

    rebuilt = clone(previous)
    rebuilt.fit(X_train, y_train.loc[X_train.index])

    require(
        np.array_equal(previous.classes_, rebuilt.classes_),
        "Ordre des classes différent.",
    )
    require(
        np.array_equal(
            previous.feature_names_in_,
            rebuilt.feature_names_in_,
        ),
        "Variables différentes.",
    )

    # Le test sert uniquement à contrôler l'équivalence.
    old_probabilities = previous.predict_proba(X_test)
    new_probabilities = rebuilt.predict_proba(X_test)

    old_predictions = previous.predict(X_test)
    new_predictions = rebuilt.predict(X_test)

    max_difference = float(
        np.max(np.abs(old_probabilities - new_probabilities))
    )
    changed_predictions = int(
        np.count_nonzero(old_predictions != new_predictions)
    )

    print("Prédictions modifiées :", changed_predictions)
    print(
        "Différence maximale des probabilités :",
        max_difference,
    )

    require(
        np.array_equal(old_probabilities, new_probabilities),
        "Probabilités différentes : modèle non remplacé.",
    )
    require(
        changed_predictions == 0,
        "Prédictions différentes : modèle non remplacé.",
    )
    require(
        np.array_equal(
            old_probabilities.max(axis=1) < 0.6,
            new_probabilities.max(axis=1) < 0.6,
        ),
        "Les catégories d'incertitude ont changé.",
    )

    # Vérifier le prétraitement, sur le train et sur le test.
    old_preprocessor = previous.named_steps["preprocessing"]
    new_preprocessor = rebuilt.named_steps["preprocessing"]

    require(
        np.array_equal(
            old_preprocessor.get_feature_names_out(),
            new_preprocessor.get_feature_names_out(),
        ),
        "Les noms des variables transformées ont changé.",
    )

    for frame in (X_train, X_test):
        require(
            np.array_equal(
                dense(old_preprocessor.transform(frame)),
                dense(new_preprocessor.transform(frame)),
            ),
            "Le prétraitement a changé : modèle non remplacé.",
        )

    # Vérifier les structures et les valeurs des 200 arbres.
    old_trees = previous.named_steps["model"].estimators_
    new_trees = rebuilt.named_steps["model"].estimators_

    require(
        len(old_trees) == len(new_trees) == 200,
        "Nombre d'arbres inattendu.",
    )

    for number, (old_tree, new_tree) in enumerate(
        zip(old_trees, new_trees),
        start=1,
    ):
        old_state = old_tree.tree_.__getstate__()
        new_state = new_tree.tree_.__getstate__()

        require(
            np.array_equal(
                old_state["nodes"],
                new_state["nodes"],
            )
            and np.array_equal(
                old_state["values"],
                new_state["values"],
            ),
            (
                f"Structure ou valeurs différentes dans l'arbre "
                f"{number} : modèle non remplacé."
            ),
        )

    print("Prétraitement identique ; 200 arbres identiques.")

    # Sauvegarder temporairement puis vérifier le rechargement.
    with TemporaryDirectory(
        dir=model_path.parent,
        prefix=".model_rebuild_",
    ) as folder:
        candidate_path = Path(folder) / "model.joblib"
        joblib.dump(rebuilt, candidate_path, compress=3)

        # Tout avertissement au chargement du nouveau fichier est un échec.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            reloaded = joblib.load(candidate_path)

        require(
            np.array_equal(
                reloaded.predict_proba(X_test),
                new_probabilities,
            )
            and np.array_equal(
                reloaded.predict(X_test),
                new_predictions,
            ),
            "Le modèle rechargé diffère du modèle reconstruit.",
        )

        new_hash = sha256(candidate_path)

        report = {
            "operation": "native_refit_same_fixed_pipeline",
            "sklearn_version": sklearn.__version__,
            "python_version": platform.python_version(),
            "package_versions": {
                name: importlib.metadata.version(name)
                for name in [
                    "numpy",
                    "pandas",
                    "scikit-learn",
                    "scipy",
                    "joblib",
                ]
            },
            "forest_parameters": (
                rebuilt.named_steps["model"]
                .get_params(deep=False)
            ),
            "training_indices": X_train.index.tolist(),
            "test_indices": X_test.index.tolist(),
            "feature_names": list(rebuilt.feature_names_in_),
            "classes": list(rebuilt.classes_),
            "hyperparameter_search_repeated": False,
            "cross_validation_repeated": False,
            "verification": {
                "test_cases": len(X_test),
                "probability_values_compared": int(
                    new_probabilities.size
                ),
                "changed_predictions": changed_predictions,
                "max_probability_difference": max_difference,
                "preprocessing_identical": True,
                "identical_trees": len(new_trees),
                "candidate_reload_warnings": 0,
                "round_trip_identical": True,
            },
            "accuracy_test": float(
                accuracy_score(
                    y_test.loc[X_test.index],
                    new_predictions,
                )
            ),
            "f1_macro_test": float(
                f1_score(
                    y_test.loc[X_test.index],
                    new_predictions,
                    average="macro",
                )
            ),
            "previous_model_sha256": previous_hash,
            "new_model_sha256": new_hash,
            "input_sha256": {
                name: sha256(ROOT / name)
                for name in [
                    "data/data.csv",
                    "src/data_pipeline.py",
                    "src/rebuild_model_v6.py",
                    "outputs/evaluation_results.json",
                ]
            },
        }

        report_path = Path(folder) / "model_rebuild_v6.json"
        report_path.write_text(
            json.dumps(
                report,
                ensure_ascii=False,
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )

        require(
            sha256(model_path) == previous_hash,
            "Le modèle courant a changé pendant le contrôle.",
        )

        # Installer uniquement après réussite des vérifications.
        candidate_path.replace(model_path)
        report_path.replace(
            ROOT / "outputs/model_rebuild_v6.json"
        )

        require(
            sha256(model_path) == new_hash,
            "Empreinte du modèle installé incorrecte.",
        )

    print("\n=== RECONSTRUCTION VALIDÉE ===")
    print("1 328 prédictions et 3 984 probabilités identiques.")
    print("Rechargement du nouveau fichier : aucun avertissement.")
    print(
        "outputs/model.joblib : modèle reconstruit "
        "sous scikit-learn 1.1.3."
    )
    print(
        "outputs/model_rebuild_v6.json : "
        "vérifications et provenance enregistrées."
    )
    print(
        "Relancer maintenant src.select_instances_v6 "
        "pour actualiser l'audit de sélection."
    )


if __name__ == "__main__":
    main()