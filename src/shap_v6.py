"""SHAP vérifié pour les 15 cas finaux et les 3 cas de mise au point."""

import hashlib
import json
from importlib.metadata import version
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.present_instances_v6 import decode_instances, read_instances


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"

TOLERANCE = 1e-6


def sha256(path):
    """Calculer l'empreinte d'un fichier."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scalar(value):
    """Convertir les scalaires NumPy pour la sérialisation JSON."""
    return value.item() if isinstance(value, np.generic) else value


def feature_mapping(preprocessor, columns):
    """Associer chaque colonne transformée à sa variable d'origine."""

    mapping = []

    for name, transformer, names in preprocessor.transformers_:
        if isinstance(transformer, str) and transformer == "drop":
            continue

        names = list(names)

        if isinstance(transformer, OneHotEncoder):
            parameters = transformer.get_params()

            if any(
                parameters[parameter] is not None
                for parameter in [
                    "drop",
                    "min_frequency",
                    "max_categories",
                ]
            ):
                raise ValueError(
                    "Encodage différent : adapter explicitement "
                    "le regroupement."
                )

            block = [
                column
                for column, categories in zip(
                    names,
                    transformer.categories_,
                )
                for _ in categories
            ]

        elif isinstance(transformer, StandardScaler) or (
            isinstance(transformer, str)
            and transformer == "passthrough"
        ):
            block = names

        else:
            raise ValueError(
                f"Transformation non prise en charge : {name}"
            )

        span = preprocessor.output_indices_[name]

        if (
            span.start != len(mapping)
            or span.stop - span.start != len(block)
        ):
            raise ValueError(
                f"Correspondance des colonnes incorrecte : {name}"
            )

        mapping.extend(block)

    if (
        len(mapping) != len(preprocessor.get_feature_names_out())
        or set(mapping) != set(columns)
    ):
        raise ValueError(
            "Correspondance entre variables originales "
            "et transformées invalide."
        )

    return mapping


def explain(model, cases, readable):
    """Calculer et contrôler les explications des classes prédites."""

    columns = list(model.feature_names_in_)
    classes = [str(label) for label in model.classes_]

    if (
        len(columns) != 30
        or set(classes) != {"Dropout", "Enrolled", "Graduate"}
    ):
        raise ValueError(
            "Variables ou classes du modèle inattendues."
        )

    x = cases.loc[:, columns]

    preprocessing = model.named_steps["preprocessing"]
    forest = model.named_steps["model"]

    if list(forest.classes_) != classes:
        raise ValueError(
            "Ordre des classes incohérent dans le pipeline."
        )

    probabilities = model.predict_proba(x)
    predictions = model.predict(x)

    saved = cases[
        [f"probability_{label}" for label in classes]
    ].to_numpy()

    if not np.allclose(
        probabilities,
        saved,
        atol=1e-10,
        rtol=0,
    ):
        raise ValueError(
            "Les probabilités sauvegardées ne correspondent "
            "plus au modèle."
        )

    if not np.array_equal(
        predictions,
        cases["predicted_class"].to_numpy(),
    ):
        raise ValueError(
            "Les classes sauvegardées ne correspondent "
            "plus au modèle."
        )

    transformed = preprocessing.transform(x)

    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    transformed = np.asarray(transformed, dtype=float)

    mapping = feature_mapping(preprocessing, columns)

    if transformed.shape != (len(cases), len(mapping)):
        raise ValueError(
            "Dimensions des données transformées incorrectes."
        )

    explainer = shap.TreeExplainer(
        forest,
        feature_perturbation="tree_path_dependent",
        model_output="raw",
    )

    values = explainer.shap_values(
        transformed,
        check_additivity=True,
    )

    if isinstance(values, list):
        values = np.stack(values, axis=-1)
    else:
        values = np.asarray(values)

    baseline = np.asarray(
        explainer.expected_value,
        dtype=float,
    )

    if (
        values.shape
        != (len(cases), len(mapping), len(classes))
        or baseline.shape != (len(classes),)
    ):
        raise ValueError(
            "Dimensions SHAP multiclasse inattendues."
        )

    if (
        not np.isfinite(values).all()
        or not np.isfinite(baseline).all()
    ):
        raise ValueError(
            "SHAP contient des valeurs non finies."
        )

    # Vérification pour chaque cas et chacune des trois classes.
    errors = np.abs(
        baseline + values.sum(axis=1) - probabilities
    )

    if float(errors.max()) > TOLERANCE:
        raise ValueError(
            "SHAP ne reconstruit pas les probabilités "
            "des trois classes."
        )

    encoder = preprocessing.named_transformers_["categorical"]

    category_columns = next(
        names
        for name, _, names in preprocessing.transformers_
        if name == "categorical"
    )

    known_categories = dict(
        zip(category_columns, encoder.categories_)
    )

    records = []

    for pos, (_, row) in enumerate(cases.iterrows()):
        label = str(predictions[pos])
        class_index = classes.index(label)

        # Regrouper les contributions encodées par variable originale.
        grouped = {column: 0.0 for column in columns}

        for column, contribution in zip(
            mapping,
            values[pos, :, class_index],
        ):
            grouped[column] += float(contribution)

        # Classer seulement après ce regroupement.
        ranked = sorted(
            columns,
            key=lambda column: (
                -abs(grouped[column]),
                column,
            ),
        )

        top7 = []

        for column in ranked[:7]:
            contribution = grouped[column]

            if contribution > 0:
                direction = "augmente"
            elif contribution < 0:
                direction = "diminue"
            else:
                direction = "neutre"

            top7.append(
                {
                    "variable": column,
                    "original_value": scalar(row[column]),
                    "readable_value": scalar(
                        readable.iloc[pos][column]
                    ),
                    "contribution": contribution,
                    "direction": direction,
                }
            )

        other = float(
            sum(grouped[column] for column in ranked[7:])
        )

        reconstructed = float(
            baseline[class_index]
            + sum(item["contribution"] for item in top7)
            + other
        )

        error = abs(
            reconstructed
            - float(probabilities[pos, class_index])
        )

        if error > TOLERANCE:
            raise ValueError(
                "Base + top 7 + autres ne reconstitue "
                "pas la probabilité."
            )

        # Documenter les catégories absentes lors de l'entraînement.
        unseen = []

        for column, categories in known_categories.items():
            if row[column] not in categories:
                unseen.append(
                    {
                        "variable": column,
                        "original_value": scalar(row[column]),
                        "readable_value": scalar(
                            readable.iloc[pos][column]
                        ),
                        "note": (
                            "Catégorie absente du train ; "
                            "bloc one-hot entièrement nul."
                        ),
                    }
                )

        records.append(
            {
                "instance_id": str(row["instance_id"]),
                "true_class": str(row["true_class"]),
                "predicted_class": label,
                "probabilities": {
                    class_name: float(probabilities[pos, index])
                    for index, class_name in enumerate(classes)
                },
                "shap": {
                    "status": "ok",
                    "class_explained": label,
                    "base_value": float(baseline[class_index]),
                    "predicted_probability": float(
                        probabilities[pos, class_index]
                    ),
                    "top7": top7,
                    "other_contribution_sum": other,
                    "all_original_contributions": grouped,
                    "reconstructed_probability": reconstructed,
                    "additivity_error": error,
                    "unseen_categories": unseen,
                },
            }
        )

    return records, len(mapping), float(errors.max())


def main():
    versions = {
        name: version(name)
        for name in [
            "numpy",
            "pandas",
            "scikit-learn",
            "scipy",
            "joblib",
            "shap",
        ]
    }

    if (
        versions["scikit-learn"] != "1.1.3"
        or versions["shap"] != "0.46.0"
    ):
        raise RuntimeError(
            "Utiliser .venv-legacy : "
            "scikit-learn 1.1.3 et SHAP 0.46.0."
        )

    audit = json.loads(
        (OUT / "selection_audit_v6.json").read_text(
            encoding="utf-8"
        )
    )

    hashes = audit["sha256"].copy()

    # Vérifier que les fichiers audités sont toujours les mêmes.
    for relative, expected in hashes.items():
        if sha256(ROOT / relative) != expected:
            raise ValueError(
                "Fichier modifié depuis l'audit de sélection : "
                f"{relative}"
            )

    for relative in [
        "data/data_dictionary.csv",
        "src/shap_v6.py",
        "src/present_instances_v6.py",
        "outputs/selection_audit_v6.json",
    ]:
        hashes[relative] = sha256(ROOT / relative)

    final = read_instances(
        OUT / "selected_instances.csv",
        15,
    )

    debug = read_instances(
        OUT / "debug_instances.csv",
        3,
    )

    if set(final["instance_id"]) & set(debug["instance_id"]):
        raise ValueError(
            "Chevauchement entre cas finaux "
            "et cas de mise au point."
        )

    cases = pd.concat(
        [final, debug],
        ignore_index=True,
    )

    dictionary = pd.read_csv(
        ROOT / "data/data_dictionary.csv"
    )

    dictionary["nom"] = dictionary["nom"].str.strip()

    if not dictionary["nom"].is_unique:
        raise ValueError(
            "Variables dupliquées dans le dictionnaire."
        )

    readable, _ = decode_instances(
        cases,
        dictionary.set_index("nom"),
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = joblib.load(OUT / "model.joblib")

    print(
        "Calcul SHAP : 15 cas finaux "
        "et 3 cas de mise au point...",
        flush=True,
    )

    records, transformed_count, max_error = explain(
        model,
        cases,
        readable,
    )

    provenance = {
        "sha256": hashes,
        "versions": versions,
        "feature_perturbation": "tree_path_dependent",
        "model_output": "raw",
        "output_scale": (
            "probabilité de classe pour ce RandomForestClassifier"
        ),
        "grouping": (
            "Somme des contributions encodées "
            "par variable originale avant classement."
        ),
        "interpretation": (
            "Décomposition additive du modèle ; "
            "aucune interprétation causale."
        ),
    }

    run_id = hashlib.sha256(
        json.dumps(
            provenance,
            sort_keys=True,
        ).encode()
    ).hexdigest()

    payloads = {}

    for filename, subset in [
        ("shap_v6.jsonl", records[:15]),
        ("debug_shap_v6.jsonl", records[15:]),
    ]:
        for record in subset:
            record["run_id"] = run_id

        payloads[filename] = "".join(
            json.dumps(
                record,
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
            for record in subset
        )

    report = {
        "run_id": run_id,
        **provenance,
        "n_final": 15,
        "n_debug": 3,
        "n_original_features": 30,
        "n_transformed_features": transformed_count,
        "max_all_class_additivity_error": max_error,
        "outputs_sha256": {
            name: hashlib.sha256(
                text.encode("utf-8")
            ).hexdigest()
            for name, text in payloads.items()
        },
    }

    # Écrire les sorties après validation des 18 cas.
    for name, text in payloads.items():
        (OUT / name).write_text(
            text,
            encoding="utf-8",
        )

    (OUT / "shap_audit_v6.json").write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )

    summary = pd.DataFrame(
        [
            {
                "instance_id": record["instance_id"],
                "classe_expliquee": record["predicted_class"],
                "probabilite": record["shap"][
                    "predicted_probability"
                ],
                "erreur_additivite": record["shap"][
                    "additivity_error"
                ],
                "categories_inconnues": len(
                    record["shap"]["unseen_categories"]
                ),
            }
            for record in records[:15]
        ]
    )

    print("\n=== SHAP FINAL ===")
    print(summary.to_string(index=False))

    print(
        f"\n{transformed_count} colonnes transformées "
        "regroupées en 30 variables."
    )

    print(
        "Erreur maximale d'additivité, "
        f"18 cas et 3 classes : {max_error:.3e}"
    )

    print(
        "7 variables distinctes + somme des 23 autres "
        "pour chaque cas."
    )

    print(
        "Écrits : outputs/shap_v6.jsonl, "
        "outputs/debug_shap_v6.jsonl, "
        "outputs/shap_audit_v6.json"
    )


if __name__ == "__main__":
    main()