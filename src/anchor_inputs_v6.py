"""Préparer et vérifier les entrées d'Anchors avant de calculer des règles."""

import hashlib
import json
from importlib.metadata import version
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd

from src.data_pipeline import (
    X_train,
    X_test,
    categorical_columns,
    binary_columns,
    ordinal_columns,
)
from src.present_instances_v6 import (
    read_instances,
    decode_instances,
)


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"

CATEGORICAL_COLUMNS = (
    categorical_columns
    + binary_columns
    + ordinal_columns
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class AnchorInputAdapter:
    """Traduire les indices d'Anchors vers les codes bruts du modèle."""

    def __init__(self, model, reference, queries):
        self.model = model
        self.columns = list(model.feature_names_in_)

        if (
            len(self.columns) != 30
            or set(reference.columns) != set(self.columns)
        ):
            raise ValueError(
                "Variables de référence incompatibles avec le modèle."
            )

        self.train_raw = reference.loc[:, self.columns].copy()
        self.query_raw = queries.loc[:, self.columns].copy()

        self.category_values = {}
        self.categorical_names = {}
        self.novel_categories = []

        dictionary = pd.read_csv(
            ROOT / "data/data_dictionary.csv"
        )
        dictionary["nom"] = dictionary["nom"].str.strip()

        if not dictionary["nom"].is_unique:
            raise ValueError(
                "Variables dupliquées dans le dictionnaire."
            )

        # Vérifier que les catégories des cas sont documentées.
        readable, _ = decode_instances(
            queries,
            dictionary.set_index("nom"),
        )

        for column in self.columns:
            if column not in CATEGORICAL_COLUMNS:
                continue

            observed = set(self.train_raw[column].tolist())
            requested = set(self.query_raw[column].tolist())

            for value in sorted(requested - observed):
                mask = queries[column] == value

                self.novel_categories.append(
                    {
                        "variable": column,
                        "value": float(value),
                        "decoded_value": str(
                            readable.loc[mask, column].iloc[0]
                        ),
                        "training_count": 0,
                        "instance_ids": queries.loc[
                            mask, "instance_id"
                        ].tolist(),
                    }
                )

            # Étendre le vocabulaire sans ajouter de ligne au train.
            values = np.asarray(
                sorted(observed | requested),
                dtype=float,
            )

            if (
                not np.isfinite(values).all()
                or not np.array_equal(values, np.rint(values))
            ):
                raise ValueError(
                    f"Codes catégoriels invalides : {column}"
                )

            self.category_values[column] = values

            self.categorical_names[
                self.columns.index(column)
            ] = [str(int(value)) for value in values]

        self.train_encoded = self.encode(self.train_raw)
        self.query_encoded = self.encode(self.query_raw)

    def encode(self, frame):
        """Passer des codes bruts aux indices attendus par Anchors."""

        encoded = frame.loc[:, self.columns].copy()

        for column, values in self.category_values.items():
            lookup = {
                value: index
                for index, value in enumerate(values)
            }
            encoded[column] = encoded[column].map(lookup)

        result = encoded.to_numpy(dtype=float)

        if not np.isfinite(result).all():
            raise ValueError(
                "Valeur absente du vocabulaire ou donnée non finie."
            )

        return result

    def decode(self, values):
        """Restaurer les valeurs brutes avant d'interroger le modèle."""

        values = np.asarray(values, dtype=float)

        if values.ndim == 1:
            values = values.reshape(1, -1)

        if (
            values.ndim != 2
            or values.shape[1] != len(self.columns)
        ):
            raise ValueError(
                "Dimensions d'entrée incorrectes pour Anchors."
            )

        if not np.isfinite(values).all():
            raise ValueError("Valeurs Anchors non finies.")

        decoded = pd.DataFrame(
            values.copy(),
            columns=self.columns,
        )

        for column, categories in self.category_values.items():
            indices = decoded[column].to_numpy()
            rounded = np.rint(indices)

            if (
                not np.allclose(
                    indices,
                    rounded,
                    atol=1e-10,
                    rtol=0,
                )
                or (rounded < 0).any()
                or (rounded >= len(categories)).any()
            ):
                raise ValueError(
                    f"Indice de catégorie invalide : {column}"
                )

            decoded[column] = categories[
                rounded.astype(int)
            ]

        return decoded

    def predict(self, values):
        return self.model.predict(self.decode(values))

    def predict_proba(self, values):
        return self.model.predict_proba(self.decode(values))


def load_inputs():
    """Charger les entrées vérifiées et construire l'adaptateur."""

    if version("scikit-learn") != "1.1.3":
        raise RuntimeError(
            "Utiliser .venv-legacy avec scikit-learn 1.1.3."
        )

    audit = json.loads(
        (OUT / "selection_audit_v6.json").read_text(
            encoding="utf-8"
        )
    )

    for relative, expected in audit["sha256"].items():
        if sha256(ROOT / relative) != expected:
            raise ValueError(
                f"Fichier modifié depuis l'audit : {relative}"
            )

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
            "Les ensembles final et debug se chevauchent."
        )

    cases = pd.concat(
        [final, debug],
        ignore_index=True,
    )

    test_ids = {
        f"test_{int(index):04d}": index
        for index in X_test.index
    }

    if (
        len(X_train) != 3096
        or set(X_train.index) & set(X_test.index)
        or not set(cases["instance_id"]).issubset(test_ids)
    ):
        raise ValueError(
            "Référence train ou appartenance au test incorrecte."
        )

    expected = X_test.loc[
        [test_ids[item] for item in cases["instance_id"]]
    ]

    if not np.allclose(
        cases[X_test.columns].to_numpy(dtype=float),
        expected.to_numpy(dtype=float),
        rtol=0,
        atol=1e-12,
    ):
        raise ValueError(
            "Les valeurs des cas diffèrent de celles du test."
        )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = joblib.load(OUT / "model.joblib")

    adapter = AnchorInputAdapter(
        model,
        X_train,
        cases,
    )

    return adapter, cases, audit


def main():
    import alibi
    from alibi.explainers import AnchorTabular

    if alibi.__version__ != "0.9.6":
        raise RuntimeError(
            "Cette étape utilise Alibi 0.9.6."
        )

    adapter, cases, selection_audit = load_inputs()

    checks = {}

    for label, raw, encoded in [
        (
            "train",
            adapter.train_raw,
            adapter.train_encoded,
        ),
        (
            "cas",
            adapter.query_raw,
            adapter.query_encoded,
        ),
    ]:
        decoded = adapter.decode(encoded)

        if not np.array_equal(
            raw.to_numpy(dtype=float),
            decoded.to_numpy(),
        ):
            raise ValueError(
                f"L'aller-retour modifie les valeurs : {label}"
            )

        original_predictions = adapter.model.predict(raw)
        encoded_predictions = adapter.predict(encoded)

        difference = float(
            np.abs(
                adapter.model.predict_proba(raw)
                - adapter.predict_proba(encoded)
            ).max()
        )

        if (
            not np.array_equal(
                original_predictions,
                encoded_predictions,
            )
            or difference > 1e-12
        ):
            raise ValueError(
                f"L'encodage modifie les prédictions : {label}"
            )

        checks[label] = {
            "rows": len(raw),
            "predictions_changed": 0,
            "max_probability_difference": difference,
        }

        print(
            f"{label} : {len(raw)} lignes ; "
            "valeurs conservées ; "
            "0 prédiction modifiée ; "
            f"écart {difference:.3e}"
        )

    classes = [
        str(class_name)
        for class_name in adapter.model.classes_
    ]

    saved = cases[
        [f"probability_{class_name}" for class_name in classes]
    ].to_numpy()

    if not np.allclose(
        adapter.predict_proba(adapter.query_encoded),
        saved,
        rtol=0,
        atol=1e-10,
    ):
        raise ValueError(
            "Probabilités différentes de la sélection sauvegardée."
        )

    # Vérifier le rejet d'indices catégoriels invalides.
    first_category = next(iter(adapter.categorical_names))

    invalid_values = [
        0.5,
        -1.0,
        float(
            len(adapter.categorical_names[first_category])
        ),
        np.nan,
    ]

    for invalid in invalid_values:
        sample = adapter.query_encoded[:1].copy()
        sample[0, first_category] = invalid

        try:
            adapter.decode(sample)
        except ValueError:
            continue

        raise ValueError(
            "Un indice catégoriel invalide a été accepté."
        )

    # Préparer uniquement la référence d'Anchors.
    reference_snapshot = adapter.train_encoded.copy()

    explainer = AnchorTabular(
        adapter.predict,
        feature_names=adapter.columns,
        categorical_names=adapter.categorical_names,
        dtype=np.float64,
        seed=42,
    )

    explainer.fit(
        adapter.train_encoded.copy(),
        disc_perc=(25, 50, 75),
    )

    if not np.array_equal(
        explainer.samplers[0].train_data,
        reference_snapshot,
    ):
        raise ValueError(
            "La référence d'Anchors a été modifiée."
        )

    print(
        f"Alibi {alibi.__version__} : référence initialisée "
        "sur les 3 096 lignes du train."
    )

    print(
        "18 variables codées ; 12 variables numériques ; "
        "indices invalides rejetés."
    )

    for item in adapter.novel_categories:
        print(
            "Catégorie absente du train : "
            f"{item['instance_ids']} — "
            f"{item['variable']} = {item['value']:g}"
        )

    hashes = selection_audit["sha256"].copy()

    for relative in [
        "src/anchor_inputs_v6.py",
        "src/present_instances_v6.py",
        "data/data_dictionary.csv",
    ]:
        hashes[relative] = sha256(ROOT / relative)

    report = {
        "stage": "anchor_inputs_validated_no_rules_computed",
        "sha256": hashes,
        "versions": {
            name: version(name)
            for name in [
                "numpy",
                "pandas",
                "scikit-learn",
                "alibi",
            ]
        },
        "checks": checks,
        "reference_size": len(adapter.train_encoded),
        "categorical_features": list(adapter.category_values),
        "disc_perc": [25, 50, 75],
        "novel_categories": adapter.novel_categories,
        "note": (
            "Vocabulaire étendu aux codes documentés des cas ; "
            "aucune ligne de test ajoutée à la référence."
        ),
    }

    (OUT / "anchor_inputs_audit_v6.json").write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        "Entrées Anchors validées. "
        "Aucune règle calculée à cette étape."
    )

    print(
        "Écrit : outputs/anchor_inputs_audit_v6.json"
    )


if __name__ == "__main__":
    main()