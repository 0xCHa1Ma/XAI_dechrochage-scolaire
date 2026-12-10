"""Vérifier les entrées de DiCE et un scénario financier explicite.

Aucune génération DiCE à cette étape. L'énumération des configurations
autorisées est un audit de faisabilité, pas un résultat produit par DiCE.
"""

import hashlib
import itertools
import json
from importlib.metadata import version

import dice_ml
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.pipeline import Pipeline

from src.anchor_inputs_v6 import (
    ROOT, OUT, CATEGORICAL_COLUMNS, load_inputs, sha256,
)

CLASSES = ("Dropout", "Enrolled", "Graduate")
FEE = "Tuition fees up to date"
DEBT = "Debtor"
FINANCIAL_FEATURES = (FEE, DEBT)

POLICY = {
    "version": "v6_financial_conditional",
    "prediction_time": "Après le premier semestre.",
    "scope": "Contraste financier hypothétique ; les 28 autres variables sont fixes.",
    "conditional_actionable_features": list(FINANCIAL_FEATURES),
    "towards_Graduate": {FEE: "0 vers 1", DEBT: "1 vers 0"},
    "towards_Dropout": {FEE: "1 vers 0", DEBT: "0 vers 1"},
    "assumptions": [
        "Régler les frais ou une dette nécessite des ressources, une aide ou un accord administratif.",
        "La disponibilité individuelle de ces moyens n'est pas établie par le jeu de données.",
        "Frais à jour et absence de dette sont deux indicateurs distincts.",
        "Les résultats du semestre terminé et les informations historiques restent fixes.",
        "Bourse, filière, horaires et logement restent fixes : leurs conditions de modification ne sont pas documentées.",
        "La cible Dropout imposée pour une prédiction Graduate est un contraste défavorable, pas un conseil.",
        "Un changement de prédiction ne démontre pas un effet causal sur la réussite réelle.",
        "Une absence de solution concerne uniquement ce scénario financier restreint.",
    ],
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def numeric_frame(data, columns):
    """Restaurer les codes numériques sans arrondir les autres valeurs."""
    require(isinstance(data, pd.DataFrame), "Un DataFrame brut est requis.")
    require(
        data.columns.is_unique and set(data.columns) == set(columns),
        "Colonnes absentes, supplémentaires ou dupliquées.",
    )

    frame = data.loc[:, list(columns)].apply(pd.to_numeric, errors="raise")
    require(
        np.isfinite(frame.to_numpy(dtype=float)).all(),
        "Valeur non finie.",
    )

    for column in CATEGORICAL_COLUMNS:
        values = frame[column].to_numpy(dtype=float)
        require(
            np.array_equal(values, np.rint(values)),
            f"Code catégoriel non entier : {column}",
        )
        frame[column] = values.astype(np.int64)

    for column in FINANCIAL_FEATURES:
        require(
            frame[column].isin([0, 1]).all(),
            f"Code financier non binaire : {column}",
        )

    return frame


def dice_frame(data, columns):
    frame = numeric_frame(data, columns)
    for column in CATEGORICAL_COLUMNS:
        frame[column] = frame[column].map(lambda value: str(int(value)))
    return frame


class FrozenIntegerClassifier(ClassifierMixin, BaseEstimator):
    """Adapter les étiquettes du modèle entraîné, sans le réentraîner."""

    def __init__(self, fitted_model, columns):
        self.fitted_model = fitted_model
        self.columns = columns
        self.classes_ = np.arange(3, dtype=int)
        self.feature_names_in_ = np.asarray(columns, dtype=object)
        self.n_features_in_ = len(columns)

    def fit(self, X, y=None):
        raise RuntimeError(
            "Cet adaptateur utilise un modèle déjà entraîné."
        )

    def predict(self, data):
        labels = self.fitted_model.predict(
            numeric_frame(data, self.columns)
        )
        return np.asarray(
            [CLASSES.index(str(label)) for label in labels],
            dtype=int,
        )

    def predict_proba(self, data):
        probabilities = np.asarray(
            self.fitted_model.predict_proba(
                numeric_frame(data, self.columns)
            ),
            dtype=float,
        )

        order = [
            list(self.fitted_model.classes_).index(label)
            for label in CLASSES
        ]
        probabilities = probabilities[:, order]

        require(
            probabilities.shape == (len(data), 3),
            "Dimensions des probabilités incorrectes.",
        )
        require(
            np.isfinite(probabilities).all()
            and (probabilities >= 0).all()
            and (probabilities <= 1).all(),
            "Probabilités invalides.",
        )
        require(
            np.allclose(
                probabilities.sum(axis=1),
                1.0,
                atol=1e-12,
                rtol=0,
            ),
            "Les probabilités ne somment pas à 1.",
        )

        return probabilities


def make_dice_data(train, cases, columns):
    """Métadonnées explicites ; aucun ajout de ligne de test au train."""
    features, types = {}, {}

    for column in columns:
        if column in CATEGORICAL_COLUMNS:
            observed = set(train[column].tolist())
            requested = set(cases[column].tolist())
            features[column] = [
                str(int(value))
                for value in sorted(observed | requested)
            ]
        else:
            features[column] = [
                float(train[column].min()),
                float(train[column].max()),
            ]
            types[column] = (
                "int"
                if pd.api.types.is_integer_dtype(train[column])
                else ["float", 17]
            )

    data = dice_ml.Data(
        features=features,
        outcome_name="Target",
        type_and_precision=types,
    )

    require(
        data.feature_names == list(columns),
        "Ordre des variables DiCE incorrect.",
    )
    require(
        set(data.categorical_feature_names) == set(CATEGORICAL_COLUMNS),
        "Types catégoriels incorrects dans DiCE.",
    )

    return data, features, types


def permitted_values(row, target):
    require(
        row[FEE] in (0, 1) and row[DEBT] in (0, 1),
        "Indicateurs non binaires.",
    )

    fee, debt = int(row[FEE]), int(row[DEBT])

    # Valeur initiale en premier pour les deux variables :
    # cet ordre est volontaire.
    if target == "Graduate":
        return {
            FEE: [0, 1] if fee == 0 else [1],
            DEBT: [1, 0] if debt == 1 else [0],
        }

    if target == "Dropout":
        return {
            FEE: [1, 0] if fee == 1 else [0],
            DEBT: [0, 1] if debt == 0 else [1],
        }

    raise ValueError("Classe cible inattendue.")


def enumerate_domain(integer_pipeline, row, columns, target, permitted):
    """Évaluer toutes les configurations autorisées, au maximum quatre."""
    query = numeric_frame(
        row.loc[list(columns)].to_frame().T,
        columns,
    )

    frames, values = [], []

    for fee, debt in itertools.product(permitted[FEE], permitted[DEBT]):
        candidate = query.copy()
        candidate[FEE] = fee
        candidate[DEBT] = debt
        frames.append(candidate)
        values.append({FEE: fee, DEBT: debt})

    candidates = pd.concat(frames, ignore_index=True)
    fixed = [
        column
        for column in columns
        if column not in FINANCIAL_FEATURES
    ]

    require(
        np.array_equal(
            candidates[fixed].to_numpy(dtype=float),
            np.repeat(
                query[fixed].to_numpy(dtype=float),
                len(candidates),
                axis=0,
            ),
        ),
        "Une variable fixe a été modifiée pendant l'audit.",
    )

    labels = integer_pipeline.predict(candidates)
    probabilities = integer_pipeline.predict_proba(candidates)

    require(
        np.array_equal(labels, probabilities.argmax(axis=1)),
        "Étiquettes et probabilités incohérentes pendant l'audit.",
    )

    configurations = []

    for state, label, probability in zip(values, labels, probabilities):
        changed = [
            feature
            for feature in FINANCIAL_FEATURES
            if state[feature] != row[feature]
        ]

        configurations.append({
            "values": state,
            "changed_features": changed,
            "prediction": CLASSES[int(label)],
            "probabilities": dict(
                zip(CLASSES, map(float, probability))
            ),
            "reaches_target": bool(
                int(label) == CLASSES.index(target)
            ),
        })

    reachable = [
        item
        for item in configurations
        if item["reaches_target"]
    ]

    return {
        "exhaustive_in_declared_domain": True,
        "configurations_checked": len(configurations),
        "target_reachable": bool(reachable),
        "minimum_changed_features_if_reachable": (
            min(len(item["changed_features"]) for item in reachable)
            if reachable
            else None
        ),
        "configurations": configurations,
    }


def main():
    require(
        version("dice-ml") == "0.11",
        "Utiliser dice-ml 0.11 dans .venv-legacy.",
    )

    adapter, cases, selection_audit = load_inputs()
    model = adapter.model
    columns = adapter.columns
    train = adapter.train_raw

    require(
        isinstance(model, Pipeline)
        and set(model.classes_) == set(CLASSES),
        "Pipeline ou classes du modèle incorrects.",
    )

    hashes = selection_audit["sha256"].copy()

    for relative in [
        "src/dice_inputs_v6.py",
        "src/anchor_inputs_v6.py",
        "src/present_instances_v6.py",
        "data/data_dictionary.csv",
        "outputs/domain_theory.csv",
        "outputs/selection_audit_v6.json",
    ]:
        hashes[relative] = sha256(ROOT / relative)

    policy_hash = hashlib.sha256(
        json.dumps(POLICY, sort_keys=True).encode()
    ).hexdigest()

    train_snapshot = train.copy(deep=True)
    cases_snapshot = cases.copy(deep=True)

    integer_pipeline = Pipeline([
        (
            "frozen_classifier",
            FrozenIntegerClassifier(model, tuple(columns)),
        )
    ])

    data, metadata, numerical_types = make_dice_data(
        train, cases, columns
    )

    dice_model = dice_ml.Model(
        model=integer_pipeline,
        backend="sklearn",
        model_type="classifier",
    )

    explainer = dice_ml.Dice(data, dice_model, method="random")

    original_order = [
        list(model.classes_).index(label)
        for label in CLASSES
    ]

    checks = {}

    print("Étiquettes : 0 = Dropout ; 1 = Enrolled ; 2 = Graduate.")

    for name, raw in [
        ("train", train),
        ("cas", cases.loc[:, columns]),
    ]:
        formatted = data.prepare_query_instance(
            dice_frame(raw, columns)
        )

        require(
            np.array_equal(
                numeric_frame(formatted, columns).to_numpy(dtype=float),
                raw.to_numpy(dtype=float),
            ),
            "Le passage par DiCE modifie les valeurs.",
        )

        original_labels = np.asarray(
            model.predict(raw), dtype=str
        )
        integer_labels = integer_pipeline.predict(formatted)

        original_probabilities = model.predict_proba(raw)[
            :, original_order
        ]
        adapted_probabilities = dice_model.get_output(formatted)

        difference = float(
            np.abs(
                original_probabilities - adapted_probabilities
            ).max()
        )

        require(
            np.array_equal(
                np.asarray(CLASSES)[integer_labels],
                original_labels,
            ),
            "L'adaptateur change les classes prédites.",
        )

        require(
            np.array_equal(
                integer_labels,
                adapted_probabilities.argmax(axis=1),
            )
            and difference <= 1e-12,
            "L'adaptateur change les probabilités.",
        )

        if name == "cas":
            require(
                np.array_equal(
                    original_labels,
                    cases["predicted_class"].to_numpy(),
                ),
                "Les prédictions sauvegardées ne correspondent plus au modèle.",
            )

            saved = cases[
                [f"probability_{label}" for label in CLASSES]
            ].to_numpy()

            require(
                np.allclose(
                    saved,
                    original_probabilities,
                    atol=1e-10,
                    rtol=0,
                ),
                "Les probabilités sauvegardées ne correspondent plus au modèle.",
            )

        checks[name] = {
            "rows": len(raw),
            "predictions_changed": 0,
            "max_probability_difference": difference,
            "raw_values_preserved": True,
        }

        print(
            f"{name} : {len(raw)} lignes ; valeurs conservées ; "
            f"0 prédiction modifiée ; écart {difference:.3e}"
        )

    records, summary = [], []

    for position, (_, row) in enumerate(cases.iterrows()):
        identifier = str(row["instance_id"])
        campaign = "final" if position < 15 else "debug"

        target = (
            "Dropout"
            if row["predicted_class"] == "Graduate"
            else "Graduate"
        )

        permitted = permitted_values(row, target)

        variable = [
            feature
            for feature in FINANCIAL_FEATURES
            if len(permitted[feature]) > 1
        ]

        query = dice_frame(
            row.loc[columns].to_frame().T,
            columns,
        )

        string_ranges = {
            feature: [str(value) for value in values]
            for feature, values in permitted.items()
        }

        explainer.setup(
            variable,
            string_ranges,
            query,
            feature_weights=None,
        )

        domain = enumerate_domain(
            integer_pipeline,
            row,
            columns,
            target,
            permitted,
        )

        records.append({
            "instance_id": identifier,
            "campaign": campaign,
            "original_prediction": str(row["predicted_class"]),
            "target_class": target,
            "target_code": CLASSES.index(target),
            "features_to_vary": variable,
            "permitted_values": permitted,
            "features_held_fixed": [
                column
                for column in columns
                if column not in variable
            ],
            "finite_domain_audit": domain,
        })

        summary.append({
            "instance_id": identifier,
            "campagne": campaign,
            "cible": target,
            "configurations": domain["configurations_checked"],
            "cible_atteignable": (
                "oui" if domain["target_reachable"] else "non"
            ),
        })

    require(
        train.equals(train_snapshot)
        and cases.equals(cases_snapshot),
        "Les données ont été modifiées.",
    )

    for relative, expected in hashes.items():
        require(
            sha256(ROOT / relative) == expected,
            f"Fichier modifié pendant l'audit : {relative}",
        )

    provenance = {
        "sha256": hashes,
        "policy_sha256": policy_hash,
        "versions": {
            name: version(name)
            for name in [
                "numpy",
                "pandas",
                "scikit-learn",
                "joblib",
                "dice-ml",
            ]
        },
    }

    run_id = hashlib.sha256(
        json.dumps(provenance, sort_keys=True).encode()
    ).hexdigest()

    report = {
        "stage": "dice_inputs_and_financial_domain_audited_no_dice_generation",
        **provenance,
        "run_id": run_id,
        "policy": POLICY,
        "checks": checks,
        "class_encoding": dict(zip(CLASSES, range(3))),
        "reference_size": len(train),
        "metadata_features": metadata,
        "numerical_types": numerical_types,
        "novel_categories": adapter.novel_categories,
        "cases": records,
        "dice_generation_attempted": False,
    }

    path = OUT / "dice_inputs_audit_v6.json"

    path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )

    print("\n=== AUDIT DU DOMAINE FINANCIER ===")
    print(pd.DataFrame(summary).to_string(index=False))

    for item in adapter.novel_categories:
        print(
            "Catégorie absente du train conservée et fixe : "
            f"{item['instance_ids']} — "
            f"{item['variable']} = {item['value']:g}"
        )

    print(
        "\nL'énumération est un contrôle de faisabilité ; "
        "aucun contrefactuel DiCE n'a été généré."
    )
    print(
        "Une cible non atteignable ici ne prouve pas l'absence "
        "d'autres possibilités d'accompagnement."
    )
    print("Écrit : outputs/dice_inputs_audit_v6.json")


if __name__ == "__main__":
    main()