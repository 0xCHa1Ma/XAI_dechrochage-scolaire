
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.audit_test_instances import (
    CLASSES,
    QUOTAS,
    ROOT,
    build_test_table,
)

START_SEED = 42
MAX_DRAWS = 20_000


def check_selection(selected):
    """Vérifie les critères sur un ensemble de 15 cas."""

    correct = (
        selected["true_class"] == selected["predicted_class"]
    )
    uncertain = selected["confidence"] < 0.6
    confident = ~uncertain

    dropout = selected["predicted_class"] == "Dropout"

    # Indicateur financier : frais impayés OU présence d'une dette.
    financial = (
        (selected["Tuition fees up to date"] == 0)
        | (selected["Debtor"] == 1)
    )

    actual_quotas = {
        "correct_confident": int((correct & confident).sum()),
        "correct_uncertain": int((correct & uncertain).sum()),
        "wrong_uncertain": int((~correct & uncertain).sum()),
        "wrong_confident": int((~correct & confident).sum()),
    }

    checks = {
        "15 cas distincts": (
            len(selected) == 15
            and selected["instance_id"].is_unique
        ),

        "Quotas 6 / 4 / 3 / 2": actual_quotas == QUOTAS,

        "Trois classes réelles": (
            set(selected["true_class"]) == set(CLASSES)
        ),

        "Au moins 2 erreurs": int((~correct).sum()) >= 2,

        "Au moins 1 prédiction incertaine": (
            int(uncertain.sum()) >= 1
        ),

        "Au moins 6 prédictions confiantes": (
            int(confident.sum()) >= 6
        ),

        "Au moins 2 Dropout prédits avec indicateur financier": (
            int((dropout & financial).sum()) >= 2
        ),

        "Au moins 1 cas avec zéro unité validée": bool(
            selected["Curricular units 1st sem (approved)"]
            .eq(0)
            .any()
        ),

        "Au moins 1 cas âgé de 30 ans ou plus à l'inscription": bool(
            selected["Age at enrollment"].ge(30).any()
        ),

        "Au moins 1 cas en cours du soir": bool(
            selected["Daytime/evening attendance"].eq(0).any()
        ),

        "Au moins 1 cas boursier": bool(
            selected["Scholarship holder"].eq(1).any()
        ),

        "Au moins 3 cas avec Gender = 0": (
            int(selected["Gender"].eq(0).sum()) >= 3
        ),

        "Au moins 3 cas avec Gender = 1": (
            int(selected["Gender"].eq(1).sum()) >= 3
        ),

        "Au moins 6 filières": (
            selected["Course"].nunique() >= 6
        ),

        "Au moins 1 erreur confiante": (
            int((~correct & confident).sum()) >= 1
        ),

        "Au moins 1 Dropout correct/confiant avec indicateur financier": bool(
            (correct & confident & dropout & financial).any()
        ),
    }

    # Au moins un cas correct et confiant pour chaque classe prédite.
    for label in CLASSES:
        checks[
            f"Au moins 1 cas correct/confiant prédit {label}"
        ] = bool(
            (
                correct
                & confident
                & selected["predicted_class"].eq(label)
            ).any()
        )

    return checks


def select_cases(candidates):
    """Retourne le premier tirage respectant tous les critères."""

    # Fixer l'ordre des candidats pour reproduire le tirage.
    pool = candidates.sort_values(
        "instance_id",
        kind="stable",
    ).copy()

    groups = {
        category: np.flatnonzero(
            pool["case_type"].eq(category).to_numpy()
        )
        for category in QUOTAS
    }

    # Vérifier les effectifs avant de commencer les tirages.
    for category, number in QUOTAS.items():
        if len(groups[category]) < number:
            raise ValueError(
                f"Effectif insuffisant pour {category}."
            )

    for seed in range(START_SEED, START_SEED + MAX_DRAWS):
        rng = np.random.default_rng(seed)

        # Tirer sans remise dans chacune des quatre catégories.
        positions = np.concatenate([
            rng.choice(
                groups[category],
                size=number,
                replace=False,
            )
            for category, number in QUOTAS.items()
        ])

        selected = pool.iloc[positions].copy()
        checks = check_selection(selected)

        # Accepter uniquement si tous les critères sont respectés.
        if all(checks.values()):
            selected = selected.sort_values(
                "instance_id",
                kind="stable",
            )
            return selected, seed, checks

    raise RuntimeError(
        f"Aucune sélection trouvée en {MAX_DRAWS} essais. "
        "Cela ne prouve pas l'impossibilité des contraintes. "
        "Aucun critère n'a été assoupli."
    )

def export_selection(selected, table, debug_ids, seed):
    probability_columns = [
        f"probability_{label}" for label in CLASSES
    ]
    final_columns = [
        "confidence",
        "probability_margin",
        "is_correct",
        "is_uncertain",
    ]

    def prepare_csv(frame):
        # Garder les variables du modèle et les métadonnées attendues.
        result = (
            frame.drop(columns="case_type")
            .sort_values("instance_id")
            .copy()
        )

        probabilities = result[probability_columns].to_numpy(
            dtype=float
        )
        ordered = np.sort(probabilities, axis=1)

        result["confidence"] = probabilities.max(axis=1)
        result["probability_margin"] = (
            ordered[:, -1] - ordered[:, -2]
        )
        result["is_correct"] = (
            result["true_class"] == result["predicted_class"]
        )
        result["is_uncertain"] = result["confidence"] < 0.6

        columns = [
            c for c in result.columns
            if c not in final_columns
        ] + final_columns

        result = result.loc[:, columns].reset_index(drop=True)

        if result.shape[1] != 40:
            raise ValueError(
                "Le CSV doit contenir 30 variables "
                "et 10 colonnes de suivi."
            )

        return result

    final_csv = prepare_csv(selected)

    debug_csv = prepare_csv(
        table.loc[table["instance_id"].isin(debug_ids)]
    )

    # Recontrôler les cas avant tout remplacement de fichier.
    checks = check_selection(final_csv)

    if not all(checks.values()):
        raise ValueError(
            "Un critère n'est plus respecté avant export."
        )

    if (
        len(debug_csv) != 3
        or not debug_csv["instance_id"].is_unique
    ):
        raise ValueError(
            "Les trois cas de mise au point sont invalides."
        )

    if set(final_csv["instance_id"]) & set(
        debug_csv["instance_id"]
    ):
        raise ValueError(
            "Chevauchement entre cas finaux et cas de mise au point."
        )

    # Justifications séparées des données transmises au modèle.
    reasons = {
        "correct_confident":
            "Étudier une prédiction correcte relativement affirmée.",
        "correct_uncertain":
            "Étudier une prédiction correcte malgré l'incertitude.",
        "wrong_uncertain":
            "Étudier une erreur accompagnée d'incertitude.",
        "wrong_confident":
            "Étudier une erreur malgré une confiance d'au moins 0,6.",
    }

    review_columns = [
        "instance_id",
        "true_class",
        "predicted_class",
        "confidence",
        "case_type",
    ]

    review = (
        selected[review_columns]
        .sort_values("instance_id")
        .reset_index(drop=True)
        .copy()
    )
    review["selection_reason"] = review["case_type"].map(reasons)

    exports = {
        "selected_instances.csv": final_csv,
        "debug_instances.csv": debug_csv,
        "selection_justification_v6.csv": review,
    }

    output_directory = ROOT / "outputs"
    output_directory.mkdir(exist_ok=True)

    # Écrire et relire les CSV temporaires avant leur installation.
    with TemporaryDirectory(
        dir=output_directory,
        prefix=".selection_",
    ) as folder:
        temporary = Path(folder)

        for filename, frame in exports.items():
            path = temporary / filename
            frame.to_csv(
                path,
                index=False,
                encoding="utf-8-sig",
            )

            pd.testing.assert_frame_equal(
                pd.read_csv(path),
                frame,
                check_dtype=False,
                check_exact=False,
                rtol=0,
                atol=1e-12,
            )

        # Identifier précisément les données, le modèle et le code.
        inputs = [
            "outputs/model.joblib",
            "data/data.csv",
            "src/data_pipeline.py",
            "src/audit_test_instances.py",
            "src/select_instances_v6.py",
        ]

        hashes = {
            name: hashlib.sha256(
                (ROOT / name).read_bytes()
            ).hexdigest()
            for name in inputs
        }

        hashes.update({
            f"outputs/{name}": hashlib.sha256(
                (temporary / name).read_bytes()
            ).hexdigest()
            for name in exports
        })

        audit = {
            "stage": "selection_validated_xai_to_recompute",
            "seed_start": START_SEED,
            "accepted_seed": int(seed),
            "draws_examined": int(seed - START_SEED + 1),
            "quotas": QUOTAS,
            "uncertainty_definition":
                "max_probability < 0.6, sans arrondi",
            "sampling": (
                "IDs triés ; numpy.default_rng(seed) ; "
                "tirage sans remise par catégorie ; "
                "premier tirage admissible"
            ),
            "selected_ids": final_csv["instance_id"].tolist(),
            "debug_ids": debug_csv["instance_id"].tolist(),
            "criteria": {
                name: bool(value)
                for name, value in checks.items()
            },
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
            "sha256": hashes,
        }

        audit_name = "selection_audit_v6.json"

        (temporary / audit_name).write_text(
            json.dumps(
                audit,
                ensure_ascii=False,
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )

        # Installer les fichiers contrôlés, puis l'audit.
        for name in exports:
            (temporary / name).replace(
                output_directory / name
            )

        (temporary / audit_name).replace(
            output_directory / audit_name
        )

    print("\n=== EXPORT CONTRÔLÉ ===")

    for name, frame in exports.items():
        print(
            f"outputs/{name} : "
            f"{len(frame)} lignes, "
            f"{len(frame.columns)} colonnes"
        )

    print(
        "outputs/selection_audit_v6.json : "
        "protocole et empreintes enregistrés"
    )
    print(
        "Les explications XAI et les textes LLM "
        "restent à recalculer."
    )

def main():
    table = build_test_table()

    # Exclure les trois cas réservés à la mise au point.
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

    selected, seed, checks = select_cases(candidates)

    # Contrôles de provenance des cas sélectionnés.
    if not set(selected["instance_id"]) <= set(
        candidates["instance_id"]
    ):
        raise ValueError(
            "Un cas sélectionné ne fait pas partie des candidats."
        )

    if set(selected["instance_id"]) & debug_ids:
        raise ValueError(
            "Chevauchement entre sélection finale et mise au point."
        )

    print("\n=== PROTOCOLE ===")
    print("Graine initiale :", START_SEED)
    print("Première graine acceptée :", seed)
    print(
        "Nombre de tirages examinés :",
        seed - START_SEED + 1,
    )

    print("\n=== LES 15 CAS PROPOSÉS ===")
    columns = [
        "instance_id",
        "true_class",
        "predicted_class",
        "confidence",
        "case_type",
    ]
    print(
        selected[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n=== CONTRÔLES ===")
    for name, valid in checks.items():
        print(f"{'OK' if valid else 'ÉCHEC'} — {name}")

    print("\nRépartition par catégorie :")
    print(
        selected["case_type"]
        .value_counts()
        .reindex(QUOTAS)
        .to_string()
    )

    print("\nRépartition par classe réelle :")
    print(
        selected["true_class"]
        .value_counts()
        .reindex(CLASSES)
        .to_string()
    )

    print("\nRépartition par classe prédite :")
    print(
        selected["predicted_class"]
        .value_counts()
        .reindex(CLASSES)
        .to_string()
    )

    export_selection(selected, table, debug_ids, seed)


if __name__ == "__main__":
    main()