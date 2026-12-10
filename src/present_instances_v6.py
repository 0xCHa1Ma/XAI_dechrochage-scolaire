"""Tableaux lisibles de l'étape 5.3, sans modifier les entrées du modèle."""

from html import escape
from pathlib import Path
import re

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"

CLASSES = ["Dropout", "Enrolled", "Graduate"]
PROBABILITIES = [f"probability_{name}" for name in CLASSES]

METADATA = [
    "instance_id",
    "true_class",
    "predicted_class",
    *PROBABILITIES,
    "confidence",
    "probability_margin",
    "is_correct",
    "is_uncertain",
]


def read_instances(path, expected_rows):
    """Lire les cas et vérifier les informations de prédiction."""

    frame = pd.read_csv(path, float_precision="round_trip")

    if len(frame) != expected_rows or not frame["instance_id"].is_unique:
        raise ValueError(
            f"Nombre de cas ou identifiants incorrects : {path.name}"
        )

    if frame.isna().any().any() or not set(METADATA).issubset(frame.columns):
        raise ValueError(
            f"Valeurs ou colonnes manquantes : {path.name}"
        )

    probabilities = frame[PROBABILITIES].to_numpy(dtype=float)

    if (
        not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or (probabilities > 1).any()
        or not np.allclose(
            probabilities.sum(axis=1),
            1,
            rtol=0,
            atol=1e-10,
        )
    ):
        raise ValueError(f"Probabilités invalides : {path.name}")

    confidence = probabilities.max(axis=1)
    predictions = np.array(CLASSES)[probabilities.argmax(axis=1)]

    if not np.array_equal(
        predictions,
        frame["predicted_class"].to_numpy(),
    ):
        raise ValueError(
            "La classe prédite ne correspond pas aux probabilités."
        )

    if not frame["true_class"].isin(CLASSES).all():
        raise ValueError("Classe réelle inconnue.")

    if not np.allclose(
        frame["confidence"],
        confidence,
        rtol=0,
        atol=1e-10,
    ):
        raise ValueError("Colonne confidence incohérente.")

    if not np.array_equal(
        frame["is_uncertain"],
        confidence < 0.6,
    ):
        raise ValueError("Colonne is_uncertain incohérente.")

    if not np.array_equal(
        frame["is_correct"],
        frame["true_class"] == frame["predicted_class"],
    ):
        raise ValueError("Colonne is_correct incohérente.")

    return frame


def decode_instances(frame, dictionary):
    """Décoder les catégories dans une copie du tableau."""

    features = [
        name for name in frame.columns
        if name not in METADATA
    ]

    if (
        len(features) != 30
        or not set(features).issubset(dictionary.index)
    ):
        raise ValueError(
            "Les 30 variables doivent figurer dans le dictionnaire."
        )

    readable = frame.copy()

    for name in features:
        entry = dictionary.loc[name]

        # Les variables numériques conservent leurs valeurs.
        if "codée" not in str(entry["type"]).lower():
            continue

        labels = {}

        for part in str(entry["valeurs_possibles"]).split(";"):
            match = re.fullmatch(
                r"\s*(-?\d+)\s*=\s*(.+?)\s*",
                part,
            )

            if match:
                labels[int(match.group(1))] = match.group(2)

        decoded = []

        for instance_id, value in zip(
            frame["instance_id"],
            frame[name],
        ):
            number = float(value)

            if not np.isfinite(number) or not number.is_integer():
                raise ValueError(
                    f"Code invalide : {instance_id}, {name}={value}"
                )

            code = int(number)

            # Cette variable utilise une échelle ordonnée.
            # On conserve le rang codé sans inventer de conversion.
            if name == "Application order" and 0 <= code <= 9:
                decoded.append(
                    f"Rang codé {code} (échelle 0–9)"
                )

            elif code in labels:
                decoded.append(
                    f"{labels[code]} [code {code}]"
                )

            else:
                raise ValueError(
                    f"Code non documenté : "
                    f"{instance_id}, {name}={code}"
                )

        readable[name] = decoded

    for name in ["is_correct", "is_uncertain"]:
        readable[name] = frame[name].map(
            {True: "oui", False: "non"}
        )

    return readable, features


def render_html(readable, features, title):
    """Créer une synthèse et une fiche détaillée pour chaque cas."""

    summary = readable[
        [
            "instance_id",
            "true_class",
            "predicted_class",
            *PROBABILITIES,
            "confidence",
            "is_correct",
            "is_uncertain",
        ]
    ].copy()

    # Arrondi uniquement pour la présentation HTML.
    for name in [*PROBABILITIES, "confidence"]:
        summary[name] = summary[name].map(
            lambda value: f"{100 * value:.2f} %"
        )

    sections = []

    for _, row in readable.iterrows():
        details = pd.DataFrame(
            {
                "Variable": features,
                "Valeur": row[features].tolist(),
            }
        )

        sections.append(
            f"<details><summary>"
            f"{escape(str(row['instance_id']))} — "
            f"classe réelle : "
            f"{escape(str(row['true_class']))} ; "
            f"prédiction : "
            f"{escape(str(row['predicted_class']))}"
            f"</summary>"
            + details.to_html(
                index=False,
                escape=True,
                float_format=lambda x: f"{x:.6g}",
            )
            + "</details>"
        )

    return (
        '<!doctype html>'
        '<html lang="fr">'
        '<meta charset="utf-8">'
        f"<title>{escape(title)}</title>"
        "<style>"
        "body{font:15px system-ui;margin:32px;color:#183047}"
        "table{border-collapse:collapse;font-size:13px;margin:12px 0}"
        "th,td{border:1px solid #ccd5dc;padding:7px;text-align:left}"
        "th{background:#edf3f7}"
        "summary{cursor:pointer;font-weight:600}"
        "details{margin:16px 0}"
        ".scroll{overflow-x:auto}"
        "</style>"
        "<body>"
        f"<h1>{escape(title)}</h1>"
        "<p>"
        "Dropout : décrochage ; "
        "Enrolled : encore inscrit ; "
        "Graduate : diplômé. "
        "Une prédiction est incertaine si sa probabilité maximale "
        "est strictement inférieure à 60 %."
        "</p>"
        '<div class="scroll">'
        + summary.to_html(index=False, escape=True)
        + "</div>"
        "<p>"
        "Les pourcentages sont arrondis uniquement à l'affichage. "
        "Le CSV conserve les probabilités sans arrondi supplémentaire."
        "</p>"
        "<p>"
        "Application order : échelle codée 0–9 ; "
        "selon le dictionnaire, 0 désigne le premier choix "
        "et 9 le dernier. Les rangs intermédiaires sont conservés."
        "</p>"
        "<p>"
        "Une moyenne enregistrée à 0 avec aucune unité validée "
        "ne suffit pas à conclure que toutes les évaluations "
        "ont reçu la note 0/20."
        "</p>"
        "<h2>Les 30 variables de chaque cas</h2>"
        + "".join(sections)
        + "</body></html>"
    )


def main():
    dictionary = pd.read_csv(
        ROOT / "data" / "data_dictionary.csv"
    )

    # Certains noms du dictionnaire comportent des espaces
    # ou une tabulation en fin de chaîne.
    dictionary["nom"] = dictionary["nom"].str.strip()

    if not dictionary["nom"].is_unique:
        raise ValueError(
            "Noms de variables dupliqués dans le dictionnaire."
        )

    dictionary = dictionary.set_index("nom")

    final = read_instances(
        OUTPUTS / "selected_instances.csv",
        15,
    )

    debug = read_instances(
        OUTPUTS / "debug_instances.csv",
        3,
    )

    if set(final["instance_id"]) & set(debug["instance_id"]):
        raise ValueError(
            "Un cas de mise au point figure dans l'évaluation finale."
        )

    # Préparer les deux ensembles avant d'écrire les présentations.
    prepared = []

    for stem, frame, title in [
        (
            "selected_instances",
            final,
            "15 instances — évaluation finale",
        ),
        (
            "debug_instances",
            debug,
            "3 instances — mise au point uniquement",
        ),
    ]:
        readable, features = decode_instances(
            frame,
            dictionary,
        )

        html = render_html(
            readable,
            features,
            title,
        )

        prepared.append((stem, readable, html))

    for stem, readable, html in prepared:
        base = OUTPUTS / f"{stem}_readable_v6"

        readable.to_csv(
            base.with_suffix(".csv"),
            index=False,
            encoding="utf-8-sig",
        )

        base.with_suffix(".html").write_text(
            html,
            encoding="utf-8",
        )

        print(
            f"{base.name}.csv : {len(readable)} lignes, "
            "30 variables décodées ou numériques"
        )

        print(
            f"{base.name}.html : "
            "tableau de synthèse et fiches détaillées"
        )

    print(
        "Contrôles OK : probabilités, incertitude, "
        "décodage et séparation final/debug."
    )

    print(
        "Les CSV sources, le modèle et la sélection "
        "n'ont pas été modifiés."
    )


if __name__ == "__main__":
    main()