
import argparse
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"

SOURCE = OUT / "anchors_v6.jsonl"
VALIDATION = OUT / "anchors_validation_v7.json"
DESTINATION = OUT / "anchors_llm.jsonl"

FEATURE_LABELS = {
    "Curricular units 1st sem (grade)": "moyenne S1",
    "Curricular units 1st sem (approved)": "unités validées S1",
    "Curricular units 1st sem (evaluations)": "évaluations S1",
    "Curricular units 1st sem (enrolled)": "unités inscrites S1",
    "Curricular units 1st sem (credited)": "unités créditées S1",
    "Curricular units 1st sem (without evaluations)":
        "unités sans évaluation S1",
    "Age at enrollment": "âge à l'inscription",
    "Admission grade": "note d'admission",
    "Previous qualification (grade)": "note du diplôme précédent",
    "Tuition fees up to date": "frais de scolarité à jour",
    "Debtor": "débiteur",
    "Scholarship holder": "boursier",
    "Course": "formation",
}


def rounded_number(value):
    """Arrondi de présentation uniquement, avec virgule française."""

    number = Decimal(str(value)).quantize(
        Decimal("0.01"),
        rounding=ROUND_HALF_UP,
    )

    return format(number, ".2f").replace(".", ",")


def readable_condition(condition):
    """Créer une condition lisible à partir de la règle structurée."""

    variable = condition["feature"]
    label = FEATURE_LABELS.get(variable, variable)

    if condition["kind"] == "categorical":
        value = condition.get(
            "decoded_value",
            str(condition["value"]),
        )

        return f"{label} = {value}"

    parts = []

    lower = condition.get("lower_bound")
    upper = condition.get("upper_bound")

    if lower is not None:
        symbol = (
            "≥"
            if condition.get("lower_inclusive", False)
            else ">"
        )

        parts.append(
            f"{label} {symbol} {rounded_number(lower)}"
        )

    if upper is not None:
        symbol = (
            "≤"
            if condition.get("upper_inclusive", True)
            else "<"
        )

        parts.append(
            f"{label} {symbol} {rounded_number(upper)}"
        )

    return " ET ".join(parts) if parts else label


def prepare_record(record, validation):
    """Déterminer les informations transmissibles au LLM."""

    identifier = record["instance_id"]
    anchor = record["anchors"]
    checks = validation

    original_status = anchor["status"]
    validation_status = checks["validation_status_v7"]

    support = int(anchor.get("training_matching_count") or 0)

    # Une règle sans support ne doit pas être présentée comme fiable.
    if original_status == "ok" and support == 0:
        presentation_status = "insufficient_support"

    elif original_status == "search_criterion_not_met":
        presentation_status = "search_criterion_not_met"

    elif validation_status == "passes_all_descriptive_checks":
        presentation_status = "validated_for_presentation"

    else:
        presentation_status = "not_validated"

    validated = (
        presentation_status == "validated_for_presentation"
    )

    warnings = []

    if support == 0:
        warnings.append(
            "Aucune observation d'entraînement ne satisfait "
            "toutes les conditions de la règle."
        )

    if original_status == "search_criterion_not_met":
        warnings.append(
            "Alibi n'a pas trouvé de règle satisfaisant "
            "le seuil de précision de 0,95."
        )

    if original_status == "validation_precision_below_threshold":
        warnings.append(
            "La validation synthétique indépendante "
            "est inférieure au seuil de 0,95."
        )

    if (
        checks["empirical_agreement"] is not None
        and checks["empirical_agreement"] < 0.95
    ):
        warnings.append(
            "L'accord du modèle sur les observations "
            "d'entraînement correspondantes est inférieur à 0,95."
        )

    if support < 30:
        warnings.append(
            "Support empirique inférieur au critère "
            "descriptif de 30 observations."
        )

    if validated:
        message = (
            "Une règle Anchors est disponible et satisfait "
            "les critères descriptifs retenus. "
            "Sa précision reste une estimation liée à la méthode "
            "d'échantillonnage, et non une garantie."
        )

    elif presentation_status == "insufficient_support":
        message = (
            "Une règle candidate a été trouvée, mais aucune "
            "observation d'entraînement ne satisfait toutes "
            "ses conditions. Ne pas la présenter comme fiable."
        )

    elif presentation_status == "search_criterion_not_met":
        message = (
            "Aucune règle Anchors satisfaisant le seuil "
            "de précision de 0,95 n'a été trouvée. "
            "Le candidat retourné n'est pas validé."
        )

    else:
        message = (
            "Une règle candidate existe, mais elle ne satisfait "
            "pas tous les critères de validation retenus. "
            "Ne pas la présenter comme une règle fiable."
        )

    # Les conditions exactes restent dans anchors_v6.jsonl.
    # Seules les règles retenues sont exposées comme règles explicatives.
    conditions = []

    if validated:
        rule = anchor["rule"]

        conditions = [
            readable_condition(condition)
            for condition in rule["conditions"]
        ]

    return {
        "instance_id": identifier,
        "predicted_class": record["predicted_class"],
        "method": "Anchors",
        "original_status": original_status,
        "presentation_status": presentation_status,
        "validated_for_presentation": validated,
        "precision_search": anchor.get("precision"),
        "precision_validation": anchor.get(
            "validation_precision"
        ),
        "coverage_estimated": anchor.get("coverage"),
        "training_support": support,
        "training_reference_size": 3096,
        "empirical_agreement_training": checks[
            "empirical_agreement"
        ],
        "rule_length": anchor.get("length"),
        "rule_conditions_readable": conditions,
        "message_for_llm": message,
        "warnings": warnings,
        "numeric_display_note": (
            "Les seuils affichés sont arrondis à deux décimales. "
            "Les valeurs exactes restent dans le fichier technique. "
            "L'arrondi ne doit pas être utilisé pour recalculer la règle."
        ),
        "sampling_limitation": (
            "Les estimations de précision obtenues par le sampler "
            "Alibi sont sensibles à la taille des lots. "
            "La validation empirique sur le train est descriptive "
            "et ne constitue pas une garantie indépendante."
        ),
    }


def _debug_validation(records):
    """Appliquer aux 3 cas debug les mêmes critères descriptifs qu'au final."""
    import numpy as np
    from src.anchor_inputs_v6 import load_inputs
    from src.anchors_v6 import raw_rule_mask

    adapter, _, _ = load_inputs()
    result = {}
    for record in records:
        anchor = record["anchors"]
        mask = raw_rule_mask(adapter.train_raw, anchor["rule"]["conditions"])
        support = int(mask.sum())
        if support != anchor["training_matching_count"]:
            raise ValueError(f"Support Anchors incohérent : {record['instance_id']}")
        agreement = None
        if support:
            predictions = adapter.model.predict(adapter.train_raw.loc[mask])
            agreement = float(np.mean(predictions == record["predicted_class"]))
        validation_precision = anchor.get("validation_precision")
        if support < 30:
            status = "insufficient_support"
        elif agreement is None or agreement < 0.95:
            status = "empirical_agreement_below_threshold"
        elif validation_precision is None or validation_precision < 0.95:
            status = "synthetic_validation_below_threshold"
        elif anchor["status"] != "ok":
            status = "search_not_accepted"
        else:
            status = "passes_all_descriptive_checks"
        result[record["instance_id"]] = {
            "empirical_agreement": agreement,
            "validation_status_v7": status,
        }
    return result


def main(campaign="final"):
    if campaign not in ("final", "debug"):
        raise ValueError(f"Campagne inconnue : {campaign}")
    source = OUT / ("anchors_v6.jsonl" if campaign == "final" else "debug_anchors_v6.jsonl")
    destination = OUT / ("anchors_llm.jsonl" if campaign == "final" else "debug_anchors_llm.jsonl")
    records = [
        json.loads(line)
        for line in source.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    expected = 15 if campaign == "final" else 3
    if len(records) != expected or len({r["instance_id"] for r in records}) != expected:
        raise ValueError(f"{campaign} : {expected} règles distinctes attendues.")

    if campaign == "final":
        validation_data = json.loads(VALIDATION.read_text(encoding="utf-8"))
        validation = {
            item["instance_id"]: item for item in validation_data["results"]
        }
    else:
        validation = _debug_validation(records)

    if set(validation) != {record["instance_id"] for record in records}:
        raise ValueError("La validation ne correspond pas aux règles de ce lot.")
    prepared = [prepare_record(record, validation[record["instance_id"]]) for record in records]
    for item in prepared:
        if not item["validated_for_presentation"] and item["rule_conditions_readable"]:
            raise ValueError("Règle non validée transmise au LLM.")
        for condition in item["rule_conditions_readable"]:
            if "12.333333333333334" in condition:
                raise ValueError("Seuil numérique non arrondi.")

    by_id = {item["instance_id"]: item for item in prepared}
    if campaign == "final":
        assert by_id["test_1454"]["presentation_status"] == "insufficient_support"
        assert by_id["test_3240"]["presentation_status"] == "search_criterion_not_met"
        assert sum(item["validated_for_presentation"] for item in prepared) == 5

    text = "".join(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n" for item in prepared)
    destination.write_text(text, encoding="utf-8")
    print(f"=== ANCHORS — PRÉSENTATION LLM {campaign.upper()} ===")
    for item in prepared:
        print(item["instance_id"], "->", item["presentation_status"])
    print("Règles validées pour présentation :", sum(item["validated_for_presentation"] for item in prepared))
    print("Seuils numériques arrondis, statuts conservés, XAI technique inchangé : OK")
    print("Écrit :", destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--campaign", choices=("final", "debug"), default="final")
    args = parser.parse_args()
    main(args.campaign)
