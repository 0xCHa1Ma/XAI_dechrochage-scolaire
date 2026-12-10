
import argparse
import contextlib
import hashlib
import io
import json
import platform
import random
from importlib.metadata import version
from time import monotonic

import dice_ml
import numpy as np
import pandas as pd
from raiutils.exceptions import UserConfigValidationException
from sklearn.pipeline import Pipeline

from src.dice_inputs_v6 import (
    ROOT, OUT, CLASSES, FINANCIAL_FEATURES, POLICY,
    FrozenIntegerClassifier, dice_frame, load_inputs,
    make_dice_data, numeric_frame, permitted_values, require, sha256,
)

PARAMETERS = {
    "method": "random",
    "total_CFs": 1,
    "sample_size": 1000,
    "posthoc_sparsity_param": 0.0,
    "base_seed": 42,
    "seed_rule": (
        "SHA256('dice-v6|42|' + instance_id), "
        "huit premiers chiffres hexadécimaux"
    ),
    "uncertainty_threshold": 0.6,
}

NO_RESULT_MESSAGE = (
    "No counterfactuals found for any of the query points! "
    "Kindly check your configuration."
)

TECHNICAL_ERRORS = {
    "configuration_error",
    "runtime_error",
    "invalid_result",
}


def load_checked_context():
    path = OUT / "dice_inputs_audit_v6.json"
    audit = json.loads(path.read_text(encoding="utf-8"))

    require(
        audit["stage"]
        == "dice_inputs_and_financial_domain_audited_no_dice_generation",
        "L'audit des entrées DiCE est absent ou incompatible.",
    )

    for relative, expected in audit["sha256"].items():
        require(
            sha256(ROOT / relative) == expected,
            f"Fichier modifié depuis l'audit DiCE : {relative}",
        )

    for name, expected in audit["versions"].items():
        require(
            version(name) == expected,
            f"Version modifiée depuis l'audit : {name}",
        )

    require(
        version("dice-ml") == "0.11",
        "Cette étape utilise dice-ml 0.11.",
    )

    policy_hash = hashlib.sha256(
        json.dumps(POLICY, sort_keys=True).encode()
    ).hexdigest()

    require(
        audit["policy"] == POLICY
        and audit["policy_sha256"] == policy_hash,
        "La politique financière diffère de celle auditée.",
    )

    require(
        audit["class_encoding"] == dict(zip(CLASSES, range(3))),
        "L'encodage des classes est incorrect.",
    )

    adapter, cases, _ = load_inputs()

    plans = {
        item["instance_id"]: item
        for item in audit["cases"]
    }

    require(
        len(plans) == len(audit["cases"]) == len(cases)
        and set(plans) == set(cases["instance_id"]),
        "Les cas de l'audit ne correspondent pas aux CSV actuels.",
    )

    return adapter, cases, audit, plans


def verify_candidate(
    frame, original, model, integer_pipeline, columns, plan
):
    require(
        isinstance(frame, pd.DataFrame) and len(frame) == 1,
        "DiCE doit retourner exactement un contrefactuel.",
    )

    require(
        frame.columns.is_unique
        and set(frame.columns) == set(columns) | {"Target"},
        "Colonnes inattendues dans le résultat DiCE.",
    )

    reported_target = pd.to_numeric(
        frame["Target"], errors="raise"
    ).iloc[0]

    require(
        np.isfinite(reported_target)
        and reported_target == plan["target_code"],
        "L'étiquette annoncée par DiCE ne correspond pas à la cible.",
    )

    candidate = numeric_frame(frame.loc[:, columns], columns)
    before = original.iloc[0]
    after = candidate.iloc[0]

    for column in columns:
        if column in FINANCIAL_FEATURES:
            require(
                after[column] in plan["permitted_values"][column],
                f"Valeur ou direction financière interdite : {column}",
            )
        else:
            require(
                after[column] == before[column],
                f"Une variable fixe a changé : {column}",
            )

    changes = {
        column: {
            "before": int(before[column]),
            "after": int(after[column]),
        }
        for column in FINANCIAL_FEATURES
        if after[column] != before[column]
    }

    require(
        bool(changes),
        "Le résultat ne contient aucun changement autorisé.",
    )

    predicted = str(model.predict(candidate)[0])

    require(
        predicted == plan["target_class"],
        "Le modèle original n'atteint pas la cible.",
    )

    order = [
        list(model.classes_).index(label)
        for label in CLASSES
    ]

    probabilities = np.asarray(
        model.predict_proba(candidate), dtype=float
    )[:, order]

    require(
        np.allclose(
            integer_pipeline.predict_proba(candidate),
            probabilities,
            atol=1e-12,
            rtol=0,
        ),
        "L'adaptateur change les probabilités du contrefactuel.",
    )

    require(
        int(integer_pipeline.predict(candidate)[0])
        == plan["target_code"]
        and int(probabilities[0].argmax()) == plan["target_code"],
        "Les classes et les probabilités du contrefactuel sont incohérentes.",
    )

    domain = plan["finite_domain_audit"]

    matches = [
        item
        for item in domain["configurations"]
        if all(
            item["values"][column] == after[column]
            for column in FINANCIAL_FEATURES
        )
    ]

    require(
        len(matches) == 1
        and matches[0]["reaches_target"]
        and domain["target_reachable"],
        "Le résultat contredit l'audit exhaustif du domaine.",
    )

    audited_probabilities = [
        matches[0]["probabilities"][label]
        for label in CLASSES
    ]

    require(
        np.allclose(
            probabilities[0],
            audited_probabilities,
            atol=1e-12,
            rtol=0,
        ),
        "Probabilités différentes de la configuration auditée.",
    )

    return (
        candidate,
        changes,
        dict(zip(CLASSES, map(float, probabilities[0]))),
    )


def generate_case(adapter, cases, row, plan, audit):
    identifier = str(row["instance_id"])

    seed = int(
        hashlib.sha256(
            f"dice-v6|42|{identifier}".encode()
        ).hexdigest()[:8],
        16,
    )

    numpy_state = np.random.get_state()
    python_state = random.getstate()
    started = monotonic()
    log = io.StringIO()

    result = {
        "status": "runtime_error",
        "found": False,
        "method": "dice_random",
        "seed": seed,
        "domain_version": POLICY["version"],
        "original_prediction": str(row["predicted_class"]),
        "original_probabilities": {
            label: float(row[f"probability_{label}"])
            for label in CLASSES
        },
        "target_class": plan["target_class"],
        "target_code": plan["target_code"],
        "features_to_vary": plan["features_to_vary"],
        "permitted_values": plan["permitted_values"],
        "features_held_fixed": plan["features_held_fixed"],
        "finite_domain_audit": plan["finite_domain_audit"],
        "interpretation": (
            "adverse_contrast_not_advice"
            if plan["target_class"] == "Dropout"
            else "hypothetical_financial_regularisation"
        ),
        "assumptions": POLICY["assumptions"],
        "novel_categories": [
            item
            for item in adapter.novel_categories
            if identifier in item["instance_ids"]
        ],
        "values_after": None,
        "changes": {},
        "dice": {
            "attempted": False,
            "returned_rows": 0,
        },
    }

    try:
        columns = adapter.columns
        model = adapter.model

        original = numeric_frame(
            row.loc[columns].to_frame().T,
            columns,
        )

        target = (
            "Dropout"
            if row["predicted_class"] == "Graduate"
            else "Graduate"
        )

        permitted = permitted_values(row, target)

        variable = [
            column
            for column in FINANCIAL_FEATURES
            if len(permitted[column]) > 1
        ]

        require(
            plan["target_class"] == target
            and plan["target_code"] == CLASSES.index(target)
            and plan["permitted_values"] == permitted
            and plan["features_to_vary"] == variable,
            "Le plan du cas diffère des contraintes auditées.",
        )

        require(
            plan["features_held_fixed"]
            == [
                column
                for column in columns
                if column not in variable
            ],
            "Liste des variables fixes incohérente.",
        )

        require(
            str(model.predict(original)[0])
            == str(row["predicted_class"]),
            "La prédiction initiale ne correspond plus au modèle.",
        )

        domain = plan["finite_domain_audit"]

        if not variable:
            require(
                not domain["target_reachable"]
                and domain["configurations_checked"] == 1,
                "Audit incohérent pour un cas sans modification autorisée.",
            )

            result.update(
                status="infeasible_under_constraints",
                reason=(
                    "Aucun changement autorisé ; le seul état "
                    "admissible conserve la prédiction initiale."
                ),
            )

            result["dice"]["skipped_reason"] = (
                "Aucune variable ne peut changer dans le sens autorisé."
            )

            return result

        data, metadata, numerical_types = make_dice_data(
            adapter.train_raw,
            cases,
            columns,
        )

        require(
            metadata == audit["metadata_features"]
            and numerical_types == audit["numerical_types"],
            "Métadonnées différentes de l'audit des entrées.",
        )

        integer_pipeline = Pipeline([
            (
                "frozen_classifier",
                FrozenIntegerClassifier(model, tuple(columns)),
            )
        ])

        dice_model = dice_ml.Model(
            model=integer_pipeline,
            backend="sklearn",
            model_type="classifier",
        )

        explainer = dice_ml.Dice(
            data,
            dice_model,
            method="random",
        )

        query = dice_frame(original, columns)
        query_snapshot = query.copy(deep=True)

        ranges = {
            column: [str(value) for value in values]
            for column, values in permitted.items()
        }

        result["dice"].update(
            attempted=True,
            sample_size=PARAMETERS["sample_size"],
            total_CFs=1,
            desired_class=plan["target_code"],
            permitted_range=ranges,
        )

        np.random.seed(seed)
        random.seed(seed)
        explanation = None

        with (
            contextlib.redirect_stdout(log),
            contextlib.redirect_stderr(log),
        ):
            try:
                explanation = explainer.generate_counterfactuals(
                    query,
                    total_CFs=1,
                    desired_class=plan["target_code"],
                    features_to_vary=variable,
                    permitted_range=ranges,
                    sample_size=PARAMETERS["sample_size"],
                    random_seed=seed,
                    posthoc_sparsity_param=0.0,
                    verbose=False,
                )

            except UserConfigValidationException as error:
                if str(error).strip() != NO_RESULT_MESSAGE:
                    raise

                result["dice"]["no_result_message"] = str(error)

        require(
            query.equals(query_snapshot),
            "DiCE a modifié la requête initiale.",
        )

        frame = None

        if explanation is not None:
            require(
                len(explanation.cf_examples_list) == 1,
                "Nombre inattendu de cas dans la réponse DiCE.",
            )
            frame = explanation.cf_examples_list[0].final_cfs_df

        if frame is None or frame.empty:
            if domain["target_reachable"]:
                result.update(
                    status="search_failure",
                    reason=(
                        "DiCE n'a rien retourné alors qu'une "
                        "configuration autorisée atteint la cible."
                    ),
                )
            else:
                result.update(
                    status="infeasible_under_constraints",
                    reason=(
                        "Aucune configuration financière autorisée "
                        "n'atteint la cible ; les autres variables "
                        "restent fixes."
                    ),
                )

            return result

        result["dice"]["returned_rows"] = len(frame)

        try:
            candidate, changes, probabilities = verify_candidate(
                frame,
                original,
                model,
                integer_pipeline,
                columns,
                plan,
            )

        except Exception as error:
            result.update(
                status="invalid_result",
                error=f"{type(error).__name__}: {error}",
            )
            return result

        values = {
            column: (
                candidate.iloc[0][column].item()
                if isinstance(candidate.iloc[0][column], np.generic)
                else candidate.iloc[0][column]
            )
            for column in columns
        }

        minimum = domain["minimum_changed_features_if_reachable"]

        result.update(
            status="ok",
            found=True,
            values_after=values,
            changes=changes,
            prediction_after=target,
            probabilities_after=probabilities,
            confidence_after=max(probabilities.values()),
            is_uncertain_after=(
                max(probabilities.values())
                < PARAMETERS["uncertainty_threshold"]
            ),
            number_of_changed_features=len(changes),
            minimum_changed_features_in_domain=minimum,
            has_minimum_change_count_in_domain=(
                len(changes) == minimum
            ),
            validation={
                "original_model_reaches_target": True,
                "fixed_values_unchanged": True,
                "financial_domains_and_directions_respected": True,
                "matches_exhaustive_audit": True,
                "source": "DiCE final_cfs_df",
            },
        )

        return result

    except UserConfigValidationException as error:
        result.update(
            status="configuration_error",
            error=f"{type(error).__name__}: {error}",
        )
        return result

    except Exception as error:
        result.update(
            status="runtime_error",
            error=f"{type(error).__name__}: {error}",
        )
        return result

    finally:
        np.random.set_state(numpy_state)
        random.setstate(python_state)

        result["dice"]["log"] = log.getvalue().strip()
        result["runtime_seconds"] = round(
            monotonic() - started, 3
        )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--campaign",
        choices=["debug", "final"],
        default="debug",
    )

    args = parser.parse_args()

    adapter, cases, input_audit, plans = load_checked_context()

    hashes = input_audit["sha256"].copy()
    hashes["src/dice_v6.py"] = sha256(ROOT / "src/dice_v6.py")
    hashes["outputs/dice_inputs_audit_v6.json"] = sha256(
        OUT / "dice_inputs_audit_v6.json"
    )

    train_snapshot = adapter.train_raw.copy(deep=True)
    cases_snapshot = cases.copy(deep=True)

    subset = (
        cases.iloc[15:]
        if args.campaign == "debug"
        else cases.iloc[:15]
    )

    records = []

    for position, (_, row) in enumerate(
        subset.iterrows(), start=1
    ):
        identifier = str(row["instance_id"])
        plan = plans[identifier]

        require(
            plan["campaign"] == args.campaign,
            "Mélange entre cas finaux et cas de mise au point.",
        )

        print(
            f"\n[{position}/{len(subset)}] {identifier} "
            f"— cible {plan['target_class']}",
            flush=True,
        )

        result = generate_case(
            adapter,
            cases,
            row,
            plan,
            input_audit,
        )

        records.append({
            "instance_id": identifier,
            "campaign": args.campaign,
            "predicted_class": str(row["predicted_class"]),
            "counterfactual": result,
        })

        print("Statut :", result["status"], flush=True)

        if result["status"] == "ok":
            for feature, change in result["changes"].items():
                print(
                    f"  {feature} : "
                    f"{change['before']} -> {change['after']}",
                    flush=True,
                )

            print(
                "Prédiction vérifiée :",
                result["prediction_after"],
                flush=True,
            )

            print(
                "Probabilités après :",
                "; ".join(
                    f"{label}={result['probabilities_after'][label]:.6f}"
                    for label in CLASSES
                ),
                flush=True,
            )

            print(
                "Prédiction incertaine après (< 0,6) :",
                result["is_uncertain_after"],
                flush=True,
            )

            print(
                f"Variables modifiées : "
                f"{result['number_of_changed_features']} ; "
                f"minimum dans ce domaine : "
                f"{result['minimum_changed_features_in_domain']}",
                flush=True,
            )

        else:
            print(
                "Détail :",
                result.get(
                    "reason",
                    result.get("error", "Résultat à examiner."),
                ),
                flush=True,
            )

    require(
        adapter.train_raw.equals(train_snapshot)
        and cases.equals(cases_snapshot),
        "Les données ont été modifiées pendant la génération.",
    )

    for relative, expected in hashes.items():
        require(
            sha256(ROOT / relative) == expected,
            f"Fichier modifié pendant la génération : {relative}",
        )

    provenance = {
        "campaign": args.campaign,
        "sha256": hashes,
        "parameters": PARAMETERS,
        "input_audit_run_id": input_audit["run_id"],
        "policy_sha256": input_audit["policy_sha256"],
        "versions": {
            name: version(name)
            for name in input_audit["versions"]
        },
        "python_version": platform.python_version(),
        "platform": platform.platform(),
    }

    run_id = hashlib.sha256(
        json.dumps(provenance, sort_keys=True).encode()
    ).hexdigest()

    for record in records:
        record["run_id"] = run_id

    stem = (
        "debug_dice_v6"
        if args.campaign == "debug"
        else "dice_v6"
    )

    output = OUT / f"{stem}.jsonl"

    output.write_text(
        "".join(
            json.dumps(
                record,
                ensure_ascii=False,
                allow_nan=False,
            ) + "\n"
            for record in records
        ),
        encoding="utf-8",
    )

    report = {
        **provenance,
        "run_id": run_id,
        "count": len(records),
        "output_sha256": sha256(output),
        "statuses": {
            record["instance_id"]: record["counterfactual"]["status"]
            for record in records
        },
    }

    (OUT / f"{stem}_audit.json").write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )

    print(
        f"\nÉcrit : outputs/{stem}.jsonl "
        f"et outputs/{stem}_audit.json"
    )

    if any(
        record["counterfactual"]["status"] in TECHNICAL_ERRORS
        for record in records
    ):
        raise SystemExit(
            "Erreur technique à examiner avant de continuer."
        )

    if any(
        record["counterfactual"]["status"] == "search_failure"
        for record in records
    ):
        print(
            "À examiner : DiCE n'a pas trouvé une solution pourtant "
            "atteignable dans le domaine audité."
        )


if __name__ == "__main__":
    main()