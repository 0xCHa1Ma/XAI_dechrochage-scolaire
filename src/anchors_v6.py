

import argparse
import hashlib
import json
import math
from time import monotonic

import alibi
import numpy as np
import pandas as pd

from alibi.explainers import AnchorTabular
from alibi.explainers.anchors.anchor_base import AnchorBaseBeam
from alibi.explainers.anchors.anchor_tabular import TabularSampler

from src.anchor_inputs_v6 import ROOT, OUT, load_inputs, sha256
from src.present_instances_v6 import decode_instances


THRESHOLD = 0.95
BATCH_SIZE = 100
VALIDATION_SAMPLES = 1000
MAX_SECONDS = 180.0

PARAMETERS = {
    "threshold": THRESHOLD,
    "delta": 0.1,
    "tau": 0.15,
    "batch_size": BATCH_SIZE,
    "coverage_samples": 10000,
    "validation_samples": VALIDATION_SAMPLES,
    "max_seconds": MAX_SECONDS,
    "disc_perc": [25, 50, 75],
    "base_seed": 42,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def predicate_mask(discrete, predicates, sampler):
    """Vérifier les conditions exactes utilisées par Alibi."""

    mask = np.ones(len(discrete), dtype=bool)

    for predicate in predicates:
        feature = sampler.enc2feat_idx[predicate]

        if predicate in sampler.cat_lookup:
            mask &= (
                discrete[:, feature]
                == sampler.cat_lookup[predicate]
            )
        else:
            mask &= np.isin(
                discrete[:, feature],
                list(sampler.ord_lookup[predicate]),
            )

    return mask


class CheckedSampler(TabularSampler):
    """Respecter les conditions, y compris les catégories sans support."""

    def perturbation(self, anchor, num_samples):
        unseen = [
            predicate
            for predicate in anchor
            if predicate in self.cat_lookup
            and self.val2idx[
                self.enc2feat_idx[predicate]
            ][self.cat_lookup[predicate]].size == 0
        ]

        supported = tuple(
            predicate
            for predicate in anchor
            if predicate not in unseen
        )

        samples, discrete, _ = super().perturbation(
            supported,
            num_samples,
        )

        for predicate in unseen:
            samples[:, self.enc2feat_idx[predicate]] = (
                self.cat_lookup[predicate]
            )

        if unseen:
            discrete = self.disc.discretize(samples)

        if anchor:
            require(
                predicate_mask(discrete, anchor, self).all(),
                "Un échantillon ne respecte pas les conditions "
                "de sa règle.",
            )

            coverage = float(
                predicate_mask(
                    self.d_train_data,
                    anchor,
                    self,
                ).mean()
            )
        else:
            coverage = -1.0

        return samples, discrete, coverage


class FreshPrecisionBeam(AnchorBaseBeam):
    """Estimer la précision de chaque candidat sur ses propres tirages."""

    def propose_anchors(self, previous_best):
        candidates = super().propose_anchors(previous_best)

        for candidate in candidates:
            self.state["t_idx"][candidate] = set()
            self.state["t_nsamples"][candidate] = 0.0
            self.state["t_positives"][candidate] = 0.0

            self.state["t_covered_true"].pop(candidate, None)
            self.state["t_covered_false"].pop(candidate, None)

        return candidates

    def draw_samples(self, anchors, batch_size):
        return super().draw_samples(
            anchors,
            max(int(batch_size), BATCH_SIZE),
        )

    def get_anchor_metadata(
        self,
        features,
        success,
        batch_size=BATCH_SIZE,
    ):
        result = super().get_anchor_metadata(
            features,
            success,
            batch_size=batch_size,
        )

        prefix = ()
        counts = []

        for position, feature in enumerate(result["feature"]):
            prefix = self._sort(
                prefix + (feature,),
                allow_duplicates=False,
            )

            total = int(self.state["t_nsamples"][prefix])
            positives = int(self.state["t_positives"][prefix])

            require(
                total > 0,
                "Précision calculée sans échantillon conditionnel.",
            )

            # Actualiser après les éventuels tirages supplémentaires.
            result["mean"][position] = positives / total
            result["precision"][position] = positives / total

            counts.append(
                {
                    "samples": total,
                    "positives": positives,
                }
            )

        result["fresh_precision_counts"] = counts
        return result


class CheckedAnchorTabular(AnchorTabular):
    """Conserver la recherche Alibi avec les contrôles du projet."""

    def fit(
        self,
        train_data,
        disc_perc=(25, 50, 75),
        **kwargs,
    ):
        super().fit(
            train_data,
            disc_perc=disc_perc,
            **kwargs,
        )

        original = self.samplers[0]

        sampler = CheckedSampler(
            self._predictor,
            disc_perc,
            self.numerical_features,
            self.categorical_features,
            self.feature_names,
            self.feature_values,
            seed=self.seed,
        )

        self.samplers = [
            sampler.deferred_init(
                original.train_data,
                original.d_train_data,
            )
        ]

        return self

    def explain(self, query, threshold=THRESHOLD):
        require(
            self._fitted,
            "La référence d'Anchors doit être initialisée.",
        )

        for sampler in self.samplers:
            sampler.set_instance_label(query)
            sampler.set_n_covered(0)

        self.instance_label = self.samplers[0].instance_label
        self._build_sampling_lookups(query)

        self.mab = FreshPrecisionBeam(
            self.samplers,
            sample_cache_size=1000,
            cache_margin=100,
        )

        result = self.mab.anchor_beam(
            delta=PARAMETERS["delta"],
            epsilon=PARAMETERS["tau"],
            desired_confidence=threshold,
            beam_size=1,
            min_samples_start=BATCH_SIZE,
            max_anchor_size=None,
            batch_size=BATCH_SIZE,
            coverage_samples=PARAMETERS["coverage_samples"],
            verbose=False,
        )

        return self._build_explanation(
            query,
            result,
            self.instance_label,
            PARAMETERS.copy(),
        )

    def add_names_to_exp(self, explanation):
        # Conserver les identifiants avant leur conversion en noms.
        explanation["encoded_predicates"] = list(
            explanation["feature"]
        )

        super().add_names_to_exp(explanation)


def number_text(value):
    if float(value).is_integer():
        return str(int(value))
    return str(float(value))


def decode_rule(predicates, sampler, adapter, readable_row):
    """Construire les conditions sur les valeurs originales."""

    conditions = []
    names = []

    features = list(
        dict.fromkeys(
            sampler.enc2feat_idx[predicate]
            for predicate in predicates
        )
    )

    for feature in features:
        column = adapter.columns[feature]

        items = [
            predicate
            for predicate in predicates
            if sampler.enc2feat_idx[predicate] == feature
        ]

        if items[0] in sampler.cat_lookup:
            code = int(sampler.cat_lookup[items[0]])

            value = float(
                adapter.category_values[column][code]
            )

            condition = {
                "feature": column,
                "kind": "categorical",
                "value": value,
                "decoded_value": str(readable_row[column]),
            }

            text = f"{column} = {readable_row[column]}"

        else:
            allowed = set(sampler.ord_lookup[items[0]])

            for predicate in items[1:]:
                allowed &= sampler.ord_lookup[predicate]

            require(
                bool(allowed),
                "Conditions numériques contradictoires.",
            )

            lo, hi = min(allowed), max(allowed)

            require(
                allowed == set(range(lo, hi + 1)),
                "Intervalle numérique non contigu.",
            )

            quantiles = (
                sampler.disc.lambdas[feature].keywords["qts"]
            )

            lower = float(quantiles[lo - 1]) if lo else None

            upper = (
                float(quantiles[hi])
                if hi < len(quantiles)
                else None
            )

            condition = {
                "feature": column,
                "kind": "numeric",
                "lower_bound": lower,
                "lower_inclusive": False,
                "upper_bound": upper,
                "upper_inclusive": True,
            }

            text = column

            if lower is not None:
                text = f"{number_text(lower)} < {text}"

            if upper is not None:
                text += f" <= {number_text(upper)}"

            if lower is None and upper is None:
                text += " : toutes valeurs"

        conditions.append(condition)
        names.append(text)

    return {
        "names": names,
        "conditions": conditions,
    }


def raw_rule_mask(frame, conditions):
    """Appliquer les conditions exactes aux données originales."""

    mask = np.ones(len(frame), dtype=bool)

    for condition in conditions:
        values = frame[
            condition["feature"]
        ].to_numpy(dtype=float)

        if condition["kind"] == "categorical":
            mask &= values == condition["value"]

        else:
            if condition["lower_bound"] is not None:
                mask &= values > condition["lower_bound"]

            if condition["upper_bound"] is not None:
                mask &= values <= condition["upper_bound"]

    return mask


def wilson_interval(successes, count):
    """Intervalle indicatif pour la proportion observée."""

    z = 1.959963984540054
    proportion = successes / count
    denominator = 1 + z * z / count

    centre = (
        proportion + z * z / (2 * count)
    ) / denominator

    radius = (
        z
        * math.sqrt(
            proportion * (1 - proportion) / count
            + z * z / (4 * count * count)
        )
        / denominator
    )

    return [
        max(0.0, centre - radius),
        min(1.0, centre + radius),
    ]


def check_unseen_sampling(adapter, cases):
    """Tester une catégorie sans support, sans chercher de règle finale."""

    saved_rng = np.random.get_state()
    checked = 0

    try:
        for item in adapter.novel_categories:
            row = cases.loc[
                cases["instance_id"] == item["instance_ids"][0]
            ].iloc[[0]]

            query = adapter.encode(row)[0]

            engine = CheckedAnchorTabular(
                adapter.predict,
                feature_names=adapter.columns,
                categorical_names=adapter.categorical_names,
                dtype=np.float64,
                seed=42,
            )

            engine.fit(
                adapter.train_encoded.copy(),
                disc_perc=tuple(PARAMETERS["disc_perc"]),
            )

            sampler = engine.samplers[0]
            sampler.set_instance_label(query)
            engine._build_sampling_lookups(query)

            feature_ids = [
                adapter.columns.index(item["variable"]),
                adapter.columns.index("Gender"),
            ]

            predicates = tuple(
                next(
                    predicate
                    for predicate in sampler.cat_lookup
                    if sampler.enc2feat_idx[predicate] == feature
                )
                for feature in feature_ids
            )

            samples, discrete, coverage = sampler.perturbation(
                predicates,
                BATCH_SIZE,
            )

            require(
                predicate_mask(
                    discrete,
                    predicates,
                    sampler,
                ).all()
                and coverage == 0.0,
                "Échec du contrôle de la catégorie "
                "sans support dans le train.",
            )

            adapter.predict(samples)
            checked += 1

    finally:
        np.random.set_state(saved_rng)

    return checked


def generate_anchor(adapter, row, readable_row):
    identifier = str(row["instance_id"])

    seed = int(
        hashlib.sha256(
            f"anchors-v6|42|{identifier}".encode()
        ).hexdigest()[:8],
        16,
    )

    validation_seed = (seed + 1) % (2 ** 32)

    start = monotonic()
    saved_rng = np.random.get_state()

    result = {
        "status": "error",
        "class_explained": str(row["predicted_class"]),
        "seed": seed,
        "validation_seed": validation_seed,
        "threshold": THRESHOLD,
        "precision": None,
        "coverage": None,
        "validation_precision": None,
    }

    deadline = start + MAX_SECONDS

    def predict(values):
        if monotonic() > deadline:
            raise TimeoutError(
                "Budget de calcul du cas dépassé."
            )

        predictions = adapter.predict(values)

        if monotonic() > deadline:
            raise TimeoutError(
                "Budget de calcul du cas dépassé."
            )

        return predictions

    try:
        query = adapter.encode(row.to_frame().T)[0]

        require(
            str(predict(query)[0]) == result["class_explained"],
            "Prédiction du cas incohérente.",
        )

        reference = adapter.train_encoded.copy()

        engine = CheckedAnchorTabular(
            predict,
            feature_names=adapter.columns,
            categorical_names=adapter.categorical_names,
            dtype=np.float64,
            seed=seed,
        )

        engine.fit(
            reference.copy(),
            disc_perc=tuple(PARAMETERS["disc_perc"]),
        )

        explanation = engine.explain(
            query,
            threshold=THRESHOLD,
        )

        sampler = engine.samplers[0]

        predicates = tuple(
            explanation.data["raw"]["encoded_predicates"]
        )

        order = tuple(
            engine.mab.state["t_order"][
                tuple(sorted(predicates))
            ]
        )

        require(
            predicates == order,
            "L'ordre des conditions a changé après la recherche.",
        )

        rule = decode_rule(
            predicates,
            sampler,
            adapter,
            readable_row,
        )

        train_mask = raw_rule_mask(
            adapter.train_raw,
            rule["conditions"],
        )

        require(
            np.array_equal(
                train_mask,
                predicate_mask(
                    sampler.d_train_data,
                    predicates,
                    sampler,
                ),
            ),
            "La règle décodée diffère des conditions "
            "réellement utilisées.",
        )

        require(
            raw_rule_mask(
                row.to_frame().T,
                rule["conditions"],
            )[0]
            and predicate_mask(
                sampler.disc.discretize(
                    query.reshape(1, -1)
                ),
                predicates,
                sampler,
            )[0],
            "La règle ne couvre pas son propre cas.",
        )

        precision = float(explanation.data["precision"])
        coverage = float(explanation.data["coverage"])

        require(
            np.isfinite([precision, coverage]).all()
            and 0 <= precision <= 1
            and 0 <= coverage <= 1,
            "Précision ou couverture invalide.",
        )

        result.update(
            {
                "rule": rule,
                "rule_text": (
                    " AND ".join(rule["names"]) or "TRUE"
                ),
                "length": len(rule["names"]),
                "precision": precision,
                "coverage": coverage,
                "training_matching_count": int(
                    train_mask.sum()
                ),
                "reference_size": len(reference),
                "empirical_train_coverage": float(
                    train_mask.mean()
                ),
                "query_satisfies_rule": True,
                "search_success": bool(
                    explanation.data["raw"].get(
                        "success",
                        False,
                    )
                ),
                "search_precision_counts": (
                    explanation.data["raw"].get(
                        "fresh_precision_counts",
                        [],
                    )
                ),
                "ordered_predicates": list(predicates),
            }
        )

        # Validation sur des tirages frais, avec une graine séparée.
        np.random.seed(validation_seed)
        successes = 0

        for _ in range(VALIDATION_SAMPLES // BATCH_SIZE):
            samples, discrete, _ = sampler.perturbation(
                predicates,
                BATCH_SIZE,
            )

            require(
                predicate_mask(
                    discrete,
                    predicates,
                    sampler,
                ).all(),
                "Échantillon de validation invalide.",
            )

            successes += int(
                np.sum(
                    predict(samples)
                    == result["class_explained"]
                )
            )

        validation_precision = (
            successes / VALIDATION_SAMPLES
        )

        require(
            np.array_equal(
                sampler.train_data,
                reference,
            ),
            "La référence d'Anchors a été modifiée.",
        )

        result.update(
            {
                "validation_samples": VALIDATION_SAMPLES,
                "validation_successes": successes,
                "validation_precision": validation_precision,
                "validation_precision_ci95": wilson_interval(
                    successes,
                    VALIDATION_SAMPLES,
                ),
                "validation_batch_size": BATCH_SIZE,
                "reference_unchanged": True,
                "all_validation_samples_satisfy_rule": True,
                "search_threshold_met": (
                    precision >= THRESHOLD
                ),
                "validation_threshold_met": (
                    validation_precision >= THRESHOLD
                ),
            }
        )

        if not result["search_success"]:
            result["status"] = "search_criterion_not_met"

        elif precision < THRESHOLD:
            result["status"] = "search_precision_below_threshold"

        elif validation_precision < THRESHOLD:
            result["status"] = (
                "validation_precision_below_threshold"
            )

        else:
            result["status"] = "ok"

        result["limitations"] = [
            (
                "Précision sous perturbations synthétiques ; "
                "différente de l'exactitude de classification."
            ),
            (
                "Seuil observé et intervalle de Wilson indicatif ; "
                "aucune garantie de précision en population."
            ),
        ]

        if not train_mask.any():
            result["limitations"].append(
                "Aucune ligne du train ne satisfait cette règle."
            )

    except TimeoutError as error:
        result.update(
            status="time_limit",
            error=str(error),
        )

    except Exception as error:
        result.update(
            status="error",
            error=f"{type(error).__name__}: {error}",
        )

    finally:
        np.random.set_state(saved_rng)

        result["runtime_seconds"] = round(
            monotonic() - start,
            3,
        )

    return result


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--campaign",
        choices=["debug", "final"],
        default="debug",
    )

    args = parser.parse_args()

    require(
        alibi.__version__ == "0.9.6",
        "Utiliser Alibi 0.9.6 dans .venv-legacy.",
    )

    input_audit = json.loads(
        (OUT / "anchor_inputs_audit_v6.json").read_text(
            encoding="utf-8"
        )
    )

    for relative, expected in input_audit["sha256"].items():
        require(
            sha256(ROOT / relative) == expected,
            f"Fichier modifié depuis l'audit Anchors : {relative}",
        )

    adapter, cases, _ = load_inputs()

    dictionary = pd.read_csv(
        ROOT / "data/data_dictionary.csv"
    )
    dictionary["nom"] = dictionary["nom"].str.strip()

    readable, _ = decode_instances(
        cases,
        dictionary.set_index("nom"),
    )
    readable = readable.set_index("instance_id")

    checks = check_unseen_sampling(adapter, cases)

    print(
        f"Contrôle du sampler sans support : "
        f"{checks} catégorie(s), OK.",
        flush=True,
    )

    if args.campaign == "debug":
        subset = cases.iloc[15:]
    else:
        subset = cases.iloc[:15]

    records = []

    for position, (_, row) in enumerate(
        subset.iterrows(),
        start=1,
    ):
        identifier = str(row["instance_id"])

        print(
            f"\n[{position}/{len(subset)}] {identifier} "
            "— recherche en cours...",
            flush=True,
        )

        anchor = generate_anchor(
            adapter,
            row,
            readable.loc[identifier],
        )

        records.append(
            {
                "instance_id": identifier,
                "campaign": args.campaign,
                "predicted_class": str(
                    row["predicted_class"]
                ),
                "anchors": anchor,
            }
        )

        print(
            "Statut :",
            anchor["status"],
            flush=True,
        )

        if "rule_text" in anchor:
            print(
                "Règle :",
                anchor["rule_text"],
                flush=True,
            )

            print(
                f"Précision recherche : "
                f"{anchor['precision']:.3f} ; "
                f"couverture estimée : "
                f"{anchor['coverage']:.4f}",
                flush=True,
            )

            print(
                f"Support train : "
                f"{anchor['training_matching_count']}/"
                f"{anchor['reference_size']}",
                flush=True,
            )

        if anchor.get("validation_precision") is not None:
            low, high = anchor["validation_precision_ci95"]

            print(
                f"Validation : "
                f"{anchor['validation_successes']}/"
                f"{VALIDATION_SAMPLES} = "
                f"{anchor['validation_precision']:.3f} ; "
                f"Wilson indicatif [{low:.3f}, {high:.3f}]",
                flush=True,
            )

        if "error" in anchor:
            print(
                "Détail :",
                anchor["error"],
                flush=True,
            )

    if args.campaign == "debug":
        stem = "debug_anchors_v6"
    else:
        stem = "anchors_v6"

    hashes = input_audit["sha256"].copy()

    hashes["src/anchors_v6.py"] = sha256(
        ROOT / "src/anchors_v6.py"
    )

    hashes["outputs/anchor_inputs_audit_v6.json"] = sha256(
        OUT / "anchor_inputs_audit_v6.json"
    )

    provenance = {
        "campaign": args.campaign,
        "sha256": hashes,
        "parameters": PARAMETERS,
        "alibi_version": alibi.__version__,
        "implementation": (
            "Alibi avec sampler contrôlé "
            "et précision fraîche, v6"
        ),
    }

    run_id = hashlib.sha256(
        json.dumps(
            provenance,
            sort_keys=True,
        ).encode()
    ).hexdigest()

    for record in records:
        record["run_id"] = run_id

    output = OUT / f"{stem}.jsonl"

    output.write_text(
        "".join(
            json.dumps(
                record,
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
            for record in records
        ),
        encoding="utf-8",
    )

    report = {
        **provenance,
        "run_id": run_id,
        "count": len(records),
        "unseen_sampling_checks": checks,
        "output_sha256": sha256(output),
        "statuses": {
            record["instance_id"]: record["anchors"]["status"]
            for record in records
        },
    }

    (OUT / f"{stem}_audit.json").write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        f"\nÉcrit : outputs/{stem}.jsonl "
        f"et outputs/{stem}_audit.json"
    )

    if any(
        record["anchors"]["status"] == "error"
        for record in records
    ):
        raise SystemExit(
            "Erreur technique à examiner "
            "avant la campagne finale."
        )


if __name__ == "__main__":
    main()