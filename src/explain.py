"""Generate SHAP, Anchors and DiCE explanations for the fixed held-out cases."""
from __future__ import annotations
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from src.data_pipeline import X_train, y_train

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
LABELS = ["Dropout", "Enrolled", "Graduate"]
# Attributs codés à décoder/présenter avec prudence. Le dictionnaire reste la référence.
CATEGORICAL = ["Marital status", "Application mode", "Course", "Daytime/evening attendance",
"Previous qualification", "Nacionality", "Mother's qualification", "Father's qualification",
"Mother's occupation", "Father's occupation", "Displaced", "Educational special needs", "Debtor",
"Tuition fees up to date", "Gender", "Scholarship holder", "International", "Application order"]
ACTIONABLE = ["Tuition fees up to date"]

def jsonable(value):
    if isinstance(value, (np.integer,)): return int(value)
    if isinstance(value, (np.floating,)): return float(value)
    if isinstance(value, np.ndarray): return value.tolist()
    return str(value)

def main(
    input_filename="selected_instances.csv",
    output_filename="xai_explanations.jsonl"
):
    model = joblib.load(OUT / "model.joblib")
    raw_df = pd.read_csv(ROOT / "data/data.csv", sep=";")
    raw_df.columns = raw_df.columns.str.strip()

    future = [
        c for c in raw_df.columns
        if c.startswith("Curricular units 2nd sem")
    ]
    train = X_train.copy()
    assert len(train) == 3096
    assert train.index.equals(y_train.index)

    print("Nombre d'instances de référence :", len(train))

    np.random.seed(42)

    selected = pd.read_csv(OUT / input_filename)
    meta = {"instance_id", "true_class", "predicted_class", "confidence", "probability_margin", "is_correct", "is_uncertain", *[f"probability_{c}" for c in LABELS]}
    features = [c for c in selected.columns if c not in meta]
    X = selected[features]
    transformed_train = model.named_steps["preprocessing"].transform(train[features])
    transformed_x = model.named_steps["preprocessing"].transform(X)

    # SHAP attend des données numériques denses; le prétraitement peut produire
    # une matrice creuse ou un tableau de type object.
    if hasattr(transformed_train, "toarray"):
        transformed_train = transformed_train.toarray()
    transformed_train = np.asarray(transformed_train, dtype=np.float64)

    if hasattr(transformed_x, "toarray"):
        transformed_x = transformed_x.toarray()
    transformed_x = np.asarray(transformed_x, dtype=np.float64)

    names = model.named_steps["preprocessing"].get_feature_names_out()
    explainer = None
    try:
        import shap
        explainer = shap.TreeExplainer(model.named_steps["model"])
        values = explainer.shap_values(transformed_x)
    except Exception as exc:
        raise RuntimeError("SHAP TreeExplainer a échoué; vérifiez shap/sklearn et documentez l'échec.") from exc
    # Normalise les conventions SHAP multiclasse: [n, features, classes] ou liste par classe.
    if isinstance(values, list):
        by_class = np.stack(values, axis=-1)
    else:
        by_class = np.asarray(values)
        if by_class.ndim == 2: by_class = by_class[:, :, None]
        if by_class.shape[1] != len(names) and by_class.shape[2] == len(names): by_class = np.transpose(by_class, (0, 2, 1))
    records = []
    for i, row in X.iterrows():
        pos = X.index.get_loc(i)
        pred = str(selected.iloc[pos]["predicted_class"])
        class_index = LABELS.index(pred)
        vals = by_class[pos, :, class_index]
        top = np.argsort(np.abs(vals))[::-1][:7]
        attribution = [{"feature": str(names[j]), "value": float(transformed_x[pos, j]), "contribution": float(vals[j])} for j in top]
                # Anchors via Alibi; une erreur est enregistrée, pas remplacée par une règle inventée.
        anchor = {"status": "unavailable"}
        try:
            from alibi.explainers import AnchorTabular

            categorical_features = [c for c in CATEGORICAL if c in features]
            anchor_train = train[features].copy()
            category_maps = {}
            categorical_names = {}

            # Anchors attend des catégories encodées de 0 à n-1,
            # pas les codes d'origine tels que 171 ou 9853.
            for column in categorical_features:
                categories = sorted(train[column].dropna().unique().tolist())
                to_index = {value: index for index, value in enumerate(categories)}
                category_maps[column] = to_index
                categorical_names[features.index(column)] = [
                    str(value) for value in categories
                ]
                anchor_train[column] = train[column].map(to_index).astype(int)

            def anchor_predict(values):
                frame = pd.DataFrame(values, columns=features)
                for column, to_index in category_maps.items():
                    from_index = {
                        index: value for value, index in to_index.items()
                    }
                    indices = frame[column].round().astype(int)
                    frame[column] = indices.map(from_index)
                return model.predict(frame)

            ae = AnchorTabular(
                anchor_predict,
                feature_names=features,
                categorical_names=categorical_names,
            )
            ae.fit(
                anchor_train.to_numpy(dtype=float),
                disc_perc=(25, 50, 75),
            )

            anchor_row = row[features].copy()
            for column, to_index in category_maps.items():
                anchor_row[column] = to_index[anchor_row[column]]

            result = ae.explain(
                anchor_row.to_numpy(dtype=float),
                threshold=0.95,
            )

            result_data = result.data
            anchor = {
                "status": "ok",
                "rule": result_data.get("raw", result_data.get("anchor", [])),
                "precision": float(result_data["precision"]),
                "coverage": float(result_data["coverage"]),
            }
        except Exception as exc:
            anchor = {
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
            }
                # DiCE random search requires integer class labels; adapter preserves the fitted pipeline.
        desired = 2 if pred != "Graduate" else 0
        actionable_features = [c for c in ACTIONABLE if c in features]
        counterfactual = {
            "status": "not_found_under_current_constraints",
            "target_class": LABELS[desired],
            "actionable_features": actionable_features,
            "reason": "DiCE n'a pas trouve de contrefactuel avec la configuration actuelle."
        }
        try:
            import dice_ml
            from sklearn.base import BaseEstimator, ClassifierMixin

            class EncodedEstimator(ClassifierMixin, BaseEstimator):
                def __init__(self, fitted, columns):
                    self.fitted = fitted
                    self.columns = columns

                def predict(self, data):
                    labels = self.fitted.predict(pd.DataFrame(data, columns=self.columns))
                    return np.array([LABELS.index(str(x)) for x in labels])

                def predict_proba(self, data):
                    return self.fitted.predict_proba(pd.DataFrame(data, columns=self.columns))

            train_frame = train[features].copy()
            train_frame["Target"] = y_train.map(
                {"Dropout": 0, "Enrolled": 1, "Graduate": 2}
            )
            continuous = [c for c in features if c not in CATEGORICAL]

            d = dice_ml.Data(
                dataframe=train_frame,
                continuous_features=continuous,
                outcome_name="Target"
            )
            m = dice_ml.Model(
                model=EncodedEstimator(model, features),
                backend="sklearn"
            )
            dice = dice_ml.Dice(d, m, method="random")

            cf = dice.generate_counterfactuals(
                X.iloc[[pos]],
                total_CFs=1,
                desired_class=desired,
                features_to_vary=actionable_features,
                random_seed=42
            )

            examples = getattr(cf, "cf_examples_list", [])
            cf_df = examples[0].final_cfs_df if examples else None

            if cf_df is not None and not cf_df.empty:
                cf_row = cf_df.iloc[0]
                cf_values = {
                    c: jsonable(cf_row[c])
                    for c in features
                    if c in cf_df.columns
                }
                changes = {
                    c: {
                        "before": jsonable(row[c]),
                        "after": jsonable(cf_row[c])
                    }
                    for c in actionable_features
                    if c in cf_df.columns and cf_row[c] != row[c]
                }
                counterfactual = {
                    "status": "ok",
                    "target_class": LABELS[desired],
                    "actionable_features": actionable_features,
                    "counterfactual": cf_values,
                    "changes": changes
                }

        except Exception as exc:
            message = str(exc)
            no_result = (
                type(exc).__name__ == "UserConfigValidationException"
                or "No counterfactuals found" in message
            )
            if no_result:
                counterfactual = {
                    "status": "not_found_under_current_constraints",
                    "target_class": LABELS[desired],
                    "actionable_features": actionable_features,
                    "reason": "DiCE n'a pas trouve de contrefactuel avec la configuration actuelle."
                }
            else:
                counterfactual = {
                    "status": "error",
                    "target_class": LABELS[desired],
                    "actionable_features": actionable_features,
                    "error": f"{type(exc).__name__}: {message}"
                }
            {
             "status": "infeasible_under_constraints",
             "target_class": LABELS[desired],
             "actionable_features": [c for c in ACTIONABLE if c in features],
             "reason": "Le seul changement autorisé ne permet pas d’obtenir la classe cible."
            }
        record = {"instance_id": str(selected.iloc[pos]["instance_id"]), "true_class": str(selected.iloc[pos]["true_class"]), "predicted_class": pred, "probabilities": {c: float(selected.iloc[pos][f"probability_{c}"]) for c in LABELS}, "shap": {"class_explained": pred, "top7": attribution, "other_contribution_sum": float(np.sum(vals) - sum(v["contribution"] for v in attribution))}, "anchors": anchor, "counterfactual": counterfactual}
        records.append(record)
    OUT.mkdir(exist_ok=True)
    with (OUT / output_filename).open("w", encoding="utf-8") as f:
        for r in records:
         f.write(json.dumps(r, ensure_ascii=False, default=jsonable) + "\n")
    print(f"Écrit {len(records)} cas dans {OUT / output_filename}")
if __name__ == "__main__": main()
