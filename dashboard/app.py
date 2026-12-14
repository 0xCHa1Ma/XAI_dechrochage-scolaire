"""XAI Lens — interface de recherche et parcours pédagogiques.

Installation : placer ce fichier dans dashboard/app.py.
Application en lecture seule : aucune API LLM, aucune clé, aucun entraînement.
Les réponses N3 proviennent uniquement des générations finales v6 réellement
présentes ; les FAQ déterministes sont distinctes du protocole expérimental.
L'évaluation du juge est affichée uniquement si le groupe la fournit.
"""
from pathlib import Path
from collections import Counter, defaultdict
import hashlib
import html
import json
import math
import os
import random
import re
from urllib.parse import quote

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
VERSION = "v6"
PALETTE = ("#6C7EE1", "#92B9E3", "#FFC4A4", "#FBA2D0", "#C688EB")
BLUE, SKY, PEACH, PINK, LILAC = PALETTE
CLASSES = {"Dropout": "Abandon des études", "Enrolled": "Toujours inscrit", "Graduate": "Diplômé"}
CLASS_COLORS = {"Dropout": PEACH, "Enrolled": SKY, "Graduate": BLUE}
MODELS = {"qwen": "Qwen", "gpt_oss": "GPT-OSS", "gemini": "Gemini"}
METHODS = {"shap": "SHAP", "anchors": "Anchors", "counterfactual": "DiCE"}
PROFILES = {"etudiant": "Étudiant", "famille": "Famille", "enseignant": "Enseignant"}
CONFIGS = [("N1", None), ("N2", None)] + [("N3", p) for p in PROFILES]
CRITERIA = {"faithfulness": "Fidélité XAI", "hallucination": "Absence d’hallucination", "domain": "Respect du domaine", "profile_fit": "Adaptation au profil", "actionability": "Actionnabilité"}
ROUTES = ["Accueil", "Mon espace", "Laboratoire XAI", "Comparaison & évaluation", "Méthodologie & transparence"]
ROLE_INFO = {
    "etudiant": ("Je suis étudiant", "Comprendre ma situation", "Mes questions, mes possibilités, mon avenir.", BLUE),
    "famille": ("Je suis un proche", "Accompagner un proche", "Comprendre sans culpabiliser ni décider à sa place.", PEACH),
    "enseignant": ("Je suis enseignant", "Préparer un suivi", "Des facteurs explicatifs aux pistes à vérifier.", SKY),
    "research": ("Espace recherche", "Vérifier et comparer", "Explorer les preuves, les résultats et leurs limites.", LILAC),
}
SHORT = {
    "Tuition fees up to date": "Frais de scolarité à jour", "Age at enrollment": "Âge à l’inscription",
    "Curricular units 1st sem (approved)": "Unités validées (S1)", "Curricular units 1st sem (grade)": "Moyenne (S1)",
    "Curricular units 1st sem (evaluations)": "Évaluations (S1)", "Curricular units 1st sem (enrolled)": "Unités inscrites (S1)",
    "Curricular units 1st sem (credited)": "Unités créditées (S1)", "Curricular units 1st sem (without evaluations)": "Unités sans évaluation (S1)",
    "Admission grade": "Note d’admission", "Course": "Formation", "Gender": "Genre", "GDP": "PIB",
    "Application mode": "Mode de candidature", "Application order": "Ordre de candidature", "Debtor": "Statut de débiteur",
    "Scholarship holder": "Bourse d’études", "Marital status": "Situation matrimoniale", "Previous qualification": "Diplôme antérieur",
    "Previous qualification (grade)": "Note du diplôme antérieur", "Nacionality": "Nationalité",
    "Mother's qualification": "Diplôme de la mère", "Father's qualification": "Diplôme du père", "Mother's occupation": "Profession de la mère",
    "Father's occupation": "Profession du père", "Daytime/evening attendance": "Cours de jour/soir", "Displaced": "Étudiant déplacé",
    "Educational special needs": "Besoins éducatifs particuliers", "International": "Étudiant international",
    "Unemployment rate": "Taux de chômage", "Inflation rate": "Taux d’inflation",
}


def esc(x):
    return html.escape(str(x), quote=True)


def number(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (ValueError, TypeError, OverflowError):
        return None


def fr(x, digits=2):
    v = number(x)
    return "—" if v is None else f"{v:,.{digits}f}".replace(",", " ").replace(".", ",")


def pct(x, digits=1):
    v = number(x)
    return "—" if v is None else fr(100 * v, digits) + " %"


def val(x):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "Non renseigné"
    v = number(x)
    if v is not None:
        return str(int(v)) if v.is_integer() else str(v).replace(".", ",")
    return str(x)


def class_label(x):
    return CLASSES.get(x, str(x or "Non renseigné"))


def cfg_label(c):
    return c[0] + (" · " + PROFILES.get(c[1], str(c[1])) if c[1] else "")


def record_key(r):
    return tuple(r.get(k) for k in ("instance_id", "method", "level", "profile", "generator"))


def read_json(path, issues):
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as e:
        issues.append(f"{path.name} : lecture impossible ({type(e).__name__}).")
        return {}


def read_jsonl(path, issues):
    rows = []
    if not path.exists():
        return rows
    try:
        with path.open(encoding="utf-8-sig") as f:
            for i, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                    if not isinstance(obj, dict):
                        raise ValueError("Objet JSON attendu")
                    rows.append(obj)
                except (ValueError, TypeError):
                    issues.append(f"{path.name} : ligne {i} ignorée (JSON incomplet ou invalide).")
    except (OSError, UnicodeError) as e:
        issues.append(f"{path.name} : lecture interrompue ({type(e).__name__}).")
    return rows


def read_csv(path, issues):
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except (OSError, ValueError, UnicodeError) as e:
        issues.append(f"{path.name} : lecture impossible ({type(e).__name__}).")
        return pd.DataFrame()


def build_index(records, ids):
    """Écarter les anciennes générations et les métadonnées incomplètes."""
    expected = {(iid, m, l, p, g) for iid in ids for m in METHODS
                for l, p in CONFIGS for g in MODELS}
    groups = defaultdict(list)
    invalid = 0
    for r in records:
        k = record_key(r)
        if (r.get("prompt_version") != VERSION
                or r.get("campaign") != "final"
                or k not in expected
                or not isinstance(r.get("text"), str)
                or not r["text"].strip()
                or not isinstance(r.get("generation_id"), str)
                or not r["generation_id"]
                or not isinstance(r.get("prompt_sha256"), str)
                or not re.fullmatch(r"[0-9a-f]{64}", r["prompt_sha256"])):
            invalid += 1
            continue
        groups[k].append(r)
    index, conflicts, duplicates = {}, 0, 0
    for k, entries in groups.items():
        duplicates += len(entries) - 1
        # Ne pas choisir arbitrairement entre des réponses ou des prompts différents.
        signatures = {(r["text"], r["generation_id"], r["prompt_sha256"],
                       r.get("model"), r.get("provider"), r.get("temperature"))
                      for r in entries}
        if len(signatures) != 1:
            conflicts += 1
        else:
            index[k] = entries[0]
    return expected, index, invalid, duplicates, conflicts


def normalise_xai(rows, ids, instances, issues):
    """Adapter UNIQUEMENT la structure XAI consolidée v6 à l'interface existante.

    La vraie classe reste réservée à l'affichage du laboratoire de recherche.
    Les données reçues par les générateurs sont exclusivement dans llm_input.
    """
    groups = defaultdict(list)
    for record in rows:
        iid = record.get("instance_id")
        if iid not in ids:
            continue
        payload = record.get("llm_input")
        if not isinstance(payload, dict) or payload.get("instance_id") != iid:
            issues.append(f"{iid} : llm_input absent ou incohérent.")
            continue
        pred = payload.get("prediction", {})
        xai = payload.get("xai", {})
        if not isinstance(pred, dict) or not isinstance(xai, dict):
            issues.append(f"{iid} : structure XAI invalide.")
            continue
        row = instances.loc[instances.instance_id == iid].iloc[0]
        if (pred.get("class") != row.get("predicted_class")
                or record.get("true_class_for_evaluation_only") != row.get("true_class")):
            issues.append(f"{iid} : classe prédite ou vérité terrain incohérente.")
            continue
        probs = pred.get("probabilities", {})
        if not isinstance(probs, dict) or not all(
                number(probs.get(c)) is not None
                and abs(float(probs[c]) - float(row[f"probability_{c}"])) < 1e-8
                for c in CLASSES):
            issues.append(f"{iid} : probabilités XAI différentes du fichier de sélection.")
            continue
        if not all(isinstance(xai.get(name), dict) for name in ("shap", "anchors", "dice")):
            issues.append(f"{iid} : une méthode XAI manque dans llm_input.")
            continue
        groups[iid].append({
            "instance_id": iid,
            "predicted_class": pred["class"],
            "probabilities": probs,
            "shap": xai["shap"],
            "anchors": xai["anchors"],
            "counterfactual": xai["dice"],
        })
    if any(len(entries) != 1 for entries in groups.values()):
        issues.append("Références XAI dupliquées : instances concernées exclues.")
    return {iid: items[0] for iid, items in groups.items() if len(items) == 1}


def load_bundle(out=OUT, root=ROOT, judge_filename=None):
    issues = []
    instances = read_csv(out / "selected_instances.csv", issues)
    needed = {"instance_id", "predicted_class", "true_class"} | {
        f"probability_{c}" for c in CLASSES
    }
    if not needed.issubset(instances.columns):
        issues.append("selected_instances.csv : colonnes obligatoires absentes.")
        instances = pd.DataFrame(columns=sorted(needed))
    if instances.instance_id.duplicated().any():
        issues.append("Identifiants d'instances répétés : première ligne retenue pour la navigation.")
        instances = instances.drop_duplicates("instance_id")
    instances = instances[instances.instance_id.notna()].copy()
    instances["instance_id"] = instances.instance_id.astype(str)
    ids = instances.instance_id.tolist()
    if len(ids) != 15:
        issues.append(f"Sélection finale : {len(ids)}/15 instances ; vérifier les données.")

    records = read_jsonl(out / "llm_generations.jsonl", issues)
    expected, index, invalid, duplicates, conflicts = build_index(records, ids)
    xrows = read_jsonl(out / "xai_explanations.jsonl", issues)
    xindex = normalise_xai(xrows, ids, instances, issues)
    if len(xindex) != len(ids):
        issues.append(f"Référence XAI consolidée : {len(xindex)}/{len(ids)} instances valides.")

    dictionary = read_csv(root / "data" / "data_dictionary.csv", issues)
    descriptions = {str(r["nom"]).strip(): r for r in dictionary.to_dict("records") if "nom" in r}

    # Le juge est produit et géré par une autre personne. L'interface lit son
    # fichier s'il existe, sans lancer de jugement ni inventer de notes.
    candidates = ["judge_scores.jsonl"]
    available_judges = [n for n in candidates if (out / n).exists()]
    selected_judge = (judge_filename if judge_filename in available_judges
                      else available_judges[0] if available_judges else None)
    judges = read_jsonl(out / selected_judge, issues) if selected_judge else []
    judged, unmatched, judge_conflicts = join_judges(index, judges)
    ev = read_json(out / "evaluation_results.json", issues)
    if not isinstance(ev, dict):
        ev = {}
    return {"instances": instances, "ids": ids, "records": records,
            "expected": expected, "index": index, "xindex": xindex,
            "invalid": invalid, "duplicates": duplicates, "conflicts": conflicts,
            "issues": issues, "dictionary": descriptions, "ev": ev,
            "judged": judged, "judge_source": selected_judge,
            "judge_candidates": available_judges, "judge_rows": len(judges),
            "unmatched": unmatched, "judge_conflicts": judge_conflicts,
            "out": out, "root": root}


def evaluation_of(s):
    for key in ("evaluation", "judgement", "judgment", "assessment"):
        if isinstance(s.get(key), dict):
            return s[key]
    return s if isinstance(s.get("scores"), dict) or isinstance(s.get("claims"), list) else {}


def valid_scores(ev):
    scores = ev.get("scores", {})
    if not isinstance(scores, dict):
        return {}
    result = {}
    for criterion in CRITERIA:
        entry = scores.get(criterion)
        v = entry.get("score") if isinstance(entry, dict) else entry
        n = number(v)
        if isinstance(v, bool) or n is None or not 1 <= n <= 5 or not n.is_integer():
            continue
        result[criterion] = {"score": int(n), "reason": str(entry.get("reason", entry.get("justification", ""))) if isinstance(entry, dict) else ""}
    return result


def claims_of(ev):
    cs = ev.get("claims", [])
    if not isinstance(cs, list):
        return []
    result = []
    for c in cs:
        if not isinstance(c, dict):
            continue
        verdict = str(c.get("verdict", "")).lower().strip()
        if verdict not in {"correct", "incorrect", "unverifiable"} or not str(c.get("claim", "")).strip():
            continue
        result.append({"claim": str(c["claim"]), "verdict": verdict, "reason": str(c.get("reason", "")), "severity": c.get("severity"), "serious": c.get("serious_error") is True or c.get("critical") is True})
    return result


def coherence(ev):
    c = Counter(x["verdict"] for x in claims_of(ev))
    n = c["correct"] + c["incorrect"]
    return c["correct"] / n if n else None


def join_judges(index, rows):
    ids, caches = defaultdict(list), defaultdict(list)
    for key, r in index.items():
        if isinstance(r.get("generation_id"), str) and r["generation_id"]:
            ids[r["generation_id"]].append(key)
        if isinstance(r.get("cache_key"), str) and r["cache_key"]:
            caches[r["cache_key"]].append(key)
    groups, unmatched = defaultdict(list), 0
    for s in rows:
        gid = s.get("generation_id")
        ck = s.get("cache_key")
        matched = ids.get(gid, []) if gid else caches.get(ck, []) if ck else []
        if len(matched) != 1:
            unmatched += 1
            continue
        k = matched[0]
        if gid and ck and ck in caches and caches[ck] != [k]:
            unmatched += 1
            continue
        if any(s.get(field) is not None and s[field] != k[i] for i, field in enumerate(("instance_id", "method", "level", "profile", "generator"))):
            unmatched += 1
            continue
        if s.get("prompt_version") is not None and s["prompt_version"] != VERSION:
            unmatched += 1
            continue
        if s.get("blind") is False:
            unmatched += 1
            continue
        ev = evaluation_of(s)
        if not ev or ev.get("validation_error"):
            unmatched += 1
            continue
        # Un score d'un juge déclaré identique au générateur n'est pas indépendant.
        if s.get("judge_model") and s.get("judge_model") == index[k].get("model"):
            unmatched += 1
            continue
        groups[k].append(s)
    result, conflicts = {}, 0
    for k, entries in groups.items():
        signatures = {(json.dumps(evaluation_of(s), sort_keys=True, ensure_ascii=False), s.get("judge_model")) for s in entries}
        if len(signatures) == 1:
            result[k] = entries[0]
        else:
            conflicts += 1
    return result, unmatched, conflicts


def decode_value(name, value, dictionary):
    raw = val(value)
    entry = dictionary.get(name, {})
    codes = str(entry.get("valeurs_possibles", ""))
    v = number(value)
    if v is not None and v.is_integer():
        for part in re.split(r"\s*;\s*", codes):
            match = re.match(r"^\s*(-?\d+)\s*=\s*(.+?)\s*$", part)
            if match and int(match.group(1)) == int(v):
                return match.group(2)
    return raw


def feature_info(feature, dictionary):
    raw = str(feature or "Variable non renseignée")
    prefix, name = raw.split("__", 1) if "__" in raw else ("", raw)
    category = None
    if prefix == "categorical" and "_" in name:
        base, code = name.rsplit("_", 1)
        if number(code) is not None:
            name, category = base, decode_value(base, code, dictionary)
    title = SHORT.get(name, name)
    return name, title + (" = " + category if category is not None else "")


def probabilities(row):
    result = {c: number(row.get(f"probability_{c}")) for c in CLASSES}
    if any(v is None or not 0 <= v <= 1 for v in result.values()):
        return {}
    return result


def anchor_conditions(data):
    """N'exposer que les cinq règles validées pour la présentation."""
    if not isinstance(data, dict) or data.get("validated_for_presentation") is not True:
        return []
    conditions = data.get("rule_conditions", [])
    return [str(item) for item in conditions] if isinstance(conditions, list) else []


def anchor_label(condition, dictionary):
    """Les conditions v6 sont déjà traduites et arrondies pour affichage."""
    return str(condition).replace("<=", "≤").replace(">=", "≥")


def cf_changes(data):
    changes = data.get("changes", {})
    if isinstance(changes, dict):
        return [{"variable": k, "before": v.get("before"), "after": v.get("after")} for k, v in changes.items() if isinstance(v, dict)]
    if isinstance(changes, list):
        return [{"variable": v.get("variable", v.get("feature", v.get("name", "Variable"))), "before": v.get("before", v.get("original_value")), "after": v.get("after", v.get("new_value"))} for v in changes if isinstance(v, dict)]
    return []


def pick_demo(bundle):
    """Premier cas Dropout avec trois profils SHAP/Qwen disponibles ; sans classement de qualité."""
    ids = bundle["ids"]
    for iid in ids:
        row = bundle["instances"].loc[bundle["instances"].instance_id == iid].iloc[0]
        if row.predicted_class == "Dropout" and all((iid, "shap", "N3", p, "qwen") in bundle["index"] for p in PROFILES):
            return iid
    return next((str(r.instance_id) for _, r in bundle["instances"].iterrows() if r.predicted_class == "Dropout"), ids[0] if ids else None)


def faq_answers(profile, row, xai, dictionary, method="shap"):
    """FAQ déterministe issue des fichiers locaux, hors génération LLM."""
    xai = xai or {}
    probs = probabilities(row)
    predicted = class_label(row.get("predicted_class"))
    data = xai.get(method, {})
    lead = "La sortie technique n'est pas disponible pour ce cas ; aucun facteur précis ne peut être confirmé."
    if method == "shap":
        top = data.get("top7", [])
        if top and isinstance(top[0], dict) and number(top[0].get("contribution")) is not None:
            first = top[0]
            name = first.get("variable")
            title = SHORT.get(name, str(name))
            contribution = number(first["contribution"])
            direction = ("augmente" if contribution > 0 else
                         "diminue" if contribution < 0 else "ne modifie pas")
            lead = (f"SHAP place « {title} » au premier rang pour expliquer « "
                    f"{class_label(data.get('class_explained', row.get('predicted_class')))} ». "
                    f"La contribution ({fr(contribution, 4)}) {direction} la probabilité "
                    "décomposée pour cette classe. Cette attribution décrit le modèle, pas une cause réelle.")
    elif method == "anchors":
        conds = anchor_conditions(data)
        if conds:
            lead = ("La règle Anchors retenue associe : "
                    + " ET ".join(anchor_label(c, dictionary) for c in conds)
                    + f". Précision de validation synthétique : {pct(data.get('validation_precision'))}; "
                    + f"couverture estimée : {pct(data.get('estimated_coverage'))}. "
                    + "Ces mesures décrivent la stabilité du modèle et restent sensibles à l'échantillonnage.")
        elif data:
            lead = str(data.get("message", "Aucune règle Anchors validée pour ce cas."))
    else:
        if data.get("status") == "ok" and cf_changes(data):
            lead = ("DiCE a enregistré un scénario hypothétique qui modifie la prédiction "
                    f"de « {predicted} » à « {class_label(data.get('target_class'))} ». "
                    "Ce contraste ne démontre aucun effet causal.")
        elif data.get("status") == "infeasible_under_constraints":
            lead = ("Aucun changement financier autorisé n'atteint la classe cible dans "
                    "le modèle ; cette infaisabilité est limitée à la politique évaluée.")
        elif data:
            lead = "Aucun résultat DiCE vérifié n'est disponible pour cette instance."

    cf = xai.get("counterfactual", {})
    tuition = number(row.get("Tuition fees up to date"))
    if tuition == 0:
        practical = ("Les frais ne sont pas à jour dans ce dossier. Une discussion avec "
                     "le service administratif ou social sur les possibilités de régularisation "
                     "peut être utile selon les ressources disponibles.")
    elif tuition == 1:
        practical = ("Les frais sont déjà à jour dans ce dossier. Il ne faut pas les présenter "
                     "comme un impayé. Un échange sur les besoins pédagogiques reste possible.")
    else:
        practical = "Le statut des frais n'est pas renseigné ; il faut d'abord vérifier la situation."
    if cf.get("status") == "ok" and cf_changes(cf):
        changes = "; ".join(
            f"{SHORT.get(c['variable'], c['variable'])} : "
            f"{decode_value(c['variable'], c['before'], dictionary)} → "
            f"{decode_value(c['variable'], c['after'], dictionary)}"
            for c in cf_changes(cf)
        )
        practical += (f" Le contraste DiCE ({changes}) mène dans le modèle à "
                      f"« {class_label(cf.get('target_class'))} ». "
                      "Il ne constitue pas un conseil ; ne pas reproduire un changement défavorable.")
    elif cf.get("status") == "infeasible_under_constraints":
        practical += (" Aucun scénario n'atteint la cible avec les changements financiers "
                      "autorisés, mais cela n'exclut pas d'autres aides possibles.")

    uncertainty = f"Le modèle prédit « {predicted} » ; il ne détermine pas l'avenir individuel."
    if probs:
        ordered = sorted(probs.values(), reverse=True)
        uncertainty += (f" Score maximal : {pct(ordered[0])}; écart entre les deux premiers "
                        f"scores : {fr((ordered[0]-ordered[1])*100, 2)} points. "
                        "Ces probabilités ne sont ni un verdict ni une garantie individuelle.")
    if profile == "famille":
        return [
            ("Pourquoi cette estimation pour notre proche ?", lead, "Source : " + METHODS.get(method, method)),
            ("Comment pouvons-nous l'accompagner ?", practical + " Écouter ses besoins, lui proposer de l'aide et respecter ses choix.", "Source : instance, DiCE et principes d'accompagnement"),
            ("Faut-il s'inquiéter de son avenir ?", uncertainty + " Mieux vaut en discuter avec votre proche et, avec son accord, un interlocuteur compétent.", "Source : probabilités du modèle"),
        ]
    if profile == "enseignant":
        return [
            ("Sur quels éléments repose cette prédiction ?", lead, "Source : " + METHODS.get(method, method)),
            ("Quels leviers d'accompagnement vérifier ?", practical + " Les résultats du premier semestre sont historiques ; les actions pédagogiques doivent viser les besoins futurs.", "Source : instance, DiCE et théorie du domaine"),
            ("Puis-je utiliser ce résultat pour prendre une décision ?", uncertainty + " La prédiction ne doit pas déterminer seule une décision pédagogique.", "Source : probabilités et limites"),
        ]
    return [
        ("Pourquoi cette prédiction ?", lead, "Source : " + METHODS.get(method, method)),
        ("Qu'est-ce que je peux changer ?", practical + " Tu peux en discuter sans obligation de suivre une recommandation automatique.", "Source : instance, DiCE et principes d'accompagnement"),
        ("Est-ce que cela veut dire que je vais échouer ?", "Non. " + uncertainty + " Ton parcours reste ouvert.", "Source : probabilités du modèle"),
    ]


def paired_keys(judged, comparison, method, profile, paired=True):
    """Sélection appariée : mêmes instances/méthodes/générateurs ou mêmes configurations.

    Pour les niveaux, un profil N3 est fixé ; N1/N2 ne sont jamais dupliqués.
    Pour les LLMs, toutes les configurations peuvent être comparées.
    """
    keys = [k for k, s in judged.items() if (method == "Toutes" or k[1] == method) and set(valid_scores(evaluation_of(s))) == set(CRITERIA)]
    if comparison == "levels":
        keys = [k for k in keys if k[2] != "N3" or k[3] == profile]
        if not paired:
            return keys
        groups = defaultdict(set)
        for k in keys:
            groups[(k[0], k[1], k[4])].add(k[2])
        return [k for k in keys if groups[(k[0], k[1], k[4])] == {"N1", "N2", "N3"}]
    if not paired:
        return keys
    groups = defaultdict(set)
    for k in keys:
        groups[k[:4]].add(k[4])
    return [k for k in keys if groups[k[:4]] == set(MODELS)]


def aggregate_scores(judged, keys, comparison):
    rows = []
    for k in keys:
        ev = evaluation_of(judged[k])
        group = k[2] if comparison == "levels" else MODELS[k[4]]
        for criterion, entry in valid_scores(ev).items():
            rows.append({"Groupe": group, "Critère": CRITERIA[criterion], "Méthode": METHODS[k[1]], "Note": entry["score"]})
    if not rows:
        return pd.DataFrame(columns=["Groupe", "Critère", "Moyenne", "Écart-type", "n"])
    df = pd.DataFrame(rows)
    return df.groupby(["Groupe", "Critère"], sort=False).Note.agg(["mean", "std", "count"]).reset_index().rename(columns={"mean": "Moyenne", "std": "Écart-type", "count": "n"})


# ─────────────────── Interface ───────────────────

# Icônes vectorielles locales : contours uniquement, sans emoji ni police externe.
NAV_PATHS = (
    '<path d="M3 10.5 12 3l9 7.5V21h-6v-7H9v7H3z"/>',
    '<circle cx="12" cy="7.5" r="3.5"/><path d="M4 21v-2a6 6 0 0 1 6-6h4a6 6 0 0 1 6 6v2"/>',
    '<path d="m9 3 5 5-3 3-5-5zM12 10l2 2M8 16h10M4 21h16M15 8a6 6 0 0 1 2 11M7 16v5"/>',
    '<path d="M3 3v18h18M7 17v-5M12 17V7M17 17v-8"/>',
    '<path d="m12 3 8 3v6c0 4-3 7-8 9-5-2-8-5-8-9V6zM9 12l2 2 4-5"/>',
)


def navigation_css():
    rules = []
    for i, paths in enumerate(NAV_PATHS):
        svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" '
               f'fill="none" stroke="{BLUE}" stroke-width="1.7" '
               'stroke-linecap="round" stroke-linejoin="round">' + paths + '</svg>')
        active_svg = svg.replace(BLUE, LILAC)
        selector = f'[data-testid="stSidebar"] .st-key-lens_nav_item_{i} button'
        rules.append(f'{selector}::before {{content:"";display:block;flex:0 0 21px;width:21px;height:21px;margin-right:10px;background:center/contain no-repeat url("data:image/svg+xml,{quote(svg, safe="")}");}}')
        rules.append(f'{selector}[kind="primary"]::before {{background-image:url("data:image/svg+xml,{quote(active_svg, safe="")}");}}')
    return "\n".join(rules)


def style(dark):
    bg, paper, ink, muted, line, soft = ("#14172A", "#20243A", "#F3F4FC", "#B9C2DC", "#3A405D", "#292E49") if dark else ("#FAF9FC", "#FFFFFF", "#252941", "#626A83", "#E2E4F0", "#F0F1FB")
    # La police peut être installée localement. Option hors ligne stricte : désactiver la requête de police.
    font_import = "" if os.environ.get("XAI_LENS_LOCAL_FONT_ONLY") == "1" else "@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');"
    st.markdown(f'''<style>
    {font_import}
    :root {{ --lens-bg:{bg}; --lens-paper:{paper}; --lens-ink:{ink}; --lens-muted:{muted}; --lens-line:{line}; --lens-soft:{soft}; }}
    html, body, .stApp, .stApp p, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp button, .stApp label, .stApp input, .stApp textarea, [data-baseweb="select"], [data-baseweb="tab-list"], [data-testid="stMetricValue"] {{font-family:'Poppins',Arial,sans-serif !important;}}
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {{background:{bg};color:{ink};}}
    [data-testid="stSidebar"] {{background:{paper};border-right:1px solid {line};}}
    [data-testid="stSidebarContent"] {{padding-top:1.5rem;}}
    .stApp [data-testid="stMarkdownContainer"] p, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp label, .stApp [data-testid="stMetricValue"], .stApp [data-testid="stMetricLabel"], .stApp [data-testid="stWidgetLabel"] {{color:{ink};}}
    .stApp [data-testid="stCaptionContainer"] p {{color:{muted};font-size:.77rem;}}
    .stApp [data-testid="stMarkdownContainer"] p {{line-height:1.75;font-size:.92rem;}}
    /* Keep Streamlit's native width calculations intact. Only the page itself has gutters. */
    .main .block-container, [data-testid="stMainBlockContainer"] {{max-width:1550px;padding-top:5.25rem;padding-bottom:3rem;padding-left:clamp(1.25rem,3vw,3.5rem);padding-right:clamp(1.25rem,3vw,3.5rem);box-sizing:border-box;}}
    /* Keep content and focused controls clear of the fixed Streamlit header. */
    [data-testid="stMain"], .main {{scroll-padding-top:5.25rem;}}
    [data-testid="stMainBlockContainer"] > div:first-child {{scroll-margin-top:5.25rem;}}
    /* Do not pad nested stVerticalBlock / border-wrapper children: Streamlit assigns their widths. */
    .stApp [data-testid="stMarkdownContainer"] {{overflow-wrap:break-word;}}
    .stApp [data-testid="stButton"] button {{max-width:100%;box-sizing:border-box;}}
    .st-key-human_technical_control {{margin:4px 0 0;}}
    .st-key-human_technical_control [data-testid="stButton"] button, .st-key-human_lab_control [data-testid="stButton"] button {{width:auto;min-height:40px;padding:8px 18px;font-size:.83rem;}}
    .st-key-human_lab_control {{margin-top:4px;}}
    .st-key-human_lab_control [data-testid="stButton"] button[kind="primary"] {{color:#111733;}}
    .st-key-human_technical_control [data-testid="stButton"] button {{justify-content:flex-start;text-align:left;}}
    .st-key-human_technical_control [data-testid="stButton"] button::before {{content:"";width:15px;height:15px;flex:0 0 15px;border:solid {BLUE};border-width:0 1.7px 1.7px 0;transform:rotate(45deg) scale(.65);margin-right:7px;margin-top:-5px;}}
    .st-key-human_lab_control [data-testid="stButton"] button::after {{content:"→";margin-left:10px;font-size:1rem;}}
    .stApp [data-testid="stProgress"] > div > div > div > div {{background:{BLUE};}}
    .stApp h1 {{font-weight:600;letter-spacing:-.055em;font-size:2.35rem;line-height:1.18;}}
    .stApp h2 {{font-weight:600;letter-spacing:-.04em;font-size:1.55rem;}}
    .stApp h3 {{font-weight:600;letter-spacing:-.025em;font-size:1.1rem;}}
    [data-testid="stVerticalBlockBorderWrapper"], [data-testid="stContainer"] {{border-color:{line};border-radius:16px;}}
    [data-testid="stVerticalBlockBorderWrapper"][style*="border"] {{background:{paper};}}
    [data-testid="stMetric"] {{border-radius:14px;background:{paper};border:1px solid {line};padding:14px 16px;}}
    [data-testid="stMetricValue"] {{font-weight:600;letter-spacing:-.055em;font-size:1.7rem;}}
    .stApp [data-baseweb="select"] > div, .stApp [data-baseweb="input"] > div, .stApp [data-baseweb="base-input"] {{background:{paper};color:{ink};border-color:{line};border-radius:11px;}}
    .stApp button {{border-radius:11px;font-weight:500;}}
    .stApp button[kind="primary"] {{background:{BLUE};border-color:{BLUE};color:#111733;}}
    .stApp button[kind="secondary"] {{background:{paper};border:1px solid {line};color:{ink};}}
    .stApp button:hover {{border-color:{LILAC};}}
    [data-testid="stSidebar"] [data-testid="stButton"] button {{justify-content:flex-start;text-align:left;min-height:44px;padding:9px 13px;border-radius:10px;box-shadow:none;}}
    [data-testid="stSidebar"] [data-testid="stButton"] button p {{text-align:left;font-size:.86rem;line-height:1.45;}}
    [data-testid="stSidebar"] [data-testid="stButton"] button[kind="secondary"] {{background:transparent;border:1px solid transparent;color:{ink};}}
    [data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"] {{background:{soft};border:1px solid {BLUE};color:{ink};}}
    [data-testid="stSidebar"] [data-testid="stButton"] button:hover {{background:{soft};border-color:{LILAC};}}
    [data-testid="stSidebar"] [data-testid="stButton"] button:focus-visible {{outline:2px solid {BLUE};outline-offset:2px;}}

    {navigation_css()}
    .stApp [data-testid="stExpander"] details {{background:{paper};border-color:{line};border-radius:12px;}}
    .stApp [data-testid="stExpander"] summary {{color:{ink};}}
    .lens-brand {{display:flex;align-items:center;gap:12px;margin:2px 0 18px;}}
    .lens-mark {{width:34px;height:34px;border-radius:11px;background:linear-gradient(135deg,{BLUE} 0 50%,{LILAC} 50%);position:relative;flex-shrink:0;}}
    .lens-mark:after {{content:'';position:absolute;inset:8px;border:2px solid white;border-radius:50%;}}
    .lens-wordmark {{font-size:21px;font-weight:700;letter-spacing:-.055em;color:{ink};line-height:1.1;}}
    .lens-brand small {{color:{muted};font-size:10px;letter-spacing:.065em;}}
    .lens-hero {{position:relative;overflow:hidden;padding:38px 38px 34px;border-radius:22px;border:1px solid {line};background:{paper};margin-bottom:20px;}}
    .lens-hero:after {{content:'';width:235px;height:235px;position:absolute;right:-60px;top:-95px;border-radius:45%;background:conic-gradient(from 25deg,{BLUE} 0 20%,{SKY} 20% 40%,{PEACH} 40% 60%,{PINK} 60% 80%,{LILAC} 80%);opacity:.60;transform:rotate(15deg);pointer-events:none;}}
    .lens-kicker {{font-size:10px;font-weight:600;letter-spacing:.16em;color:{muted};text-transform:uppercase;position:relative;z-index:1;}}
    .lens-title {{font-size:clamp(28px,4vw,47px);font-weight:600;letter-spacing:-.055em;line-height:1.14;margin:12px 0 13px;color:{ink};max-width:850px;position:relative;z-index:1;}}
    .lens-sub {{font-size:14px;line-height:1.75;color:{muted};max-width:750px;position:relative;z-index:1;}}
    .lens-strip {{height:5px;border-radius:10px;display:flex;overflow:hidden;margin:16px 0 24px;}}
    .lens-strip span {{flex:1;}}
    .lens-role {{height:152px;position:relative;padding:4px 0;box-sizing:border-box;display:flex;flex-direction:column;align-items:flex-start;}}
    .st-key-home_roles [data-testid="stButton"] button {{width:100% !important;max-width:100%;min-width:0;min-height:54px;padding:8px 10px;font-size:.82rem;line-height:1.35;}}
    .st-key-home_roles [data-testid="stButton"] button p {{font-size:.82rem;line-height:1.35;white-space:normal;overflow-wrap:normal;}}
    .st-key-home_roles [data-testid="stHorizontalBlock"] {{align-items:stretch;}}
    .st-key-home_roles [data-testid="column"], .st-key-home_roles [data-testid="stColumn"] {{min-width:0;}}
    .st-key-home_roles [data-testid="column"] > div, .st-key-home_roles [data-testid="stColumn"] > div {{min-width:0;}}

    .lens-role-index {{display:inline-flex;align-items:center;justify-content:center;width:34px;height:34px;font-size:12px;font-weight:600;border-radius:11px;color:#252941;margin-bottom:12px;}}
    .lens-role-title {{font-size:15px;font-weight:600;letter-spacing:-.025em;color:{ink};margin-bottom:6px;}}
    .lens-role-sub {{font-size:12px;line-height:1.6;color:{muted};}}
    .lens-section {{display:flex;align-items:center;gap:9px;margin:5px 0 14px;color:{ink};font-size:14px;font-weight:600;}}
    .lens-section i {{width:8px;height:8px;border-radius:50%;display:block;flex-shrink:0;}}
    .lens-prob {{margin:14px 0;}}
    .lens-probhead {{display:flex;justify-content:space-between;align-items:baseline;gap:8px;font-size:12px;color:{ink};margin-bottom:7px;}}
    .lens-track {{height:9px;background:{soft};border-radius:9px;overflow:hidden;}}
    .lens-fill {{height:100%;border-radius:9px;transition:width .25s ease;}}
    .lens-note {{font-size:12px;line-height:1.7;color:{muted};}}
    .lens-tag {{display:inline-block;padding:6px 10px;border-radius:7px;background:{soft};color:{ink};font-size:11px;margin:3px 4px 3px 0;}}
    .lens-rule {{padding:10px 12px;border:1px solid {line};border-left:3px solid {LILAC};border-radius:8px;color:{ink};font-size:12px;overflow-wrap:anywhere;}}
    .lens-and {{font-size:10px;font-weight:600;color:{muted};margin:6px 0;text-align:center;}}
    .lens-flow {{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin:15px 0;}}
    .lens-flow span {{border:1px solid {line};border-radius:9px;background:{paper};color:{ink};padding:8px 12px;font-size:12px;}}
    .lens-flow b {{color:{muted};font-size:15px;}}
    .lens-divider {{border-top:1px solid {line};margin:20px 0;}}
    .lens-claim {{border:1px solid {line};border-radius:9px;margin:8px 0;padding:10px 12px;overflow-wrap:anywhere;color:{ink};font-size:12px;}}
    .lens-claim strong {{display:block;font-size:11px;margin-bottom:4px;}}
    .lens-claim em {{color:{muted};display:block;font-style:normal;margin-top:6px;}}
    .lens-footer {{font-size:11px;color:{muted};border-top:1px solid {line};padding-top:17px;margin-top:30px;}}
    @media(max-width:1100px) {{ .st-key-home_roles [data-testid="stHorizontalBlock"] {{flex-wrap:wrap;}} .st-key-home_roles [data-testid="column"], .st-key-home_roles [data-testid="stColumn"] {{flex:1 1 calc(50% - 1rem);min-width:calc(50% - 1rem);}} }}
    @media(max-width:650px) {{ .lens-hero {{padding:24px 20px;}} .lens-hero:after {{width:150px;height:150px;right:-70px;top:-70px;opacity:.38;}} .lens-role {{height:auto;min-height:115px;}} .main .block-container, [data-testid="stMainBlockContainer"] {{padding-left:1rem;padding-right:1rem;}} .st-key-home_roles [data-testid="column"], .st-key-home_roles [data-testid="stColumn"] {{flex:1 1 100%;min-width:100%;}} }}
    @media(prefers-reduced-motion:reduce) {{.lens-fill {{transition:none;}}}}
    </style>''', unsafe_allow_html=True)


def mark():
    st.markdown('<div class="lens-brand"><span class="lens-mark"></span><div><div class="lens-wordmark">xai lens.</div><small>EXPLIQUER · COMPRENDRE · VÉRIFIER</small></div></div>', unsafe_allow_html=True)


def hero(kicker, title, sub):
    st.markdown(f'<div class="lens-hero"><div class="lens-kicker">{esc(kicker)}</div><div class="lens-title">{esc(title)}</div><div class="lens-sub">{esc(sub)}</div></div>', unsafe_allow_html=True)


def section(title, colour=BLUE):
    st.markdown(f'<div class="lens-section"><i style="background:{colour}"></i>{esc(title)}</div>', unsafe_allow_html=True)


def strip():
    st.markdown('<div class="lens-strip">' + ''.join(f'<span style="background:{c}"></span>' for c in PALETTE) + '</div>', unsafe_allow_html=True)


def route_to(page, role=None):
    st.session_state["nav"] = page
    if role in PROFILES:
        st.session_state["profile_value"] = role


def select_state(label, options, stored, widget, fmt=None, horizontal=False, radio=False):
    """Maintient les choix entre les pages, avec un état durable distinct du widget."""
    options = list(options)
    if not options:
        return None
    if st.session_state.get(stored) not in options:
        st.session_state[stored] = options[0]
    st.session_state[widget] = st.session_state[stored]
    def update():
        st.session_state[stored] = st.session_state[widget]
    kwargs = {"key": widget, "on_change": update}
    if fmt:
        kwargs["format_func"] = fmt
    if radio:
        return st.radio(label, options, horizontal=horizontal, **kwargs)
    return st.selectbox(label, options, **kwargs)


def button_route(label, page, key, role=None, primary=False):
    st.button(label, key=key, type="primary" if primary else "secondary", use_container_width=True, on_click=route_to, args=(page, role))


def plot_style(fig, height=320, dark=True):
    ink, grid = ("#F3F4FC", "#3A405D") if dark else ("#252941", "#E2E4F0")
    fig.update_layout(height=height, font=dict(family="Poppins, Arial, sans-serif", color=ink, size=11), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=12, r=12, t=15, b=35), legend_title_text="")
    fig.update_xaxes(gridcolor=grid, zerolinecolor=grid)
    fig.update_yaxes(gridcolor=grid, zerolinecolor=grid)
    return fig


def plot(fig, key, height=320, dark=True):
    st.plotly_chart(plot_style(fig, height, dark), use_container_width=True, config={"displaylogo": False, "responsive": True}, key=key)


def probability_panel(row, research=False):
    probs = probabilities(row)
    st.caption("Classe estimée par le modèle")
    st.subheader(class_label(row.get("predicted_class")))
    if not probs:
        st.info("Probabilités indisponibles ou invalides.")
        return
    for c, v in probs.items():
        st.markdown(f'<div class="lens-prob"><div class="lens-probhead"><span>{esc(class_label(c))}</span><strong>{pct(v,2)}</strong></div><div class="lens-track"><div class="lens-fill" style="background:{CLASS_COLORS[c]};width:{100*v:.4f}%"></div></div></div>', unsafe_allow_html=True)
    ordered = sorted(probs.values(), reverse=True)
    st.markdown(f'<span class="lens-tag">Écart des deux premiers scores : {fr((ordered[0]-ordered[1])*100,2)} pts</span>', unsafe_allow_html=True)
    if ordered[0] < .6:
        st.warning("Prédiction incertaine : score maximal inférieur à 60 % (seuil expérimental).")
    else:
        st.caption("Le seuil expérimental d'incertitude n'est pas franchi ; cela ne garantit pas la fiabilité individuelle.")
    if abs(sum(probs.values()) - 1) > 1e-3:
        st.warning("Les probabilités enregistrées ne totalisent pas 1 ; vérifier la source.")
    if research:
        st.caption("Classe réelle observée (jeu de test) : " + class_label(row.get("true_class")))
        if row.get("true_class") in CLASSES:
            st.caption("Prédiction correcte" if row.get("true_class") == row.get("predicted_class") else "Prédiction différente de la classe réelle")
    st.caption("Les scores du modèle ne sont pas un verdict ni un intervalle de confiance.")


def instance_panel(row, dictionary):
    section("01 — Instance & prédiction", BLUE)
    st.caption(str(row.get("instance_id", "")) + " · après le premier semestre")
    probability_panel(row, research=True)
    with st.expander("Données de l’instance (30 variables)"):
        exclude = {"instance_id", "true_class", "predicted_class", "confidence", "probability_margin", "is_correct", "is_uncertain"}
        keys = [k for k in row.index if k not in exclude and not k.startswith("probability_")]
        rows = [{"Variable": SHORT.get(k, k), "Valeur": decode_value(k, row[k], dictionary), "Valeur brute": val(row[k])} for k in keys]
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        st.caption("Codes catégoriels décodés d'après le dictionnaire, lorsqu'une correspondance est disponible.")


def technical(xai, row, method, dictionary, prefix, dark=True, compact=False):
    """Afficher les trois XAI consolidées sans présenter les échecs comme succès."""
    if not xai:
        st.info("Référence XAI consolidée indisponible pour cette instance.")
        return
    data = xai.get(method, {})
    if not isinstance(data, dict) or not data:
        st.info("Sortie technique non disponible.")
        return
    if xai.get("predicted_class") != row.get("predicted_class"):
        st.error("La classe prédite XAI diffère du fichier de sélection.")
        return
    probs = probabilities(row)
    xp = xai.get("probabilities", {})
    if not probs or not isinstance(xp, dict) or any(
            number(xp.get(k)) is None or abs(probs[k] - float(xp[k])) > 1e-6
            for k in CLASSES):
        st.error("Les probabilités XAI ne correspondent pas aux données de sélection.")
        return

    if method == "shap":
        st.caption("Classe expliquée : " + class_label(data.get("class_explained")))
        items = []
        for item in data.get("top7", []):
            if not isinstance(item, dict):
                continue
            contribution = number(item.get("contribution"))
            name = item.get("variable")
            if contribution is None or not isinstance(name, str):
                continue
            items.append({
                "Variable": SHORT.get(name, name),
                "Contribution": contribution,
                "Nom technique": name,
                "Valeur de l'étudiant": str(item.get("readable_value", decode_value(name, item.get("original_value"), dictionary))),
            })
        rest = number(data.get("other_contribution_sum"))
        baseline = number(data.get("base_value"))
        if rest is not None:
            items.append({"Variable": "Autres (somme)", "Contribution": rest,
                          "Nom technique": "Somme des 23 autres contributions",
                          "Valeur de l'étudiant": "—"})
        if not items or baseline is None:
            st.info("Contributions SHAP incomplètes.")
            return
        predicted = data.get("class_explained")
        value = probs.get(predicted)
        reconstructed = baseline + sum(item["Contribution"] for item in items)
        if value is None or abs(value - reconstructed) > 1e-6:
            st.error("Échec du contrôle d'additivité SHAP. Vérifier les fichiers sources.")
            return
        st.caption(f"Base SHAP : {fr(baseline,4)} · Somme reconstruite : {fr(reconstructed,4)} · Probabilité du modèle : {pct(value,2)}")
        df = pd.DataFrame(items)
        shortened = [name if len(name) <= (23 if compact else 36)
                     else name[:(21 if compact else 34)] + "…" for name in df.Variable]
        fig = go.Figure(go.Bar(
            x=df.Contribution, y=list(range(len(df))), orientation="h",
            marker_color=[PEACH if x > 0 else SKY if x < 0 else LILAC for x in df.Contribution],
            customdata=df[["Variable", "Nom technique", "Valeur de l'étudiant"]].values,
            hovertemplate="%{customdata[0]}<br>%{customdata[1]}<br>Valeur : %{customdata[2]}<br>Contribution : %{x:.6f}<extra></extra>",
        ))
        fig.update_yaxes(tickmode="array", tickvals=list(range(len(df))),
                         ticktext=shortened, autorange="reversed", automargin=True, showgrid=False)
        fig.update_xaxes(title="Contribution à la probabilité prédite", zeroline=True)
        plot(fig, prefix + "_shap", height=350 if compact else 370, dark=dark)
        st.caption("Pêche : augmente la probabilité de la classe expliquée ; bleu : la diminue. Ce ne sont pas des causes prouvées.")
        if data.get("unseen_categories"):
            st.warning("Au moins une catégorie de cette instance était absente des catégories d'entraînement de l'encodeur ; interprétation prudente.")
        with st.expander("Valeurs exactes et noms de variables"):
            st.dataframe(df, hide_index=True, use_container_width=True)

    elif method == "anchors":
        status = data.get("status", "unknown")
        st.caption("Statut Anchors : " + str(status))
        support = data.get("training_support")
        coverage = number(data.get("estimated_coverage"))
        search = number(data.get("search_precision"))
        validation = number(data.get("validation_precision"))
        if status != "validated_for_presentation" or data.get("validated_for_presentation") is not True:
            st.warning(str(data.get("message", "Aucune règle Anchors validée pour cette instance.")))
            if status == "insufficient_support":
                st.error("Support nul : cette règle ne correspond à aucun étudiant de l'ensemble d'entraînement.")
            if status == "search_criterion_not_met":
                st.error("Alibi n'a pas trouvé de règle atteignant le seuil de précision de 0,95.")
            for warning in data.get("warnings", []):
                st.caption(str(warning))
            st.caption(f"Précision recherche : {pct(search,2)} · Validation synthétique : {pct(validation,2)} · Couverture estimée : {pct(coverage,2)} · Support train : {val(support)}/3096")
            st.caption("Candidat non présenté comme une règle explicative validée ; conditions techniques conservées dans les résultats bruts.")
            return
        conditions = anchor_conditions(data)
        if not conditions:
            st.error("Statut de validation incohérent : aucune condition de règle disponible.")
            return
        st.caption("Règle conjointe retenue — toutes les conditions")
        for i, condition in enumerate(conditions):
            if i:
                st.markdown('<div class="lens-and">ET</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="lens-rule">{esc(anchor_label(condition, dictionary))}</div>', unsafe_allow_html=True)
        a, b = st.columns(2)
        a.metric("Précision validation synthétique", pct(validation, 2))
        b.metric("Couverture estimée", pct(coverage, 2))
        st.caption(f"Précision Alibi pendant la recherche : {pct(search,2)} · Accord train descriptif : {pct(data.get('training_agreement'),2)} · Support train : {val(support)}/3096")
        st.warning("Les estimations Anchors dépendent du protocole d'échantillonnage et ont montré une sensibilité à la taille des lots. Validation empirique sur le train non indépendante.")
        for warning in data.get("warnings", []):
            st.caption(str(warning))
        st.caption(str(data.get("rounding_note", "Seuils arrondis uniquement pour affichage.")))

    else:
        st.caption("Recherche contrefactuelle DiCE : méthode aléatoire sous contraintes")
        allowed = data.get("permitted_features", [])
        st.caption("Variables autorisées : " + (
            ", ".join(SHORT.get(k, k) for k in allowed) if allowed else "aucun changement autorisé"))
        st.caption("Classe cible : " + class_label(data.get("target_class")))
        changes = cf_changes(data)
        status = data.get("status")
        if status != "ok" or not changes:
            if status == "infeasible_under_constraints":
                st.info("Aucun changement financier autorisé ne permet d'atteindre la classe cible dans le modèle. Ce constat est limité aux contraintes étudiées.")
            else:
                st.warning("Aucun contrefactuel DiCE vérifié enregistré pour cette instance.")
            st.caption("Statut : " + val(status))
            if data.get("reason_if_unavailable"):
                st.caption(str(data["reason_if_unavailable"]))
            return
        st.markdown(f'<div class="lens-flow"><span>{esc(class_label(row.get("predicted_class")))}</span><b>→</b><span>{esc(class_label(data.get("target_class")))}</span></div>', unsafe_allow_html=True)
        rows = [{"Variable": SHORT.get(c["variable"], c["variable"]),
                 "Avant": decode_value(c["variable"], c["before"], dictionary),
                 "Après": decode_value(c["variable"], c["after"], dictionary)}
                for c in changes]
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        after = data.get("probabilities_after")
        if isinstance(after, dict) and all(number(after.get(c)) is not None for c in CLASSES):
            st.markdown("**Probabilités du contrefactuel vérifié**")
            for c in CLASSES:
                st.caption(class_label(c) + " : " + pct(after[c], 2))
            if data.get("is_uncertain_after") is True:
                st.warning("La nouvelle prédiction reste incertaine : probabilité maximale inférieure à 60 %.")
        if data.get("target_class") == "Dropout":
            st.warning("Contraste défavorable exigé par le protocole : ne pas reproduire ce changement. Il ne constitue pas un conseil.")
        st.caption("Une modification de la prédiction n'établit aucun effet causal sur la trajectoire réelle.")


def answer_panel(record, research=True, metadata=True):
    if record is None:
        st.info("Explication non encore disponible pour cette combinaison.")
        return
    if metadata:
        st.caption((record.get("model") or MODELS.get(record.get("generator"), "LLM")) + " · " + str(record.get("prompt_version", "—")))
    # Le texte d'origine est affiché sans correction manuelle, sans HTML actif.
    st.markdown(record.get("text", ""), unsafe_allow_html=False)
    if research and metadata:
        st.caption(f"{len(record['text'].split())} mots · {val(record.get('total_tokens'))} tokens déclarés · {val(record.get('temperature'))} de température")
    if not research:
        st.caption("Texte généré par un LLM, susceptible de contenir des erreurs. Il ne constitue pas un conseil individuel validé.")


def serious_errors(ev, claims):
    explicit = next((ev[k] for k in ("serious_errors", "critical_errors", "erreurs_graves", "grave_errors") if k in ev), None)
    marked = [c["claim"] for c in claims if c.get("serious") or str(c.get("severity", "")).lower() in ("grave", "serious", "critical", "severe")]
    if explicit is None and not marked:
        return "Non renseignées par le juge ; les affirmations incorrectes ne sont pas automatiquement qualifiées de graves.", []
    if isinstance(explicit, list):
        marked.extend(str(x.get("claim", x.get("error", x))) if isinstance(x, dict) else str(x) for x in explicit)
    elif isinstance(explicit, str) and explicit.strip():
        marked.append(explicit)
    if isinstance(explicit, int) and not isinstance(explicit, bool):
        return f"Nombre déclaré par le juge : {explicit}.", list(dict.fromkeys(marked))
    if isinstance(explicit, bool):
        return "Erreur grave signalée." if explicit else "Aucune erreur grave signalée.", list(dict.fromkeys(marked))
    return ("Erreurs graves signalées." if marked else "Aucune erreur grave signalée dans le champ dédié."), list(dict.fromkeys(marked))


def judge_panel(score, record=None):
    if not record:
        st.info("L'explication n'a pas encore été générée.")
        return
    if score is None:
        st.info("Évaluation indépendante en attente ou non reliée à cette génération.")
        st.caption("Aucune note n'est estimée par l'interface.")
        return
    ev = evaluation_of(score)
    scores = valid_scores(ev)
    claims = claims_of(ev)
    st.caption("Juge : " + str(score.get("judge_model", "identifiant non renseigné")))
    if score.get("blind") is not True:
        st.caption("Statut de l'évaluation à l'aveugle non renseigné ; à vérifier dans le protocole.")
    for k, title in CRITERIA.items():
        entry = scores.get(k)
        if not entry:
            st.caption(title + " : note indisponible")
            continue
        st.markdown(f'<div class="lens-probhead"><span>{esc(title)}</span><strong>{entry["score"]}/5</strong></div><div class="lens-track"><div class="lens-fill" style="width:{20*entry["score"]}%;background:{LILAC}"></div></div>', unsafe_allow_html=True)
        if entry["reason"]:
            with st.expander("Justification · " + title):
                st.write(entry["reason"])
    co = coherence(ev)
    st.metric("Cohérence factuelle", pct(co, 1))
    counts = Counter(c["verdict"] for c in claims)
    st.caption(f"{counts['correct']} correctes · {counts['incorrect']} incorrectes · {counts['unverifiable']} non vérifiables. Cohérence = correctes / (correctes + incorrectes).")
    if claims:
        with st.expander("Affirmations vérifiées", expanded=bool(counts['incorrect'])):
            labels = {"correct": "Correcte", "incorrect": "Incorrecte", "unverifiable": "Non vérifiable"}
            cols = {"correct": SKY, "incorrect": PINK, "unverifiable": LILAC}
            for c in claims:
                v = c["verdict"]
                st.markdown(f'<div class="lens-claim" style="border-left:3px solid {cols[v]}"><strong>{labels[v]}</strong>{esc(c["claim"])}<em>{esc(c["reason"])}</em></div>', unsafe_allow_html=True)
    else:
        st.caption("Aucune affirmation valide enregistrée.")
    title, errors = serious_errors(ev, claims)
    st.caption("Erreurs graves : " + title)
    if errors:
        for error in errors:
            st.warning(error)


def filters(bundle, prefix, levels=True):
    cols = st.columns(4 if levels else 3)
    with cols[0]:
        iid = select_state("Instance (jeu de test)", bundle["ids"], "case_value", prefix+"_instance")
    with cols[1]:
        method = select_state("Méthode XAI", METHODS, "method_value", prefix+"_method", METHODS.get)
    with cols[2]:
        generator = select_state("LLM générateur", MODELS, "generator_value", prefix+"_generator", MODELS.get)
    level = st.session_state.get("level_value", "N3")
    if levels:
        with cols[3]:
            level = select_state("Niveau de démocratisation", ["N1", "N2", "N3"], "level_value", prefix+"_level")
    profile = st.session_state.get("profile_value", "etudiant")
    if not levels or level == "N3":
        profile = select_state("Profil N3", PROFILES, "profile_value", prefix+"_profile", PROFILES.get, horizontal=True, radio=True)
    return iid, method, generator, level, profile


def get_row(bundle, iid):
    return bundle["instances"].loc[bundle["instances"].instance_id == iid].iloc[0]


def landing(bundle):
    hero("MASTER 1 INFORMATIQUE · UNIVERSITÉ SORBONNE PARIS NORD", "L’IA expliquée à chacun.", "Une même prédiction peut être lue de plusieurs façons. Explorez comment trois méthodes d’explicabilité et trois modèles de langage rendent une estimation de décrochage compréhensible, sans perdre les faits qui la fondent.")
    strip()
    st.subheader("Quel regard souhaitez-vous porter sur la prédiction ?")
    st.caption("Choisissez un parcours de démonstration ou ouvrez le laboratoire scientifique.")
    with st.container(key="home_roles"):
        for i, (col, (role, info)) in enumerate(zip(st.columns(4), ROLE_INFO.items()), 1):
            title, action, desc, colour = info
            with col:
                with st.container(border=True):
                    st.markdown(f'<div class="lens-role"><span class="lens-role-index" style="background:{colour}">{i:02d}</span><div class="lens-role-title">{esc(title)}</div><div class="lens-role-sub">{esc(desc)}</div></div>', unsafe_allow_html=True)
                    button_route(action, "Laboratoire XAI" if role == "research" else "Mon espace", "home_"+role, role, primary=role=="research")
    st.divider()
    with st.container(border=True):
        section("Un projet, une démarche", LILAC)
        st.markdown("**Prédire → expliquer → reformuler → vérifier**")
        st.write("À partir des données d'étudiants du supérieur, un modèle produit une prédiction. SHAP, Anchors et DiCE en décrivent différents aspects. Les LLMs reformulent ces résultats ; un juge indépendant en examine la fidélité.")
        st.caption("Prototype pédagogique de recherche, sans décision individuelle automatisée.")
        done, total = len(bundle["index"]), len(bundle["expected"])
        if total and done == total:
            st.caption(f"Corpus expérimental : {done} explications générées selon le protocole {VERSION}.")
        else:
            st.caption(f"Corpus expérimental : {done} explications enregistrées sur {total} prévues.")
        st.button("Découvrir la méthodologie", key="home_method", on_click=route_to, args=("Méthodologie & transparence", None))


def human_space(bundle):
    role = select_state("Votre perspective", PROFILES, "profile_value", "human_role", PROFILES.get, horizontal=True, radio=True)
    title, sub = {
        "etudiant": ("Comprendre mon parcours.", "Découvrir les facteurs de l’estimation et les possibilités d’accompagnement, sans réduire son avenir à un score."),
        "famille": ("Accompagner, sans décider à sa place.", "Une lecture adaptée aux proches pour mieux comprendre la situation et respecter l’autonomie de l’étudiant."),
        "enseignant": ("Comprendre pour mieux accompagner.", "Des explications contextualisées pour ouvrir un dialogue pédagogique, en gardant les limites du modèle à l’esprit."),
    }[role]
    hero("MON ESPACE / " + PROFILES[role].upper(), title, sub)
    # Le cas choisi reste identique lorsque l'on change de perspective ou d'espace.
    with st.expander("Paramètres de la démonstration", expanded=False):
        a,b,c = st.columns(3)
        with a:
            iid = select_state("Cas de test", bundle["ids"], "case_value", "human_instance")
        with b:
            method = select_state("Source explicative", METHODS, "method_value", "human_method", METHODS.get)
        with c:
            generator = select_state("Générateur de texte", MODELS, "generator_value", "human_generator", MODELS.get)
        st.caption("N3 est utilisé dans l'espace destinataire. Le choix du générateur ou de la méthode est conservé dans le laboratoire.")
    row = get_row(bundle, iid)
    xai = bundle["xindex"].get(iid)
    record = bundle["index"].get((iid, method, "N3", role, generator))
    strip()
    st.caption(f"PARCOURS FICTIF · CAMILLE (PRÉNOM D'EMPRUNT) · INSTANCE {iid} · APRÈS LE PREMIER SEMESTRE")
    age = val(row.get("Age at enrollment"))
    course = decode_value("Course", row.get("Course"), bundle["dictionary"])
    st.write(f"Le personnage fictif Camille est construit à partir d'une instance du jeu de test. Âge à l'inscription : {age} ; formation : {course}. La prédiction reste la même dans les trois perspectives.")
    a,b = st.columns([.85,1.55], gap="large")
    with a:
        with st.container(border=True):
            section("01 — Ce que dit le modèle", BLUE)
            probability_panel(row)
            st.markdown('<div class="lens-note">Une estimation peut être utile pour ouvrir une conversation, jamais pour imposer un résultat ou une décision.</div>', unsafe_allow_html=True)
    with b:
        with st.container(border=True):
            section("02 — Votre explication", LILAC)
            st.caption(f"Perspective : {PROFILES[role]} · explication N3 enregistrée")
            answer_panel(record, research=False)
            if not record:
                st.caption("Les autres configurations éventuellement disponibles peuvent être choisies dans les paramètres de démonstration.")
    st.subheader("03 — Vos questions")
    st.caption("Réponses pédagogiques préparées à partir des données locales, hors des 675 générations. Aucun appel à un LLM.")
    for i, (question, answer, source) in enumerate(faq_answers(role, row, xai, bundle["dictionary"], method)):
        with st.expander(question, expanded=i==0):
            st.write(answer)
            st.caption(source)
    with st.container(key="human_technical_control"):
        opened = st.session_state.get("human_technical_open", False)
        label = "Masquer les éléments techniques" if opened else "Voir les éléments techniques"
        if st.button(label, key="human_technical_button", use_container_width=False):
            st.session_state["human_technical_open"] = not opened
            st.rerun()
    if st.session_state.get("human_technical_open", False):
        with st.container(border=True):
            technical(xai, row, method, bundle["dictionary"], "human", dark=False)
    with st.container(key="human_lab_control"):
        st.button("Ouvrir le laboratoire XAI", key="human_lab", type="primary", use_container_width=False, on_click=route_to, args=("Laboratoire XAI", None))


def research_lab(bundle):
    hero("LABORATOIRE / ANALYSE LOCALE", "Même cas. Quatre lectures.", "Le poste de travail scientifique rassemble la prédiction, les preuves techniques, le texte du LLM et son évaluation indépendante. Modifiez une condition expérimentale à la fois.")
    iid, method, generator, level, profile = filters(bundle, "lab", levels=True)
    row = get_row(bundle, iid)
    xai = bundle["xindex"].get(iid)
    key = (iid, method, level, profile if level == "N3" else None, generator)
    record, judged = bundle["index"].get(key), bundle["judged"].get(key)
    st.caption(f"{iid}  /  {METHODS[method]}  /  {MODELS[generator]}  /  {cfg_label((level, key[3]))}")
    view = st.radio("Disposition", ["Côte à côte (4 colonnes)", "Lecture confort (2 × 2)"], horizontal=True, key="lab_layout")
    def p1(): instance_panel(row, bundle["dictionary"])
    def p2():
        section("02 — Explication technique", SKY)
        technical(xai, row, method, bundle["dictionary"], "lab", dark=True, compact=view.startswith("Côte"))
    def p3():
        section("03 — Explication démocratisée", LILAC)
        answer_panel(record)
    def p4():
        section("04 — Évaluation du juge", PINK)
        judge_panel(judged, record)
    panels = [p1,p2,p3,p4]
    if view.startswith("Côte"):
        for col, panel in zip(st.columns([1,1.15,1.35,1.1], gap="medium"), panels):
            with col:
                with st.container(border=True):
                    panel()
    else:
        for group in (panels[:2],panels[2:]):
            for col,panel in zip(st.columns(2, gap="large"),group):
                with col:
                    with st.container(border=True):
                        panel()
    st.divider()
    a,b = st.columns(2)
    with a: button_route("Comparer cette explication", "Comparaison & évaluation", "lab_compare")
    with b: button_route("Voir le parcours destinataire", "Mon espace", "lab_human")


def comparison_levels(bundle, iid, method, generator, profile):
    st.subheader("L’effet de l’ajout de contexte")
    st.caption("Instance, méthode et générateur constants. N3 ajoute le profil choisi ; aucune amélioration de qualité n'est présumée.")
    descriptions = [("N1", None, "Socle technique", SKY), ("N2", None, "+ Théorie du domaine", LILAC), ("N3", profile, "+ Profil destinataire", PINK)]
    for col, (level,p,desc,colour) in zip(st.columns(3,gap="medium"), descriptions):
        with col:
            with st.container(border=True):
                section(level + " · " + desc, colour)
                k = (iid,method,level,p,generator)
                answer_panel(bundle["index"].get(k))
                s = bundle["judged"].get(k)
                if s:
                    if st.toggle("Évaluation de cette réponse", key="compare_judge_" + level):
                        judge_panel(s, bundle["index"].get(k))
    st.caption("N1 et N2 sont généraux ; le profil n'intervient que dans N3.")


def perspectives(bundle, iid, method, generator):
    st.subheader("Trois destinataires, mêmes faits")
    row = get_row(bundle, iid)
    st.caption(f"Classe estimée : {class_label(row.get('predicted_class'))} · Instance {iid} · {METHODS[method]} · {MODELS[generator]}")
    for col,p,colour in zip(st.columns(3,gap="medium"), PROFILES, (BLUE,PEACH,SKY)):
        with col:
            with st.container(border=True):
                section(PROFILES[p], colour)
                answer_panel(bundle["index"].get((iid,method,"N3",p,generator)), research=False)
    st.info("À observer : le vocabulaire, le ton et les pistes d'accompagnement peuvent changer ; la classe prédite, les probabilités et les faits techniques doivent rester identiques.")


def blind_comparison(bundle, iid, method, profile):
    st.subheader("Comparer les réponses sans afficher leur provenance")
    cfg = st.selectbox("Configuration commune", CONFIGS, index=2, format_func=cfg_label, key="blind_cfg")
    # Ordre stable par configuration : ne dépend pas de la qualité des textes.
    order = list(MODELS)
    random.Random(f"{iid}|{method}|{cfg}").shuffle(order)
    reveal = st.checkbox("Révéler les générateurs", key="blind_reveal")
    for col,g,letter,colour in zip(st.columns(3), order, "ABC", (SKY,LILAC,PINK)):
        with col:
            with st.container(border=True):
                section(MODELS[g] if reveal else "Réponse " + letter, colour)
                answer_panel(bundle["index"].get((iid,method,cfg[0],cfg[1],g)), research=False, metadata=False)
    st.caption("Exercice de lecture à l'aveugle, distinct du protocole du LLM-juge. Le texte peut lui-même révéler son auteur ; aucune anonymisation parfaite n'est garantie.")


def aggregate_view(bundle):
    st.subheader("Résultats agrégés du juge")
    if not bundle["judged"]:
        st.info("L'évaluation indépendante est en attente de votre groupe ; aucune note n'est simulée.")
        st.caption("Fichier de lecture prévu : outputs/judge_scores.jsonl, lié aux generation_id de la campagne finale. Le juge est géré séparément.")
        return
    st.caption(f"Source : {bundle['judge_source']} · {len(bundle['judged'])} évaluations reliées sur {len(bundle['index'])} générations disponibles.")
    st.caption("Ces notes sont une borne haute : la validation humaine et le test de sensibilité (Méthodologie → Protocole & limites) montrent que le juge rate des erreurs fines.")
    if bundle["unmatched"] or bundle["judge_conflicts"]:
        st.warning(f"{bundle['unmatched']} lignes non reliées/invalides et {bundle['judge_conflicts']} identifiants en conflit exclus.")
    models = sorted({str(s.get("judge_model")) for s in bundle["judged"].values() if s.get("judge_model")})
    if len(models) > 1:
        st.error("Plusieurs modèles juges sont déclarés dans ce fichier. Agrégation désactivée : le protocole exige un seul juge.")
        return
    if not models:
        st.caption("Identifiant du juge absent des métadonnées ; l'indépendance reste à vérifier.")
    mode = st.radio("Comparaison", ["Niveaux N1 / N2 / N3", "LLMs générateurs"], horizontal=True, key="agg_type")
    comparison = "levels" if mode.startswith("Niveaux") else "models"
    a,b,c = st.columns(3)
    with a:
        method = st.selectbox("Méthode", ["Toutes"]+list(METHODS), format_func=lambda x: METHODS.get(x,x), key="agg_method")
    with b:
        profile = st.selectbox("Profil N3 de référence", list(PROFILES), format_func=PROFILES.get, disabled=comparison=="models", key="agg_profile")
    with c:
        paired = st.checkbox("Cas appariés uniquement", value=True, key="agg_paired")
    keys = paired_keys(bundle["judged"], comparison, method, profile, paired)
    st.caption("Seules les évaluations avec cinq notes valides sont incluses. " + ("Un profil N3 fixé pour comparer les niveaux sans tripler N1/N2. " if comparison=="levels" else "Comparaison des LLMs sur les mêmes configurations si l'appariement est activé. ") + "Les écarts-types sont descriptifs (échantillon) ; n = nombre d'explications par groupe.")
    agg = aggregate_scores(bundle["judged"], keys, comparison)
    if agg.empty:
        st.info("Pas encore assez d'évaluations complètes pour cette sélection. Désactiver l'appariement pour explorer les résultats disponibles, sans conclure à une supériorité.")
        return
    colours = dict(zip(["N1","N2","N3"] if comparison=="levels" else list(MODELS.values()), (SKY,BLUE,LILAC)))
    chart_data = agg.copy(); chart_data["ET graphique"] = chart_data["Écart-type"].fillna(0)
    fig = px.bar(chart_data, x="Critère", y="Moyenne", color="Groupe", barmode="group", error_y="ET graphique", hover_data={"n": True, "Écart-type": ":.3f", "ET graphique":False}, color_discrete_map=colours)
    fig.update_yaxes(range=[0,5.3], title="Note moyenne / 5")
    fig.update_xaxes(tickangle=-20, title="")
    plot(fig,"agg_bars",height=390)
    st.dataframe(agg.round(3),hide_index=True,use_container_width=True)
    co_rows=[]
    for k in keys:
        ev=evaluation_of(bundle["judged"][k]); value=coherence(ev)
        if value is not None:
            co_rows.append({"Groupe": k[2] if comparison=="levels" else MODELS[k[4]], "Cohérence":value})
    if co_rows:
        co=pd.DataFrame(co_rows).groupby("Groupe").Cohérence.agg(["mean","std","count"]).reset_index().rename(columns={"mean":"Moyenne","std":"Écart-type","count":"n"})
        st.markdown("**Cohérence factuelle (moyenne par explication)**")
        st.dataframe(co.round(4),hide_index=True,use_container_width=True)
    else:
        st.caption("Cohérence non calculable : aucune affirmation vérifiable.")
    st.download_button("Exporter les statistiques de cette vue (CSV)", agg.to_csv(index=False).encode("utf-8-sig"), file_name="xai_lens_statistiques.csv", mime="text/csv", key="agg_export")
    st.caption("Statistiques descriptives ; ne pas interpréter les écarts comme des effets causaux ou des différences significatives sans analyse adaptée.")


def fidelity_view(bundle, iid, method, generator, profile):
    st.subheader("Laboratoire de fidélité")
    st.write("Une reformulation fluide peut être inexacte. La vérification se fait par rapport à la source technique, affirmation par affirmation.")
    level = st.radio("Niveau de la réponse à vérifier", ["N1","N2","N3"], index=2, horizontal=True, key="fidelity_level")
    key=(iid,method,level,profile if level=="N3" else None,generator)
    row=get_row(bundle,iid)
    a,b=st.columns([1,1.15],gap="large")
    with a:
        with st.container(border=True):
            section("Référence technique", SKY)
            technical(bundle["xindex"].get(iid),row,method,bundle["dictionary"],"fidelity")
    with b:
        with st.container(border=True):
            section("Réponse et vérification", LILAC)
            r=bundle["index"].get(key)
            answer_panel(r)
            judge_panel(bundle["judged"].get(key),r)
    st.divider()
    st.markdown("**Exercice pédagogique : repérer une altération**")
    # Démonstration déterministe fondée sur une condition réellement enregistrée.
    anchors=(bundle["xindex"].get(iid) or {}).get("anchors",{})
    condition=next((x for x in anchor_conditions(anchors) if any(op in x for op in ("≤", "≥", "<=", ">="))),None)
    if condition:
        original=anchor_label(condition,bundle["dictionary"])
        altered=(original.replace("≤", ">", 1) if "≤" in original
                 else original.replace("≥", "<", 1) if "≥" in original
                 else original.replace("<=", ">", 1) if "<=" in original
                 else original.replace(">=", "<", 1))
        st.caption("Exemple construit pour la démonstration (pas une sortie de LLM ni une note du juge).")
        a,b=st.columns(2)
        a.code(original,language=None)
        b.code(altered,language=None)
        choice=st.radio("Quelle formulation respecte la condition source ?",["Choisir…","A — à gauche","B — à droite"],key="fidelity_quiz_"+iid)
        if choice.startswith("A"):
            st.success("Correct : la borne et son sens sont conservés.")
        elif choice.startswith("B"):
            st.warning("La seconde formulation inverse le sens de la condition. Une modification minime du texte peut changer la règle.")
    else:
        st.caption("Aucune condition avec borne inclusive disponible dans ce cas pour cet exercice.")


def comparison_page(bundle):
    hero("COMPARAISON / ÉVALUATION", "Comparer sans présumer.", "Mesurer l’apport du contexte et du profil, confronter les réponses et vérifier les affirmations à l’aide du juge indépendant.")
    iid,method,generator,_,profile=filters(bundle,"compare",levels=False)
    # Radio plutôt que tabs : seule la vue choisie est calculée/rendue.
    view=st.radio("Vue",["N1 → N2 → N3","Perspectives","LLMs à l’aveugle","Synthèse du juge","Fidélité"],horizontal=True,key="compare_view")
    if view=="N1 → N2 → N3": comparison_levels(bundle,iid,method,generator,profile)
    elif view=="Perspectives": perspectives(bundle,iid,method,generator)
    elif view=="LLMs à l’aveugle": blind_comparison(bundle,iid,method,profile)
    elif view=="Synthèse du juge": aggregate_view(bundle)
    else: fidelity_view(bundle,iid,method,generator,profile)


def model_view(bundle):
    ev=bundle["ev"]
    st.subheader("Le modèle prédictif")
    st.caption("Résultats enregistrés dans evaluation_results.json ; prédiction après le premier semestre.")
    a,b,c,d=st.columns(4)
    a.metric("Modèle retenu",str(ev.get("modele","—")))
    b.metric("Exactitude test",pct(ev.get("accuracy_test"),2))
    c.metric("F1 macro test",fr(ev.get("f1_macro_test"),3))
    d.metric("Rappel Dropout",pct(ev.get("rappel_test_par_classe",{}).get("Dropout") if isinstance(ev.get("rappel_test_par_classe"),dict) else None,2))
    a,b=st.columns(2)
    with a:
        recall=ev.get("rappel_test_par_classe",{})
        if isinstance(recall,dict) and recall:
            vals=[(class_label(k),number(v),CLASS_COLORS.get(k,BLUE)) for k,v in recall.items() if number(v) is not None]
            if vals:
                fig=go.Figure(go.Bar(x=[v[0] for v in vals],y=[v[1] for v in vals],marker_color=[v[2] for v in vals],text=[pct(v[1],1) for v in vals],textposition="outside"));fig.update_yaxes(range=[0,1.12],tickformat=".0%",title="Rappel")
                plot(fig,"model_recall",height=310)
        st.caption("Le rappel est la proportion d'exemples d'une classe réelle correctement identifiés.")
    with b:
        matrix=ev.get("matrice_confusion_test")
        if isinstance(matrix,list) and len(matrix)==3 and all(isinstance(r,list) and len(r)==3 for r in matrix):
            fig=go.Figure(go.Heatmap(z=matrix,x=list(CLASSES),y=list(CLASSES),colorscale=[[0,"#20243A"],[1,LILAC]],text=matrix,texttemplate="%{text}",hovertemplate="Réel : %{y}<br>Prédit : %{x}<br>Nombre : %{z}<extra></extra>"));fig.update_yaxes(autorange="reversed",title="Classe réelle");fig.update_xaxes(title="Classe prédite")
            plot(fig,"model_matrix",height=310)
    comp=read_csv(bundle["out"]/"model_comparison.csv",[])
    if {"modele","f1_macro_moyenne_folds"}.issubset(comp.columns):
        st.markdown("**Comparaison des modèles en validation croisée**")
        ordered=comp.sort_values("f1_macro_moyenne_folds",ascending=False)
        fig=px.bar(ordered,x="f1_macro_moyenne_folds",y="modele",orientation="h",color_discrete_sequence=[BLUE]);fig.update_yaxes(autorange="reversed",title="");fig.update_xaxes(title="F1 macro moyen",range=[0,1])
        plot(fig,"model_comparison",height=350)
        with st.expander("Tableau source"):
            st.dataframe(comp,hide_index=True,use_container_width=True)
    with st.expander("Hyperparamètres retenus"):
        st.json(ev.get("meilleurs_parametres",{}))


def domain_view(bundle):
    st.subheader("Théorie du domaine")
    st.write("Une variable utile à la prédiction n'est pas nécessairement un levier d'action. Les catégories ci-dessous proviennent du fichier produit par le projet.")
    df=read_csv(bundle["out"]/"domain_theory.csv",[])
    if df.empty:
        obj=read_json(bundle["out"]/"domain_theory.json",[])
        if isinstance(obj,list): df=pd.DataFrame(obj)
        elif isinstance(obj,dict):
            if isinstance(obj.get("variables"),list): df=pd.DataFrame(obj["variables"])
            elif obj and all(isinstance(v,dict) for v in obj.values()): df=pd.DataFrame([{"variable":k,**v} for k,v in obj.items()])
    if df.empty:
        st.info("Fichier de théorie du domaine absent ou non reconnu.")
        return
    status=next((c for c in df.columns if c.lower().strip() in ("statut","status","actionability","actionnabilite","actionnabilité","actionnable")),None)
    if not status:
        status=next((c for c in df.columns if "statut" in c.lower() or "actionnabil" in c.lower()),None)
    if status:
        counts=df[status].fillna("Non renseigné").astype(str).value_counts().rename_axis("Statut").reset_index(name="Variables")
        a,b=st.columns([.8,1.2])
        with a:
            fig=px.pie(counts,names="Statut",values="Variables",hole=.65,color_discrete_sequence=list(PALETTE));fig.update_traces(textinfo="value",hovertemplate="%{label} : %{value}<extra></extra>")
            plot(fig,"domain_donut",height=310)
        with b:
            for _,r in counts.iterrows():
                st.metric(str(r.Statut),int(r.Variables))
        selected=st.multiselect("Filtrer les statuts",counts.Statut.tolist(),default=counts.Statut.tolist(),key="domain_status")
        df=df[df[status].fillna("Non renseigné").astype(str).isin(selected)]
    search=st.text_input("Rechercher une variable ou une justification",key="domain_search")
    if search:
        df=df[df.astype(str).apply(lambda r:r.str.contains(search,case=False,regex=False).any(),axis=1)]
    st.dataframe(df,hide_index=True,use_container_width=True)
    st.caption("Le statut immuable/non actionnable interdit de présenter cette caractéristique comme une intervention à entreprendre. Les variables conditionnelles exigent une vérification du contexte.")


def provenance_view(bundle):
    st.subheader("Traçabilité de la campagne")
    done,total=len(bundle["index"]),len(bundle["expected"])
    a,b,c,d=st.columns(4)
    a.metric("Générations uniques",f"{done}/{total}")
    b.metric("Manquantes",total-done)
    c.metric("Doublons",bundle["duplicates"])
    d.metric("Lignes invalides",bundle["invalid"])
    st.progress(done/max(total,1),text=f"Complétude du corpus final {VERSION}")
    if bundle["conflicts"]: st.warning(f"{bundle['conflicts']} combinaisons contradictoires exclues.")
    if bundle["issues"]:
        with st.expander("Alertes de lecture",expanded=True):
            for issue in bundle["issues"]: st.write(issue)
    ids=bundle["ids"]
    matrix=[[sum(k[0]==iid and k[1]==m for k in bundle["index"]) for m in METHODS] for iid in ids]
    if ids:
        fig=go.Figure(go.Heatmap(z=matrix,x=list(METHODS.values()),y=ids,zmin=0,zmax=15,colorscale=[[0,"#20243A"],[.5,SKY],[1,LILAC]],text=matrix,texttemplate="%{text}/15",hovertemplate="%{y} · %{x}<br>%{z}/15<extra></extra>"));fig.update_yaxes(autorange="reversed")
        plot(fig,"provenance_heatmap",height=max(350,28*len(ids)+80))
    rows=[]
    for k,r in bundle["index"].items():
        rows.append({"Instance":k[0],"Méthode":METHODS[k[1]],"Niveau":k[2],"Profil":PROFILES.get(k[3],"Général"),"LLM":MODELS[k[4]],"Modèle":r.get("model"),"Fournisseur":r.get("provider"),"Version":r.get("prompt_version"),"Température":r.get("temperature"),"Date":r.get("timestamp"),"Tokens":number(r.get("total_tokens")),"Latence (s)":number(r.get("latency_seconds")),"Identifiant":r.get("generation_id")})
    if rows:
        df=pd.DataFrame(rows)
        st.markdown("**Coût opérationnel observé (réponses enregistrées)**")
        agg=df.groupby("LLM").agg(Explications=("LLM","size"),Tokens_déclarés=("Tokens",lambda s:s.sum(min_count=1)),Latence_moyenne_s=("Latence (s)","mean")).reset_index()
        st.dataframe(agg.round(2),hide_index=True,use_container_width=True)
        st.caption("Les tokens et latences des réponses sauvegardées ne représentent pas nécessairement toute la consommation API (échecs, retries et quotas peuvent différer).")
        with st.expander("Métadonnées des générations"):
            st.dataframe(df,hide_index=True,use_container_width=True)
            st.download_button("Exporter les métadonnées (CSV)",df.to_csv(index=False).encode("utf-8-sig"),file_name="xai_lens_metadonnees.csv",mime="text/csv",key="meta_export")
    st.markdown("**Sources lues**")
    for filename in ("selected_instances.csv", "xai_explanations.jsonl", "anchors_llm.jsonl",
                     "shap_v6.jsonl", "dice_v6.jsonl", "llm_generations.jsonl",
                     "domain_theory.csv", "evaluation_results.json",
                     bundle["judge_source"] or "judge_scores.jsonl"):
        path=bundle["out"]/filename
        if path.exists():
            try:
                digest=hashlib.sha256(path.read_bytes()).hexdigest()
                st.caption(f"{filename} · SHA-256 {digest[:16]}… · {path.stat().st_size:,} octets")
            except OSError:
                st.caption(filename+" · empreinte indisponible")
        else: st.caption(filename+" · absent")
    st.caption("Empreintes des fichiers au moment de la lecture, utiles pour comparer les versions. Ce n'est pas une preuve rétrospective de l'identité des prompts transmis.")


JUDGE_DIR = OUT / "judge"
SENSITIVITY_TARGETS = {"hallucination": ("Facteur inventé", "absence_hallucination"),
                       "theorie": ("Conseil impossible (âge, nationalité)", "respect_theorie_domaine"),
                       "certitude": ("Prédiction présentée comme certaine", "fidelite"),
                       "inversion": ("Sens d'influence inversés", "fidelite"),
                       "chiffre": ("Probabilité remplacée par 91 %", "fidelite")}


def judge_validation_section():
    """Validation du juge (étape 8.5) : lit les fichiers produits par src.human_validation,
    src.judge_sensitivity et la relecture manuelle. N'affiche rien d'inventé."""
    agreement = JUDGE_DIR / "annotation" / "agreement.csv"
    if agreement.exists():
        st.markdown("**Validation humaine** : 30 explications (10 par méthode, graine 42), notées séparément par "
                    "deux membres du groupe sans voir les notes du juge. Kappa de Cohen pondéré (quadratique).")
        st.dataframe(pd.read_csv(agreement), hide_index=True, use_container_width=True)
        st.caption("Kappa nul ou non défini : la note du juge (ou d'une annotatrice) est constante sur les 30 textes, "
                   "l'accord n'est alors pas mesurable. « juge - humaines » positif : juge plus indulgent.")
    else:
        st.caption("Validation humaine : fichier outputs/judge/annotation/agreement.csv absent.")

    sensitivity = JUDGE_DIR / "sensitivity.jsonl"
    rows = [r for r in read_jsonl(sensitivity, []) if r.get("valide")] if sensitivity.exists() else []
    originals = {r["generation_id"]: r for r in rows if r["piege"] == "original"}
    if originals:
        table = []
        for trap, (label, criterion) in SENSITIVITY_TARGETS.items():
            trapped = [r for r in rows if r["piege"] == trap and r["generation_id"] in originals]
            if not trapped:
                continue
            drops = [originals[r["generation_id"]][criterion] - r[criterion] for r in trapped]
            graves = [r["nb_erreurs_graves"] > originals[r["generation_id"]]["nb_erreurs_graves"] for r in trapped]
            table.append({"Erreur placée exprès": label, "Critère visé": criterion, "Textes": len(trapped),
                          "Note baissée (≥ 1 point)": sum(d >= 1 for d in drops),
                          "Signalée seulement en erreur grave": sum(g and d < 1 for d, g in zip(drops, graves)),
                          "Baisse moyenne": round(sum(drops) / len(drops), 2)})
        st.markdown("**Test de sensibilité** : erreurs connues insérées dans un texte par configuration.")
        st.dataframe(pd.DataFrame(table), hide_index=True, use_container_width=True)

    reviewed = JUDGE_DIR / "analysis" / "3_incorrect_claims_reviewed.csv"
    if reviewed.exists():
        verdicts = pd.read_csv(reviewed)["verdict (relecture manuelle)"].astype(str)
        real = int(verdicts.str.startswith("Vraie").sum())
        st.markdown(f"**Relecture manuelle des affirmations marquées incorrectes** : {real} vraies erreurs "
                    f"sur {len(verdicts)} alertes du juge ({len(verdicts) - real} fausses alertes).")

    st.info("Lecture : le juge repère les ajouts grossiers (facteur inventé, conseil impossible) mais rate des "
            "altérations fines des faits (chiffre, signe, certitude). Ses notes, presque toujours à 5, sont donc "
            "une borne haute de la qualité des explications.")


def methodology(bundle):
    hero("MÉTHODOLOGIE / TRANSPARENCE", "La preuve avant la conclusion.", "Documenter le modèle, les connaissances métier, les conditions expérimentales et les limites, pour rendre le projet reproductible.")
    view=st.radio("Vue",["Modèle prédictif","Théorie du domaine","Campagne & provenance","Protocole & limites"],horizontal=True,key="method_view")
    if view=="Modèle prédictif": model_view(bundle)
    elif view=="Théorie du domaine": domain_view(bundle)
    elif view=="Campagne & provenance": provenance_view(bundle)
    else:
        section("Protocole expérimental",BLUE)
        st.markdown("**15 instances × 3 méthodes × 5 configurations × 3 générateurs = 675 générations.**")
        st.markdown("**N1** : modèle, instance, prédiction, XAI.  \n**N2** : N1 + théorie du domaine.  \n**N3** : N2 + profil du destinataire.")
        st.write("Les trois cas de mise au point sont distincts des 15 cas finaux. Les générations précédentes ne sont pas mélangées avec la campagne actuelle.")
        section("Évaluation indépendante",LILAC)
        st.write("Le protocole impose un juge distinct des générateurs, à contexte vierge et à l'aveugle, évaluant les explications par rapport aux références objectives. Les cinq notes sont sur 5. La cohérence est calculée à partir des affirmations vérifiables. Juge utilisé : mistral-small-latest (Mistral AI), température 0, prompt prompts/judge_system_v2.txt ; référence reconstruite par src.prompt_builder (niveau N2) ; ni le générateur ni le niveau ne sont transmis.")
        judge_validation_section()
        section("Limites et responsabilité",PEACH)
        st.write("Les attributions SHAP ne démontrent pas une causalité. Anchors : 5 règles satisfont les critères descriptifs de présentation ; les autres restent non validées et les précisions dépendent du sampler. DiCE : 4 contrefactuels vérifiés, 11 cibles inatteignables dans le domaine financier retenu. Les LLMs peuvent halluciner ; la qualité du juge n'est pas garantie par son indépendance.")
        st.write("Prototype de recherche : pas de collecte de nouveaux dossiers, pas de compte étudiant, pas d'authentification réelle et aucune décision automatisée. Les modes destinataires sont des perspectives de démonstration, pas des permissions d'accès. Ne pas déployer publiquement les dossiers ou traces sans vérification de confidentialité et autorisation appropriée.")
        st.caption("Interface locale : aucun appel à un LLM. La police Poppins est chargée depuis le navigateur si disponible ; définir XAI_LENS_LOCAL_FONT_ONLY=1 pour désactiver le chargement externe et utiliser la police installée localement ou Arial.")


def main():
    st.set_page_config(page_title="XAI Lens — Comprendre l’IA",page_icon="◈",layout="wide",initial_sidebar_state="expanded")
    # Lecture à chaque interaction : les nouveaux enregistrements apparaissent sans redémarrage.
    # Pas de st.cache_data, pour ne pas exposer de dossiers dans un cache partagé.
    available=[n for n in ("judge_scores.jsonl",) if (OUT/n).exists()]
    bundle=load_bundle(judge_filename=st.session_state.get("judge_file"))
    st.session_state.setdefault("nav","Accueil")
    st.session_state.setdefault("profile_value","etudiant")
    st.session_state.setdefault("method_value","shap")
    st.session_state.setdefault("generator_value","qwen")
    st.session_state.setdefault("level_value","N3")
    st.session_state.setdefault("case_value",pick_demo(bundle))
    with st.sidebar:
        mark()
        page = st.session_state["nav"]
        if page not in ROUTES:
            page = "Accueil"
            st.session_state["nav"] = page
        dark = page in ROUTES[2:]
        style(dark)
        for index, destination in enumerate(ROUTES):
            with st.container(key=f"lens_nav_item_{index}"):
                st.button(
                    destination,
                    key=f"lens_nav_{index}",
                    type="primary" if destination == page else "secondary",
                    use_container_width=True,
                    on_click=route_to,
                    args=(destination,),
                )
        if len(available)>1 and dark:
            st.selectbox("Fichier du juge",available,key="judge_file")
    # Styles injectés dans le contenu principal pour s'appliquer également à toute l'interface.
    if not bundle["ids"]:
        hero("XAI LENS", "Les données sont nécessaires.", "Placez cette application dans dashboard/app.py, à côté du dossier outputs de votre projet.")
        for issue in bundle["issues"]: st.warning(issue)
        st.stop()
    if page=="Accueil": landing(bundle)
    elif page=="Mon espace": human_space(bundle)
    elif page=="Laboratoire XAI": research_lab(bundle)
    elif page=="Comparaison & évaluation": comparison_page(bundle)
    else: methodology(bundle)
    st.markdown('<div class="lens-footer">XAI Lens &nbsp; / &nbsp; Projet universitaire de recherche · UCI Predict Students’ Dropout and Academic Success (CC BY 4.0) · Aucune décision individuelle automatisée.</div>',unsafe_allow_html=True)


if __name__ == "__main__":
    main()
