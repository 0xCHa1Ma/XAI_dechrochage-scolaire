"""Étape 8 — LLM-juge indépendant (Mistral) pour les 675 explications v6.

Contraintes du sujet (section 8.1) :
1. autre modèle, autre famille, autre fournisseur que les générateurs ;
2. contexte vierge : chaque appel ne contient que 2 messages (system + user) ;
3. à l'aveugle : le prompt contient la référence, le destinataire et le texte,
   jamais le LLM générateur ni le niveau (ils restent dans le fichier) ;
4. contre une référence : x, h(x), sortie XAI et théorie du domaine, reconstruites
   avec src.prompt_builder (le même code que pour les générateurs, niveau N2).

Température 0, sortie JSON vérifiée, cohérence calculée ici (pas par le juge).

    python -m src.judge --limit 15        essai sur 15 textes (1 par configuration et par générateur)
    python -m src.judge --all             les 675 textes (reprend où il s'est arrêté)
    python -m src.judge --all --simulation  test sans clé (notes inventées)

Sorties :
    outputs/judge/notes.jsonl     une ligne par texte noté
    outputs/judge/calls.jsonl     journal complet (prompt, réponse, modèle, date, tokens)
    outputs/judge_scores.jsonl    format lu par le tableau de bord (régénéré à la fin)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from src.prompt_builder import build_prompt
from src.recipient_profiles import load_profile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
PROMPTS = ROOT / "prompts"
GENERATIONS_FILE = OUT / "llm_generations.jsonl"
XAI_FILE = OUT / "xai_explanations.jsonl"

JUDGE_PROMPT_VERSION = "juge_v2"
SYSTEM_FILE = PROMPTS / "judge_system_v2.txt"
USER_FILE = PROMPTS / "judge_user_v2.txt"
TEMPERATURE = 0.0
NO_PROFILE = "Public non spécialiste (aucun profil précis indiqué)."

CRITERIA = ["fidelite", "absence_hallucination", "respect_theorie_domaine",
            "adequation_profil", "actionnabilite"]
VERDICTS = {"correcte", "incorrecte", "non_verifiable"}
REFERENCE_TAGS = ["modele", "instance", "prediction", "explication_xai", "theorie_du_domaine"]

# Correspondance avec le tableau de bord (dashboard/app.py), qui lit des clés anglaises.
CRITERIA_EN = {"fidelite": "faithfulness", "absence_hallucination": "hallucination",
               "respect_theorie_domaine": "domain", "adequation_profil": "profile_fit",
               "actionnabilite": "actionability"}
VERDICTS_EN = {"correcte": "correct", "incorrecte": "incorrect", "non_verifiable": "unverifiable"}


def output_paths(simulation=False):
    """Les essais sans clé écrivent ailleurs (dossier ignoré par git)."""
    folder = OUT / ("judge_simulation" if simulation else "judge")
    return {
        "folder": folder,
        "notes": folder / "notes.jsonl",
        "calls": folder / "calls.jsonl",
        "errors": folder / "errors.jsonl",
        "cache": OUT / ("judge_simulation" if simulation else "judge_cache"),
        "dashboard": folder / "judge_scores.jsonl" if simulation else OUT / "judge_scores.jsonl",
    }


# ---------------------------------------------------------------------------
# Lecture / écriture
# ---------------------------------------------------------------------------
def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_jsonl(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# 1. La référence (le « corrigé ») et le prompt à l'aveugle
# ---------------------------------------------------------------------------
def build_references():
    """Une référence par couple (étudiant, méthode) : 15 x 3 = 45.

    On réutilise build_prompt(niveau N2) du groupe : la référence contient donc
    exactement les mêmes données que celles reçues par les générateurs.
    """
    references = {}
    for record in read_jsonl(XAI_FILE):
        for method in ("shap", "anchors", "counterfactual"):
            user = build_prompt(record, method, "N2")[1]["content"]
            reference = {}
            for tag in REFERENCE_TAGS:
                match = re.search(rf"<{tag}>\s*(.*?)\s*</{tag}>", user, re.S)
                if not match:
                    raise ValueError(f"Balise <{tag}> absente pour {record['instance_id']} / {method}")
                reference[tag] = match.group(1)
            if "true_class" in json.dumps(reference):
                raise ValueError("La vraie classe ne doit jamais apparaître dans la référence.")
            references[(record["instance_id"], method)] = reference
    return references


def build_judge_messages(generation, references):
    """Message envoyé au juge. Seuls le texte, le profil et la référence sont utilisés :
    generation['generator'] et generation['level'] ne sont JAMAIS lus ici."""
    reference = references[(generation["instance_id"], generation["method"])]
    user = USER_FILE.read_text(encoding="utf-8").format(
        **reference,
        destinataire=load_profile(generation["profile"]).strip() if generation.get("profile") else NO_PROFILE,
        texte=generation["text"].strip(),
    )
    return [{"role": "system", "content": SYSTEM_FILE.read_text(encoding="utf-8")},
            {"role": "user", "content": user}]


# ---------------------------------------------------------------------------
# 2. Vérification de la réponse et cohérence
# ---------------------------------------------------------------------------
def validate_answer(raw):
    """Renvoie (évaluation, liste des problèmes). Liste vide = réponse valide."""
    try:
        evaluation = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as exc:
        return None, [f"JSON mal formé : {exc}"]
    if not isinstance(evaluation, dict):
        return None, ["La réponse n'est pas un objet JSON."]
    problems = []
    notes = evaluation.get("notes")
    if not isinstance(notes, dict):
        problems.append("Clé 'notes' absente.")
    else:
        for criterion in CRITERIA:
            entry = notes.get(criterion)
            note = entry.get("note") if isinstance(entry, dict) else None
            if isinstance(note, bool) or not isinstance(note, int) or not 1 <= note <= 5:
                problems.append(f"Note invalide pour {criterion} : {note!r}")
    claims = evaluation.get("affirmations")
    if not isinstance(claims, list) or not claims:
        problems.append("Liste 'affirmations' absente ou vide.")
    else:
        for claim in claims:
            if not isinstance(claim, dict) or claim.get("verdict") not in VERDICTS:
                problems.append(f"Verdict non autorisé : {claim!r}"[:200])
    if not isinstance(evaluation.get("erreurs_graves", []), list):
        problems.append("'erreurs_graves' doit être une liste.")
    return evaluation, problems


def coherence(evaluation):
    """Cohérence = correctes / (correctes + incorrectes). Les non vérifiables ne comptent pas."""
    verdicts = [c["verdict"] for c in evaluation["affirmations"]]
    correct, wrong = verdicts.count("correcte"), verdicts.count("incorrecte")
    return {"nb_affirmations": len(verdicts), "nb_correctes": correct, "nb_incorrectes": wrong,
            "nb_non_verifiables": verdicts.count("non_verifiable"),
            "coherence": round(correct / (correct + wrong), 4) if correct + wrong else None}


# ---------------------------------------------------------------------------
# 3. Appel à Mistral (cache, cadence 1 req/s, reprises sur 429)
# ---------------------------------------------------------------------------
class MistralJudge:
    def __init__(self, cache_dir, simulation=False):
        self.simulation = simulation
        self.cache_dir = cache_dir
        self.model = "simulation" if simulation else os.getenv("MISTRAL_MODEL", "mistral-small-latest")
        self.last_call = 0.0
        if not simulation:
            from dotenv import load_dotenv
            from openai import OpenAI

            load_dotenv(ROOT / ".env", override=False)
            key = os.getenv("MISTRAL_API_KEY", "").strip()
            if not key:
                raise SystemExit("MISTRAL_API_KEY manquante dans le fichier .env à la racine du projet.")
            self.model = os.getenv("MISTRAL_MODEL", "mistral-small-latest")
            self.client = OpenAI(api_key=key, base_url=os.getenv("MISTRAL_BASE_URL", "https://api.mistral.ai/v1"),
                                 timeout=120, max_retries=0)

    def cache_key(self, messages):
        payload = json.dumps([messages, self.model, TEMPERATURE], ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def call(self, messages):
        key = self.cache_key(messages)
        cached = self.cache_dir / f"{key}.json"
        if cached.exists():
            data = json.loads(cached.read_text(encoding="utf-8"))
            return data["answer"], {**data["info"], "cache_hit": True}
        answer, info = self._fake(key) if self.simulation else self._real(messages)
        info = {**info, "cache_key": key, "temperature": TEMPERATURE,
                "timestamp": datetime.now(timezone.utc).isoformat()}
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cached.write_text(json.dumps({"answer": answer, "info": info}, ensure_ascii=False), encoding="utf-8")
        return answer, {**info, "cache_hit": False}

    def _real(self, messages):
        from openai import APIConnectionError, APIStatusError, RateLimitError

        for attempt in range(6):
            wait = 1.2 - (time.time() - self.last_call)   # niveau gratuit : 1 requête par seconde
            if wait > 0:
                time.sleep(wait)
            self.last_call = time.time()
            begin = time.perf_counter()
            try:
                r = self.client.chat.completions.create(
                    model=self.model, messages=messages, temperature=TEMPERATURE,
                    response_format={"type": "json_object"})
                return r.choices[0].message.content, {
                    "provider": "mistral", "model": r.model,
                    "input_tokens": r.usage.prompt_tokens, "output_tokens": r.usage.completion_tokens,
                    "latency_seconds": round(time.perf_counter() - begin, 2)}
            except (RateLimitError, APIConnectionError) as exc:
                pause = 2 ** (attempt + 1)
                print(f"   {type(exc).__name__} : nouvel essai dans {pause} s")
                time.sleep(pause)
            except APIStatusError as exc:
                if exc.status_code < 500:
                    raise
                time.sleep(2 ** (attempt + 1))
        raise RuntimeError("Échec après 6 essais. Relance plus tard : rien n'est perdu.")

    @staticmethod
    def _fake(seed):
        """Notes INVENTÉES pour tester le programme sans clé. Ne jamais les analyser."""
        rng = random.Random(seed)
        claims = [{"texte": f"exemple {i}", "verdict": rng.choice(["correcte"] * 8 + ["incorrecte", "non_verifiable"]),
                   "justification": rng.choice(["simulation", "variable immuable (simulation)"])}
                  for i in range(rng.randint(6, 15))]
        answer = {"affirmations": claims, "erreurs_graves": [],
                  "notes": {c: {"note": rng.choice([3, 4, 5, 5]), "justification": "simulation"} for c in CRITERIA}}
        return json.dumps(answer), {"provider": "simulation", "model": "simulation",
                                    "input_tokens": 0, "output_tokens": 0, "latency_seconds": 0.0}


# ---------------------------------------------------------------------------
# 4. Export pour le tableau de bord
# ---------------------------------------------------------------------------
def export_dashboard(paths):
    generations = {g["generation_id"]: g for g in read_jsonl(GENERATIONS_FILE)}
    latest = {n["generation_id"]: n for n in read_jsonl(paths["notes"])
              if n["valide"] and n["version_prompt_juge"] == JUDGE_PROMPT_VERSION}
    paths["dashboard"].unlink(missing_ok=True)
    for gid, note in latest.items():
        g, ev = generations[gid], note["evaluation"]
        append_jsonl(paths["dashboard"], {
            "generation_id": gid, "cache_key": g.get("cache_key"),
            "instance_id": g["instance_id"], "method": g["method"], "level": g["level"],
            "profile": g["profile"], "generator": g["generator"],
            "prompt_version": g["prompt_version"],            # version du prompt GÉNÉRATEUR
            "blind": True, "judge_model": note["juge"], "judge_prompt_version": JUDGE_PROMPT_VERSION,
            "evaluation": {
                "claims": [{"claim": c["texte"], "verdict": VERDICTS_EN[c["verdict"]],
                            "reason": c.get("justification", "")} for c in ev["affirmations"]],
                "scores": {CRITERIA_EN[c]: {"score": ev["notes"][c]["note"],
                                            "reason": ev["notes"][c]["justification"]} for c in CRITERIA},
                "serious_errors": ev.get("erreurs_graves", []),
                "coherence": note["coherence"],
            },
        })
    print(f"Tableau de bord : {len(latest)} notes écrites dans {paths['dashboard'].relative_to(ROOT)}")


# ---------------------------------------------------------------------------
# 5. Programme principal
# ---------------------------------------------------------------------------
def choose(generations, limit):
    """`limit` textes répartis sur les 5 configurations x 3 générateurs (graine 42)."""
    if limit is None:
        return generations
    groups = {}
    for g in generations:
        groups.setdefault((g["level"], g["profile"], g["generator"]), []).append(g)
    per_group = max(1, limit // len(groups))
    chosen = []
    for key in sorted(groups, key=str):
        chosen += random.Random(42).sample(groups[key], min(per_group, len(groups[key])))
    return chosen


def label(g):
    return f"{g['instance_id']}|{g['method']}|{g['level']}|{g['profile'] or 'general'}|{g['generator']}"


def summary(paths):
    notes = [n for n in read_jsonl(paths["notes"]) if n["version_prompt_juge"] == JUDGE_PROMPT_VERSION]
    valid = [n for n in notes if n["valide"]]
    print(f"\n=== {len(notes)} textes notés | {len(notes) - len(valid)} réponse(s) invalide(s) ===")
    for generator in sorted({n["generateur"] for n in valid}):
        rows = [n for n in valid if n["generateur"] == generator]
        means = " ".join(f"{c[:6]}={sum(r[c] for r in rows) / len(rows):.2f}" for c in CRITERIA)
        print(f"{generator:8s} ({len(rows)} textes) {means}")


def main():
    parser = argparse.ArgumentParser(description="LLM-juge Mistral (étape 8).")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--limit", type=int, help="nombre de textes pour un essai (ex. 15)")
    group.add_argument("--all", action="store_true", help="noter les 675 textes")
    parser.add_argument("--simulation", action="store_true", help="tester sans clé API (notes inventées)")
    args = parser.parse_args()

    paths = output_paths(args.simulation)
    references = build_references()
    generations = choose(read_jsonl(GENERATIONS_FILE), None if args.all else args.limit)
    done = {n["generation_id"] for n in read_jsonl(paths["notes"])
            if n["version_prompt_juge"] == JUDGE_PROMPT_VERSION}
    todo = [g for g in generations if g["generation_id"] not in done]
    judge = MistralJudge(paths["cache"], simulation=args.simulation)
    print(f"Juge {judge.model} | température {TEMPERATURE} | prompt {JUDGE_PROMPT_VERSION}"
          f" | {len(references)} références | à noter : {len(todo)} (déjà notés : {len(generations) - len(todo)})")

    failures = 0
    for i, g in enumerate(todo, 1):
        messages = build_judge_messages(g, references)
        try:
            raw, info = judge.call(messages)
        except Exception as exc:  # une erreur sur un texte n'arrête pas les autres
            failures += 1
            append_jsonl(paths["errors"], {"generation_id": g["generation_id"], "erreur": f"{type(exc).__name__}: {exc}"})
            print(f"[{i}/{len(todo)}] ÉCHEC {label(g)} : {str(exc)[:200]}")
            if failures >= 3:
                print("3 échecs de suite : arrêt. Relance la même commande plus tard.")
                break
            continue
        failures = 0
        evaluation, problems = validate_answer(raw)
        note = {
            # métadonnées remises APRÈS l'appel, pour l'analyse (jamais envoyées au juge)
            "generation_id": g["generation_id"], "instance_id": g["instance_id"], "methode": g["method"],
            "niveau": g["level"], "profil": g["profile"], "generateur": g["generator"],
            "valide": not problems, "problemes": problems, "juge": info["model"],
            "version_prompt_juge": JUDGE_PROMPT_VERSION, "temperature": TEMPERATURE,
        }
        if not problems:
            note.update({c: evaluation["notes"][c]["note"] for c in CRITERIA})
            note.update(coherence(evaluation))
            note["erreurs_graves"] = evaluation.get("erreurs_graves", [])
            note["evaluation"] = evaluation
        append_jsonl(paths["notes"], note)
        append_jsonl(paths["calls"], {"generation_id": g["generation_id"], "prompt_version": JUDGE_PROMPT_VERSION,
                                      **info, "messages": messages, "response": raw})
        state = (" ".join(f"{c[:6]}={note[c]}" for c in CRITERIA) + f" cohérence={note['coherence']}"
                 if not problems else "INVALIDE : " + "; ".join(problems))
        print(f"[{i}/{len(todo)}] {label(g)} -> {state}")

    summary(paths)
    export_dashboard(paths)


if __name__ == "__main__":
    main()
