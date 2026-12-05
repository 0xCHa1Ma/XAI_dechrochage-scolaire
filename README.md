# Projet XAI — prévenir le décrochage sans boîte noire

Ce dépôt met en œuvre un pipeline reproductible sur le jeu UCI *Predict Students' Dropout and Academic Success*. Le système est un prototype pédagogique : ses scores ne sont ni un verdict ni une décision automatisée concernant un étudiant.

## État du dépôt

Les étapes déjà présentes comprennent l'exploration initiale, le prétraitement stratifié, la comparaison de modèles et l'entraînement/évaluation du Random Forest final (`src/data_pipeline.py`, `src/train_compare.py`, `src/evaluate.py`). La suite proposée dans ce dépôt ajoute l'explicabilité locale, les appels aux LLMs/juges avec cache et journalisation, et un tableau de bord. Les résultats d'API ne sont pas inclus : ils doivent être produits avec vos propres clés et vérifiés avant le rapport.

> Important : le modèle actuellement retenu utilise les variables disponibles à l'inscription / après le premier semestre et exclut les variables du deuxième semestre afin d'éviter une fuite temporelle. Il ne faut pas le présenter comme une prédiction d'inscription si des résultats du premier semestre sont utilisés. Vérifiez la date de prédiction et la définition du jeu de données dans votre rapport.

## Installation

Python 3.10–3.12 recommandé.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows : .venv\\Scripts\\activate
pip install -r requirements.txt
cp .env.example .env       # facultatif, uniquement pour les appels API
```

Le CSV UCI est dans `data/data.csv` (séparateur `;`). Source : UCI Machine Learning Repository, DOI [10.24432/C5MC89](https://doi.org/10.24432/C5MC89), licence CC BY 4.0. Citez Realinho et al. (2022) et UCI dans votre rapport.

## Exécution

Depuis la racine du dépôt :

```bash
python -m src.train_compare
python -m src.evaluate
python -m src.explain
```

Puis configurez `GROQ_API_KEY`, `MISTRAL_API_KEY`, `GEMINI_API_KEY` et `JUDGE_API_KEY` dans `.env` selon les fournisseurs choisis. Les noms exacts de modèles sont configurables dans ce fichier et doivent être consignés avec la date dans `outputs/llm_calls.jsonl`.

```bash
python -m src.llm_pipeline generate  # N1, N2, N3 pour les 15 cas et 3 générateurs
python -m src.llm_pipeline judge    # juge les réponses présentes; indépendant et contexte vierge
streamlit run dashboard/app.py
```

Les appels sont facturés / soumis aux quotas du fournisseur, même lorsque celui-ci offre un niveau gratuit. Le cache est activé; les erreurs ne doivent pas être remplacées par des résultats inventés. Le script reprend les appels manquants au prochain lancement.

## Structure des sorties

- `outputs/model_comparison.csv`, `calibration_curves.png`, `evaluation_results.json` : comparaison et évaluation.
- `outputs/selected_instances.csv` : 15 instances exclusivement tirées du test; `debug_instances.csv` : cas séparés pour mettre au point les prompts.
- `outputs/xai_explanations.jsonl` : une explication technique par méthode et par cas.
- `outputs/llm_responses.jsonl` et `llm_calls.jsonl` : réponses et journal des appels (messages, fournisseur/modèle, température, version, date, hash du prompt).
- `outputs/judge_scores.jsonl` : évaluations structurées par le juge.

Le contenu sous `outputs/` peut contenir des exemples issus de données réelles : ne publiez aucune donnée personnelle ajoutée par votre groupe. Les appels API doivent utiliser exclusivement les données du jeu public et des profils fictifs.

## Interprétation et limites

Le jeu est déséquilibré et Enrolled est une classe difficile. Le modèle présente des faux positifs et faux négatifs; une probabilité n'est pas une probabilité individuelle de réussite au sens causal. Les facteurs SHAP décrivent le comportement du modèle, non les causes du décrochage. Une explication générée par LLM peut être fausse même si elle est fluide. Les sorties doivent être contrôlées par des personnes, et ne doivent jamais servir seules à une décision défavorable.

La méthode d'explication/règle peut échouer ou ne pas trouver de solution; l'absence de sortie n'est pas une explication. Signalez les échecs. Comparez les résultats avec les annotations manuelles demandées par le sujet; les scores d'un LLM-juge ne remplacent pas cette validation.

## Travaux à compléter pour le rendu

1. Produire et contrôler les artefacts en exécutant les scripts dans votre environnement.
2. Remplir le rapport (10 pages maximum) avec les résultats réellement observés, le dictionnaire des variables, la théorie du domaine, les choix et les limites; ne recopiez pas de chiffres non reproduits.
3. Faire les 30 annotations humaines à l'aveugle et calculer les accords inter-annotateurs et humain/juge.
4. Vérifier la disponibilité, les quotas et l'identifiant exact des modèles au jour des expériences; ces offres évoluent.
5. Tester chaque étape et documenter les erreurs rencontrées avant la soutenance.

# XAI Lens — Démocratiser l'explicabilité de l'IA

**Master 1 Informatique — Université Sorbonne Paris Nord**
Introduction à l'IA explicable — 2026/2027
Responsable : Louenas Bounia

## 1. Présentation du projet

Ce projet étudie la démocratisation des explications
produites par un modèle prédictif du décrochage
dans l'enseignement supérieur.

L'objectif est de rendre les explications techniques
compréhensibles, contextualisées et adaptées à
différents destinataires : étudiant, famille et
enseignant référent.

Le système associe un modèle de classification,
trois méthodes d'explicabilité locale et trois
grands modèles de langage (LLMs).

XAI Lens constitue un prototype pédagogique
et expérimental. Il ne doit pas être utilisé
seul pour prendre une décision concernant
un étudiant.

## 2. Données et modèle prédictif

Jeu de données : Predict Students' Dropout
and Academic Success — UCI Machine Learning Repository.

- 4 424 instances.
- 36 variables explicatives initiales.
- 30 variables retenues pour la prédiction.
- Trois classes : Dropout, Enrolled et Graduate.
- Partition stratifiée : 70 % apprentissage,
  30 % test.
- Graine aléatoire : 42.

La prédiction intervient après le premier semestre.
Les variables du deuxième semestre sont exclues
afin d'éviter une fuite temporelle.

Source : Realinho et al. (2022).
DOI : https://doi.org/10.24432/C5MC89
Licence : CC BY 4.0.

### Modèle retenu

Random Forest :

- n_estimators = 200
- max_depth = 15
- min_samples_leaf = 3

Performances sur le jeu de test :

| Indicateur | Valeur |
|---|---:|
| Exactitude | 73,42 % |
| F1 macro | 0,6777 |
| Rappel Dropout | 72,37 % |
| Rappel Enrolled | 47,48 % |
| Rappel Graduate | 83,41 % |

## 3. Méthodes d'explicabilité

Trois méthodes complémentaires sont utilisées :

- **SHAP** : contributions locales des variables
  au score de la classe expliquée.
- **Anchors** : règles locales accompagnées
  de leur précision et de leur couverture.
- **DiCE** : recherche de modifications
  hypothétiques de la classe prédite,
  sous contraintes d'actionnabilité.

Les résultats techniques utilisés par la campagne
finale sont disponibles dans :

`outputs/xai_explanations_corrected.jsonl`

Les données de référence utilisées pour le calcul
des explications corrigées proviennent du jeu
d'apprentissage.

L'absence de contrefactuel ne signifie pas
qu'une amélioration de la situation réelle
de l'étudiant est impossible.

## 4. Démocratisation des explications

Trois niveaux de contextualisation sont étudiés :

| Niveau | Informations fournies |
|---|---|
| N1 | Modèle, instance, prédiction et sortie XAI |
| N2 | N1 + théorie du domaine |
| N3 | N2 + profil du destinataire |

Trois profils sont définis pour N3 :

- Étudiant
- Famille
- Enseignant

La théorie du domaine décrit les variables,
leurs contraintes, leurs dépendances et leur
caractère actionnable.

| Catégorie | Nombre de variables |
|---|---:|
| Actionnable | 1 |
| Conditionnelle | 5 |
| Immuable | 12 |
| Non actionnable | 12 |

## 5. Modèles génératifs

Les trois générateurs utilisés sont :

| Générateur | Fournisseur | Identifiant |
|---|---|---|
| Qwen | Groq | qwen/qwen3.8-27b |
| GPT-OSS | Groq | openai/gpt-oss-120b |
| Gemini | Google | gemini-3.5-flash-lite |

Paramètres de la campagne finale :

- Température : 0,2.
- Version des prompts : v5.
- Langue : français.
- Longueur demandée : 100 à 150 mots.

Les mêmes consignes expérimentales sont
appliquées aux trois générateurs.

Les prompts ont été améliorés à partir
d'instances de mise au point distinctes
des instances d'évaluation.

## 6. Protocole expérimental

La campagne finale comprend :

- 15 instances de test.
- 3 méthodes XAI.
- 5 configurations de démocratisation.
- 3 modèles génératifs.

Nombre total de générations :

15 × 3 × 5 × 3 = 675.

### Résultats de la vérification structurelle

| Indicateur | Résultat |
|---|---:|
| Générations enregistrées | 675 |
| Identifiants uniques | 675 |
| Combinaisons manquantes | 0 |
| Combinaisons inattendues | 0 |
| Doublons | 0 |
| Réponses vides | 0 |
| Tokens enregistrés | 2 640 200 |

Chaque générateur et chaque méthode XAI
sont représentés par 225 explications.

Chaque configuration expérimentale
est représentée par 135 explications.

La validation structurelle ne garantit pas
la fidélité sémantique des textes générés.

L'évaluation indépendante par un LLM-juge
et la validation humaine constituent
les étapes complémentaires du protocole.

## 7. Installation

L'environnement principal utilisé
est Python 3.11.

Depuis la racine du dépôt :

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

Pour Windows, activer l'environnement avec :

```bash
.venv\Scripts\activate
```

### Configuration des clés API

Cette étape est uniquement nécessaire
pour effectuer de nouveaux appels API.

```bash
cp .env.example .env
```

Renseigner les clés correspondant aux
fournisseurs utilisés :

- GROQ_API_KEY
- GEMINI_API_KEY

La configuration du juge indépendant
est à compléter selon le fournisseur retenu.

Ne jamais publier le fichier `.env`.

Respecter les conditions de confidentialité
et les quotas des fournisseurs.

## 8. Exécution du pipeline

### Apprentissage et évaluation

```bash
python -m src.train_compare
python -m src.evaluate
```

Attention : ces commandes peuvent produire
de nouveaux artefacts. Ne pas écraser les
résultats de l'expérience finale sans sauvegarde.

### Compatibilité du modèle sauvegardé

Le modèle initial a été sérialisé avec
une ancienne version de scikit-learn.

Son chargement pour le calcul des explications
XAI corrigées a été vérifié dans un environnement
séparé utilisant scikit-learn 1.1.3.

La reproduction du calcul XAI nécessite donc
un environnement compatible avec cet artefact,
ou un réentraînement suivi d'une nouvelle
validation expérimentale.

### Préparation du domaine et des prompts

```bash
python -m src.domain_theory
python -m src.prompt_builder
python -m src.test_debug_prompts
```

### Vérification locale de la campagne

```bash
python -m src.generation_campaign --campaign final
```

Cette commande ne réalise aucun appel API.

### Génération des explications

```bash
python -m src.generation_campaign --campaign final --execute --limit 15
```

La génération utilise un système de cache,
de journalisation et de reprise.

Les résultats déjà enregistrés sont conservés.
Les erreurs temporaires compatibles avec la
stratégie de reprise font l'objet de tentatives
supplémentaires avec délai progressif.

La campagne finale étant complète, il n'est
pas nécessaire de la relancer pour consulter
les résultats existants.

## 9. Tableau de bord — XAI Lens

Lancement :

```bash
python -m streamlit run dashboard/app.py --server.address 127.0.0.1
```

Adresse locale :

http://localhost:8501

Le tableau de bord utilise les résultats
enregistrés et ne nécessite aucun appel LLM.

### Fonctionnalités

- Accueil et sélection du destinataire.
- Espace étudiant, famille et enseignant.
- Laboratoire XAI.
- Visualisations SHAP, Anchors et DiCE.
- Comparaison des niveaux N1, N2 et N3.
- Comparaison à l'aveugle des générateurs.
- Laboratoire de fidélité.
- Exploration de la théorie du domaine.
- Méthodologie et traçabilité.
- Affichage des évaluations indépendantes
  lorsque les fichiers compatibles sont présents.

Les questions de suivi du parcours pédagogique
sont distinctes du corpus expérimental des
675 générations.

## 10. Organisation du dépôt

```
data/
    Données et dictionnaire des variables

notebooks/
    Exploration et expérimentation

src/
    Prétraitement, apprentissage, XAI,
    théorie du domaine, prompts,
    génération et validation

prompts/
    Prompts versionnés et profils destinataires

outputs/
    Résultats et journaux expérimentaux

dashboard/
    Application Streamlit XAI Lens

reports/
    Rapport et documentation
```

### Principaux fichiers expérimentaux

| Fichier | Contenu |
|---|---|
| selected_instances.csv | 15 instances d'évaluation |
| debug_instances.csv | Instances de mise au point |
| evaluation_results.json | Performances du modèle |
| model_comparison.csv | Comparaison des modèles |
| xai_explanations_corrected.jsonl | Référence XAI finale |
| domain_theory.json | Théorie du domaine |
| domain_theory.csv | Théorie du domaine tabulaire |
| debug_generations_v4.jsonl | Mise au point des prompts |
| validation_v5.jsonl | Validation ciblée de v5 |
| llm_generations_v5.jsonl | 675 générations finales |
| llm_calls_v2.jsonl | Journal des appels LLM |

Les fichiers expérimentaux ne doivent être
partagés que dans le respect des exigences
de confidentialité du projet.

## 11. Évaluation et limites

Les explications générées peuvent contenir :

- Des omissions.
- Des erreurs numériques.
- Des interprétations causales injustifiées.
- Des recommandations insuffisamment fondées.
- Des erreurs d'interprétation de la sortie XAI.

Une explication fluide n'est pas nécessairement
une explication fidèle.

Les scores du juge indépendant doivent être
confrontés à une validation humaine.

Le modèle présente également des limites,
notamment concernant la classe Enrolled.

Les probabilités prédites, les contributions
SHAP, les règles Anchors et les contrefactuels
ne constituent ni des verdicts ni des garanties
sur l'avenir académique d'un étudiant.

## 12. État de la contribution

- Théorie du domaine : terminée.
- Profils destinataires : terminés.
- Prompts et intégration LLM : terminés.
- Campagne finale : 675/675.
- Validation structurelle : réussie.
- Tableau de bord XAI Lens : implémenté.
- Évaluation indépendante : intégration à finaliser.
- Validation humaine : à compléter par le groupe.
