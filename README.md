
XAI Lens — démocratiser l'explicabilité d'un modèle de décrochage universitaire
Master 1 Informatique — Université Sorbonne Paris Nord · Introduction à l'explicabilité de l'IA · 2026–2027

Projet de recherche pédagogique sur le jeu public UCI Predict Students' Dropout and Academic Success. Le système explique les prédictions d'un modèle de classification et étudie leur reformulation par trois familles de LLMs pour trois destinataires : étudiant, famille et enseignant. Il ne s'agit pas d'un outil de décision individuelle.

État réel du projet, 9 décembre 2026 : les 15 cas finaux et leurs références XAI sont préparés et contrôlés. Les 225 prompts et les 675 requêtes prévues passent le dry run, mais les 675 nouvelles réponses LLM n'ont pas encore été générées. Les réponses d'une ancienne campagne v5, portant sur d'autres étudiants, ont été archivées et ne constituent pas les résultats actuels. L'évaluation du quatrième LLM est confiée à un autre membre du groupe et n'est pas implémentée dans les scripts de génération de ce dépôt.

1. Données et prédiction
Source : UCI Machine Learning Repository, Predict Students' Dropout and Academic Success ; DOI : 10.24432/C5MC89, licence CC BY 4.0 ; citer Realinho et al. (2022).
4 424 étudiants ; 36 variables explicatives initiales ; 30 variables retenues après exclusion du deuxième semestre.
Prédiction après le premier semestre, jamais à l'inscription : les données académiques du premier semestre sont déjà observées.
Trois classes : Dropout, Enrolled, Graduate.
Découpage stratifié : 3 096 exemples d'apprentissage (70 %) et 1 328 exemples de test (30 %) ; graine de départ 42.
Comparaison de six modèles : voir outputs/model_comparison.csv et src/train_compare.py. Modèle retenu : Random Forest avec n_estimators=200, max_depth=15, min_samples_leaf=3.
Performances enregistrées du Random Forest sur le test (outputs/evaluation_results.json) :

Indicateur	Résultat
Exactitude	73,42 %
F1 macro	0,6777
Rappel Dropout	72,37 %
Rappel Enrolled	47,48 %
Rappel Graduate	83,41 %
Le modèle n'est pas parfaitement calibré et la classe Enrolled reste difficile. Les probabilités décrivent le modèle, pas des certitudes individuelles ni des causes de décrochage.

2. Sélection des cas
outputs/selected_instances.csv contient 15 étudiants distincts du test. Ils couvrent les trois classes, les prédictions correctes/erronées et les cas confiants/incertains (incertitude : max(probabilités) < 0,6). Leur sélection a été effectuée avec un protocole de quotas préétabli ; la première graine admissible est 350. Les critères et empreintes sont enregistrés dans outputs/selection_audit_v6.json et outputs/selection_justification_v6.csv.

Les trois cas de développement (outputs/debug_instances.csv) sont distincts des 15 cas finaux. Ils servent à préparer le protocole et les prompts, et ne doivent pas être mélangés à l'évaluation finale. Les tableaux lisibles sont disponibles dans outputs/*_instances_readable_v6.csv et .html.

3. Explications XAI et limites
Les explications sont calculées sur la prédiction de classe du modèle, avec les références techniques suivantes :

Méthode	Résultat pour les 15 cas finaux	Fichiers
SHAP	15/15 explications ; sept variables originales les plus contributives, somme des autres et vérification de l'additivité	shap_v6.jsonl, shap_audit_v6.json
Anchors	15 recherches effectuées ; 8 passent le premier critère synthétique, 5 passent aussi les contrôles descriptifs supplémentaires	anchors_v6.jsonl, anchors_validation_v7.json, anchors_llm.jsonl
DiCE	4 contrefactuels vérifiés ; 11 cibles inatteignables dans le domaine financier autorisé	dice_v6.jsonl, dice_inputs_audit_v6.json
SHAP. Les contributions décrivent les calculs du modèle, sans démontrer de causalité. Une explication SHAP peut être correcte même lorsque la prédiction est erronée.

Anchors. Seules les cinq règles passant les critères descriptifs de présentation sont proposées comme règles explicatives dans les prompts LLM. Les autres cas portent un statut explicite (insufficient_support, search_criterion_not_met, not_validated, etc.). Exemple : test_1454 a un support de 0/3 096 malgré sa précision synthétique ; test_3240 n'a pas atteint le seuil de recherche de 0,95. Les valeurs exactes des bornes restent dans le JSON technique ; les seuils arrondis n'existent que pour la lecture. Attention : la précision du sampler Alibi est sensible à la taille des lots ; l'accord mesuré sur l'apprentissage est descriptif, non une validation statistique indépendante.

DiCE. Méthode random, un seul contrefactuel demandé par cas, cible Graduate si la prédiction diffère de Graduate, sinon Dropout. La politique expérimentale a limité les changements à Tuition fees up to date et Debtor, avec directions autorisées et hypothèses de faisabilité financière. L'énumération des configurations autorisées a confirmé 4 cas atteignables et 11 non atteignables sous ces contraintes. Cela ne démontre ni l'absence de possibilités d'accompagnement ni une défaillance intrinsèque de DiCE. La politique stricte limitée aux frais atteint 2/15 ; l'extension exploratoire par la bourse n'ajoute aucun cas atteignable (outputs/dice_policy_comparison_v7.json). Il faut signaler explicitement l'écart avec l'attente de l'énoncé d'un contrefactuel par instance. Les changements vers Dropout sont des comparaisons défavorables, jamais des recommandations.

La théorie du domaine (outputs/domain_theory.json, outputs/domain_theory.csv) classe les 30 variables en 1 actionnable, 5 conditionnelles, 12 immuables et 12 non actionnables. Les variables historiques du premier semestre ne sont pas modifiées rétroactivement.

4. Expérimentation LLM
Trois niveaux de contextualisation, avec système commun :

N1 : modèle, instance, probabilités et sortie d'une méthode XAI.
N2 : N1 + théorie du domaine (sens des variables, bornes, dépendances, actionnabilité).
N3 : N2 + profil du destinataire (etudiant, famille, enseignant).
Trois générateurs configurés dans src/llm_client.py :

Famille	Fournisseur API	Identifiant configuré
Qwen	Groq	qwen/qwen3.8-27b
GPT-OSS	Groq	openai/gpt-oss-120b
Gemini	Google	gemini-3.5-flash-lite
Température demandée : 0.2 ; les fournisseurs peuvent appliquer certaines options différemment. Vérifier l'accès réel, les tarifs et les quotas sur les comptes du groupe avant tout lancement, puis noter les identifiants effectivement utilisés et les éventuelles restrictions.

Campagne finale : 15 × 3 méthodes × 5 configurations × 3 générateurs = 675 réponses attendues. Les 225 prompts distincts et les 675 jobs ont été vérifiés hors ligne. Ce contrôle ne signifie pas que les réponses existent déjà ou qu'elles sont scientifiquement fidèles. Les anciens résultats v5 ne sont pas réutilisés.

Le générateur lit uniquement la clé llm_input dans outputs/xai_explanations.jsonl ; la vraie classe est stockée séparément (true_class_for_evaluation_only) pour éviter de contaminer les explications. Le cache vérifie le contenu exact des requêtes ; les appels réels sont journalisés dans outputs/llm_calls.jsonl, les réponses dans outputs/llm_generations.jsonl et les caches dans outputs/llm_cache/.

5. Installation et environnement
Utiliser Python 3.11, recommandé ici en raison de la compatibilité avec le modèle sauvegardé et scikit-learn==1.1.3. Éviter de mélanger ce modèle sérialisé avec un environnement scikit-learn==1.5.2.

Sur macOS ou Linux, depuis la racine du dépôt :

python3.11 -m venv .venv-legacy
.venv-legacy/bin/python -m pip install -r requirements.txt
.venv-legacy/bin/python -m pip check
Le projet peut aussi être utilisé avec une installation Python 3.11 déjà configurée. Le tableau de bord peut être lancé avec l'environnement qui contient Streamlit (par exemple .venv sur la machine de développement) ; ne pas supposer que tous les environnements sont identiques.

Clés API (seulement pour --execute) : GROQ_API_KEY et GEMINI_API_KEY, définies dans l'environnement ou dans un fichier .env à la racine. Le code courant ne lit pas les anciens paramètres MISTRAL_API_KEY ou GROQ_MODEL de l'exemple historique. Ne jamais committer .env ni publier de clé. Le quatrième LLM juge et ses secrets relèvent du protocole séparé du membre chargé de l'évaluation.

6. Commandes actuelles (ne pas exécuter les anciens scripts v5)
Vérification hors ligne des 15 cas finaux
.venv-legacy/bin/python -m src.check_project
.venv-legacy/bin/python -m src.generation_campaign --campaign final
Attendu : 225 prompts, 675 requêtes planifiées, aucun doublon, aucune vérité terrain dans les messages, aucun appel API.

Préparation et contrôle des trois cas de développement
.venv-legacy/bin/python -m src.prepare_anchors_llm --campaign debug
.venv-legacy/bin/python -m src.serialize_xai --campaign debug
.venv-legacy/bin/python -m src.check_project --debug
.venv-legacy/bin/python -m src.generation_campaign --campaign debug
Il faut vérifier les sorties de ces commandes avant un appel API de développement.

Appels API réels (à autoriser explicitement)
# Seulement après contrôle des clés, accès aux modèles et quotas :
.venv-legacy/bin/python -m src.generation_campaign --campaign debug --execute --limit 3

# Puis, une fois le protocole fixé et les cas debug contrôlés :
.venv-legacy/bin/python -m src.generation_campaign --campaign final --execute --limit 3

# Reprendre ensuite par lots ; sans --limit, terminer les requêtes manquantes :
.venv-legacy/bin/python -m src.generation_campaign --campaign final --execute
Les appels peuvent consommer le quota ou être facturés. Les erreurs ne doivent jamais être remplacées par des textes fabriqués. Le système vérifie l'identifiant et le hash du prompt avant de reprendre une génération, pour ne pas mélanger différentes campagnes.

Dashboard local, sans appel API
.venv/bin/python -m streamlit run dashboard/app.py
# Ou utiliser .venv-legacy/bin/python si Streamlit y est installé.
Le dashboard comporte cinq filtres expérimentaux (instance, méthode XAI, modèle générateur, niveau, destinataire N3), quatre panneaux (prédiction, XAI technique, explication LLM, jugement) et des parcours pédagogiques. Avant génération ou jugement, il affiche des états vides sans inventer des résultats. Les FAQ pédagogiques déterministes sont distinctes des 675 réponses expérimentales.

Ne pas exécuter python -m src.evaluate sur la campagne actuelle. Ce programme réentraîne le modèle et remplace la sélection ; la version nettoyée le bloque sans le drapeau explicite --retrain-and-reset-selection. Une nouvelle reproduction intégrale exige le recalcul de toute la chaîne XAI, des prompts et des résultats.

Étapes 8 et 9 — Juge, validation humaine et cas d'usage
Juge : mistral-small-latest (Mistral AI), autre famille et autre fournisseur que les trois générateurs, température 0, prompt prompts/judge_system_v2.txt + prompts/judge_user_v2.txt. Chaque appel ne contient que la référence (modèle, instance, prédiction, sortie XAI, théorie du domaine, reconstruites par src.prompt_builder au niveau N2), le profil du destinataire et le texte : ni le générateur ni le niveau (évaluation à l'aveugle). La sortie JSON est validée par le code et la cohérence est calculée par le code. Clé : MISTRAL_API_KEY dans le .env de la racine.

# 1. Essai sur 15 textes (1 par configuration et par générateur), puis les 675 textes (environ 20 min, reprise automatique)
python -m src.judge --limit 15
python -m src.judge --all
# 2. Le juge repère-t-il des erreurs placées exprès ? (5 textes x 5 pièges)
python -m src.judge_sensitivity
# 3. Analyses de la section 8.4 (tableaux et graphiques)
python -m src.judge_analysis
# 4. Validation humaine : 30 textes (10 par méthode, graine 42), 2 annotatrices, puis kappa pondéré et Spearman
python -m src.human_validation prepare
python -m src.human_validation agreement
# 5. Cas d'usage Inès (test_3944) : 3 destinataires x 3 questions de suivi, appels journalisés (clé GROQ_API_KEY)
python -m src.use_case

Ajouter --simulation aux commandes 1, 2, 3 et 5 pour tester sans clé : les notes sont alors inventées et écrites dans des dossiers ignorés par git.
Sorties : outputs/judge/ (notes.jsonl, calls.jsonl = journal complet des appels du juge, sensitivity.jsonl, analysis/, annotation/), outputs/judge_scores.jsonl (lu par le tableau de bord), outputs/use_case/ (ines.md, calls.jsonl). Le cache du juge (outputs/judge_cache/) n'est pas versionné : le journal calls.jsonl contient déjà chaque prompt et chaque réponse.

7. Organisation du dépôt et preuves pour le rapport
data/             données UCI et dictionnaire
notebooks/        exploration initiale
src/              modèles, sélection, XAI, théorie, prompts et campagne
prompts/          prompts système, template utilisateur et 3 profils
outputs/          modèle, évaluations, références XAI, campagnes, journaux
 dashboard/       tableau de bord Streamlit
reports/          rapport et annexes
Fichiers fondamentaux à citer et à conserver :

Objectif	Fichiers
Comparaison et évaluation	model_comparison.csv, evaluation_results.json, calibration_curves.png
Modèle sauvegardé	model.joblib, model_rebuild_v6.json
Sélection et justification	selected_instances.csv, selection_justification_v6.csv, selection_audit_v6.json
SHAP et contrôles	shap_v6.jsonl, shap_audit_v6.json
Anchors et limites	anchors_v6.jsonl, anchors_validation_v7.json, anchors_llm.jsonl
DiCE et faisabilité	dice_v6.jsonl, dice_inputs_audit_v6.json, dice_policy_comparison_v7.json
Référence LLM actuelle	xai_explanations.jsonl
Générations à produire	llm_generations.jsonl, llm_calls.jsonl, llm_cache/
L'ancienne campagne v5 est archivée hors des sorties actives. Les fichiers llm_generations_v5.jsonl, xai_explanations_corrected.jsonl, llm_calls_v2.jsonl et les caches historiques ne doivent pas servir aux analyses de la sélection actuelle.

8. Évaluation indépendante et travail de groupe
L'évaluation du quatrième LLM, indépendant des trois générateurs, est prise en charge par un autre membre du groupe. Les résultats pourront être affichés en lecture seule par le dashboard une fois leur format et leurs identifiants vérifiés. Aucune note de juge n'est simulée ici.

Deux membres du groupe doivent également examiner les mêmes 30 réponses tirées aléatoirement et comparer leur accord, ainsi que l'accord humain–juge (par exemple : corrélation de Spearman / kappa pondéré selon le critère). Cette tâche ne doit pas être présentée comme terminée sans annotations réelles. Préserver l'aveuglement sur le générateur et le niveau lorsque le protocole le demande.

9. Rapport et limites
Le rapport demandé est limité à 10 pages hors annexes. Inclure méthodologie, choix du modèle, justification des 15 étudiants, comparaisons SHAP/Anchors/DiCE, prompts et profils, résultats LLM et jugement obtenus réellement, évaluation humaine, analyse des erreurs, quotas/latences, limites et reproductibilité.

Points à discuter sans les minimiser : précision et couverture Anchors (ainsi que sensibilité à la taille des lots et cas sans support), 11 cibles DiCE inatteignables sous les changements financiers autorisés, précisions faibles pour les contrefactuels vers Dropout, classe Enrolled difficile à prédire, et risque d'hallucinations ou de recommandations causales non fondées dans les réponses LLM.

Les explications techniques et reformulées doivent toujours être présentées comme descriptions du modèle et non comme recommandations individuelles ni certitudes sur le parcours des étudiants.
