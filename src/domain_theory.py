
from pathlib import Path
import pandas as pd
import json

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"

def load_dictionary():
    """Charge le dictionnaire des variables."""

    df = pd.read_csv(
        DATA / "data_dictionary.csv"
    )

    # Supprimer les espaces inutiles
    df["nom"] = df["nom"].str.strip()

    # Exclure la cible
    df = df[df["nom"] != "Target"]

    # Exclure les variables du deuxième semestre
    df = df[
        ~df["nom"].str.contains(
            "2nd sem", regex=False
        )
    ]

    return df.set_index("nom").to_dict(
        orient="index"
    )


def classify_variables():
    """Définit le statut des variables du modèle."""

    return {
        "Marital status": "non_actionnable",
        "Application mode": "immuable",
        "Application order": "immuable",
        "Course": "conditionnel",
        "Daytime/evening attendance": "conditionnel",
        "Previous qualification": "immuable",
        "Previous qualification (grade)": "immuable",
        "Nacionality": "non_actionnable",
        "Mother's qualification": "non_actionnable",
        "Father's qualification": "non_actionnable",
        "Mother's occupation": "non_actionnable",
        "Father's occupation": "non_actionnable",
        "Admission grade": "immuable",
        "Displaced": "conditionnel",
        "Educational special needs": "non_actionnable",
        "Debtor": "conditionnel",
        "Tuition fees up to date": "actionnable",
        "Gender": "non_actionnable",
        "Scholarship holder": "conditionnel",
        "Age at enrollment": "immuable",
        "International": "non_actionnable",

        "Curricular units 1st sem (credited)": "immuable",
        "Curricular units 1st sem (enrolled)": "immuable",
        "Curricular units 1st sem (evaluations)": "immuable",
        "Curricular units 1st sem (approved)": "immuable",
        "Curricular units 1st sem (grade)": "immuable",
        "Curricular units 1st sem (without evaluations)": "immuable",

        "Unemployment rate": "non_actionnable",
        "Inflation rate": "non_actionnable",
        "GDP": "non_actionnable"
    }


def define_bounds():
    """Définit les bornes numériques des variables."""

    bounds = {
        "Age at enrollment":
            "Entier positif ; âge à l'inscription.",

        "Admission grade":
            "Nombre compris entre 0 et 200.",

        "Previous qualification (grade)":
            "Nombre compris entre 0 et 200.",

        "Application order":
            "Entier compris entre 0 et 9.",

        "Curricular units 1st sem (grade)":
            "Nombre compris entre 0 et 20.",

        "Unemployment rate":
            "Taux compris entre 0 et 100 %.",

        "Inflation rate":
            "Taux en pourcentage, éventuellement négatif.",

        "GDP":
            "Valeur numérique ; unité non précisée."
    }

    binary_variables = [
        "Daytime/evening attendance",
        "Displaced",
        "Educational special needs",
        "Debtor",
        "Tuition fees up to date",
        "Gender",
        "Scholarship holder",
        "International"
    ]

    for variable in binary_variables:
        bounds[variable] = "0 ou 1"

    units = [
        "credited",
        "enrolled",
        "evaluations",
        "approved",
        "without evaluations"
    ]

    for unit in units:

        variable = f"Curricular units 1st sem ({unit})"

        bounds[variable] = "Entier supérieur ou égal à 0."

    return bounds


def define_dependencies():
    """Définit les contraintes logiques du domaine."""

    return {
        "Curricular units 1st sem (approved)":
            "Ne peut pas dépasser le nombre "
            "d'unités inscrites au premier semestre.",

        "Curricular units 1st sem (without evaluations)":
            "Ne peut pas dépasser le nombre "
            "d'unités inscrites au premier semestre.",

        "Curricular units 1st sem (enrolled)":
            "Doit être supérieur ou égal au nombre "
            "d'unités validées et au nombre "
            "d'unités sans évaluation.",

        "Curricular units 1st sem (evaluations)":
            "Peut dépasser le nombre d'unités inscrites "
            "car une unité peut comporter plusieurs évaluations.",

        "Tuition fees up to date":
            "À interpréter avec la situation financière. "
            "Ne pas supposer automatiquement que toutes "
            "les dettes sont réglées.",

        "Debtor":
            "Ne pas confondre l'existence d'une dette "
            "avec le statut des frais de scolarité.",

        "Scholarship holder":
            "Dépend des conditions d'éligibilité "
            "et des décisions administratives.",

        "Course":
            "Une réorientation peut nécessiter "
            "une procédure administrative."
    }



def define_justifications():
    """Justifie le statut de chaque variable."""

    return {
        "Marital status":
            "Relève de la vie privée et ne constitue "
            "pas un levier d'intervention pédagogique.",

        "Application mode":
            "Modalité de candidature fixée lors de "
            "l'admission.",

        "Application order":
            "Ordre des choix effectué avant l'inscription.",

        "Course":
            "Une réorientation est possible sous certaines "
            "conditions administratives et pédagogiques.",

        "Daytime/evening attendance":
            "Un changement d'horaire dépend des formations "
            "disponibles et de l'établissement.",

        "Previous qualification":
            "Diplôme obtenu avant l'inscription.",

        "Previous qualification (grade)":
            "Résultat académique antérieur à l'inscription.",

        "Nacionality":
            "Caractéristique personnelle qui ne doit pas "
            "constituer une recommandation de changement.",

        "Mother's qualification":
            "Contexte familial hors du contrôle de l'étudiant.",

        "Father's qualification":
            "Contexte familial hors du contrôle de l'étudiant.",

        "Mother's occupation":
            "Situation professionnelle familiale qui ne relève "
            "pas d'une intervention sur l'étudiant.",

        "Father's occupation":
            "Situation professionnelle familiale qui ne relève "
            "pas d'une intervention sur l'étudiant.",

        "Admission grade":
            "Note historique obtenue lors de l'admission.",

        "Displaced":
            "Un changement de logement dépend des ressources "
            "et des possibilités d'hébergement.",

        "Educational special needs":
            "Les besoins éducatifs nécessitent un accompagnement "
            "adapté plutôt qu'une modification de la personne.",

        "Debtor":
            "La régularisation dépend des ressources financières "
            "et des dispositifs d'aide disponibles.",

        "Tuition fees up to date":
            "Une régularisation peut être envisagée par "
            "paiement, aide financière ou échéancier accepté.",

        "Gender":
            "Caractéristique personnelle qui ne doit pas "
            "constituer un levier d'intervention.",

        "Scholarship holder":
            "L'obtention d'une bourse dépend de critères "
            "d'éligibilité et de décisions administratives.",

        "Age at enrollment":
            "L'âge enregistré à l'inscription est historique "
            "et ne peut pas être modifié rétroactivement.",

        "International":
            "Statut administratif qui ne constitue pas "
            "un levier pédagogique approprié.",

        "Curricular units 1st sem (credited)":
            "Les crédits reconnus au premier semestre "
            "relèvent du parcours académique passé.",

        "Curricular units 1st sem (enrolled)":
            "Le nombre d'unités inscrites au premier semestre "
            "est fixé pour la période étudiée.",

        "Curricular units 1st sem (evaluations)":
            "Les évaluations du premier semestre ont déjà eu lieu.",

        "Curricular units 1st sem (approved)":
            "Les résultats du semestre terminé ne peuvent pas "
            "être modifiés par un simple changement futur "
            "du comportement de l'étudiant.",

        "Curricular units 1st sem (grade)":
            "Les notes du semestre terminé sont historiques. "
            "Un accompagnement peut améliorer les résultats futurs.",

        "Curricular units 1st sem (without evaluations)":
            "Cette variable décrit une situation académique "
            "observée pendant le semestre terminé.",

        "Unemployment rate":
            "Indicateur macroéconomique hors du contrôle individuel.",

        "Inflation rate":
            "Indicateur macroéconomique hors du contrôle individuel.",

        "GDP":
            "Indicateur de l'activité économique nationale "
            "hors du contrôle individuel."
    }



def build_domain_theory():
    """Construit la théorie du domaine."""

    dictionary = load_dictionary()

    statuses = classify_variables()
    bounds = define_bounds()
    dependencies = define_dependencies()
    justifications = define_justifications()

    assert set(dictionary) == set(statuses), \
        "Les variables ne correspondent pas."

    assert set(dictionary) == set(justifications), \
        "Certaines justifications sont manquantes."

    for variable, information in dictionary.items():

        information["statut"] = statuses[variable]

        information["bornes"] = bounds.get(
            variable,
            information["valeurs_possibles"]
        )

        information["dependances"] = dependencies.get(
            variable,
            "Aucune dépendance explicite définie."
        )

        information["justification"] = justifications[
            variable
        ]

    return dictionary


def extract_codes(information):
    """Extrait les codes et leurs significations."""

    codes = {}

    description = information["valeurs_possibles"]

    for item in description.split(";"):

        if "=" not in item:
            continue

        code, meaning = item.split("=", 1)

        try:
            code = int(code.strip())

        except ValueError:
            continue

        codes[code] = meaning.strip()

    return codes


def decode_value(variable, value, theory):
    """Traduit une valeur catégorielle en français."""

    information = theory[variable]

    variable_type = information["type"]

    # Conserver les valeurs numériques et ordinales
    if "Catégorielle" not in variable_type:
        return value

    if "ordonnée" in variable_type:
        return value

    codes = extract_codes(information)

    try:
        numeric_value = float(value)

        if not numeric_value.is_integer():
            return value

        code = int(numeric_value)

    except (ValueError, TypeError):
        return value

    return codes.get(
        code,
        f"Code {code} non documenté"
    )


def validate_domain_theory(theory):
    """Vérifie les contraintes sur les données originales."""

    df = pd.read_csv(
        DATA / "data.csv",
        sep=";"
    )

    df.columns = df.columns.str.strip()

    checks = {
        "Notes S1 entre 0 et 20":
            df["Curricular units 1st sem (grade)"]
            .between(0, 20),

        "Note admission entre 0 et 200":
            df["Admission grade"].between(0, 200),

        "Note diplôme précédent entre 0 et 200":
            df["Previous qualification (grade)"]
            .between(0, 200),

        "Unités validées <= unités inscrites":
            df["Curricular units 1st sem (approved)"]
            <= df["Curricular units 1st sem (enrolled)"],

        "Unités sans évaluation <= unités inscrites":
            df["Curricular units 1st sem (without evaluations)"]
            <= df["Curricular units 1st sem (enrolled)"],

        "Ordre de candidature entre 0 et 9":
        df["Application order"].between(0, 9)
        & (df["Application order"] % 1 == 0),
    }

    print("Nombre d'étudiants :", len(df))

    print("\n--- Contraintes numériques ---")

    for name, condition in checks.items():

        violations = int((~condition).sum())

        print(f"{name}: {violations} violation(s)")

    print("\n--- Vérification des codes ---")

    for variable, information in theory.items():

        if variable == "Application order":
            continue

        codes = extract_codes(information)

        if not codes:
            continue

        observed = set(df[variable].unique())

        unknown = observed - set(codes)

        if unknown:
            print(f"{variable}: codes non documentés {unknown}")

        else:
            print(f"{variable}: OK")


def export_domain_theory(theory):
    """Exporte la théorie du domaine en JSON et CSV."""

    OUT.mkdir(parents=True, exist_ok=True)

    json_path = OUT / "domain_theory.json"

    with open(json_path, "w", encoding="utf-8") as file:

        json.dump(
            theory,
            file,
            ensure_ascii=False,
            indent=4,
            allow_nan=False
        )

    df = pd.DataFrame.from_dict(
        theory,
        orient="index"
    )

    df.index.name = "variable"

    csv_path = OUT / "domain_theory.csv"

    df.to_csv(
        csv_path,
        encoding="utf-8-sig"
    )

    print("\nThéorie du domaine exportée :")
    print(json_path)
    print(csv_path)



if __name__ == "__main__":

    theory = build_domain_theory()

    validate_domain_theory(theory)

    export_domain_theory(theory)
