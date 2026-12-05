
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PROFILES_DIR = ROOT / "prompts" / "profiles"

PROFILE_FILES = {
    "etudiant": "etudiant.txt",
    "famille": "famille.txt",
    "enseignant": "enseignant.txt"
}


def load_profile(profile):
    """Charge la fiche du destinataire demandé."""

    if profile not in PROFILE_FILES:
        raise ValueError(
            f"Profil inconnu : {profile}"
        )

    path = PROFILES_DIR / PROFILE_FILES[profile]

    return path.read_text(encoding="utf-8")


def load_all_profiles():
    """Charge les trois profils obligatoires."""

    return {
        profile: load_profile(profile)
        for profile in PROFILE_FILES
    }


if __name__ == "__main__":

    profiles = load_all_profiles()

    for name, content in profiles.items():

        assert content.strip()

        print(f"Profil {name}: OK")
        print(f"Nombre de caractères: {len(content)}")

    print("\nLes trois profils sont chargés.")
