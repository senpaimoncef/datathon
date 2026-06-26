"""
Configuration centrale de l'application.

Améliorations :
- Tout est pilotable par variables d'environnement (aucun chemin codé en dur).
- Le dataset par défaut pointe vers le dataset le PLUS COMPLET disponible
  (dataset_agressivite.csv : contient `crise`, `agressivite`, `DateOnly`, `Week`)
  au lieu de dataset_final.csv qui était incomplet.
- Validation des colonnes au démarrage avec alerte claire.
- Support multi-crises via configs/crises/<id>.yml.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Racine du projet (évite les chemins relatifs fragiles)
BASE_DIR = Path(__file__).resolve().parent

# ----------------------------------------------------------------------
# LLM (Mistral)
# ----------------------------------------------------------------------
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")
MISTRAL_MODEL = os.getenv("MISTRAL_MODEL", "mistral-large-latest")

# ----------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------
# Dataset par défaut = le plus complet. Surchargé par la variable d'env DATASET_PATH.
_DEFAULT_DATASET = "data/dataset_agressivite.csv"
DATASET_PATH = os.getenv("DATASET_PATH", _DEFAULT_DATASET)

# Résolution absolue robuste : si le chemin n'est pas absolu, on le résout
# par rapport à la racine du projet.
if not os.path.isabs(DATASET_PATH):
    DATASET_PATH = str(BASE_DIR / DATASET_PATH)

# Colonnes obligatoires pour que l'analyse de base fonctionne
REQUIRED_COLUMNS = ["Date", "Full Text", "Sentiment"]

# Colonnes optionnelles enrichies (analyses avancées)
OPTIONAL_COLUMNS = ["crise", "agressivite", "DateOnly", "Week", "Full Text Clean"]

# ----------------------------------------------------------------------
# Crise active (multi-crises)
# ----------------------------------------------------------------------
CRISE_ACTIVE = os.getenv("CRISE_ACTIVE", "cnc")
CRISES_CONFIG_DIR = BASE_DIR / "configs" / "crises"

# ----------------------------------------------------------------------
# Divers
# ----------------------------------------------------------------------
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")


def check_api_key() -> None:
    """Lève une erreur explicite si la clé API est absente."""
    if not MISTRAL_API_KEY:
        raise RuntimeError(
            "MISTRAL_API_KEY introuvable. Copiez .env.example en .env et "
            "renseignez votre clé (https://console.mistral.ai/)."
        )


def validate_dataset(path: str | None = None) -> dict:
    """
    Vérifie qu'un dataset contient les colonnes obligatoires.

    Returns:
        dict: {ok, missing_required, missing_optional, columns, path, error}
    """
    import pandas as pd

    path = path or DATASET_PATH
    report = {
        "path": path,
        "ok": False,
        "missing_required": [],
        "missing_optional": [],
        "columns": [],
        "error": None,
    }
    try:
        # On ne lit que l'en-tête : rapide même sur gros fichiers.
        cols = list(pd.read_csv(path, nrows=0).columns)
        report["columns"] = cols
        report["missing_required"] = [c for c in REQUIRED_COLUMNS if c not in cols]
        report["missing_optional"] = [c for c in OPTIONAL_COLUMNS if c not in cols]
        report["ok"] = len(report["missing_required"]) == 0
    except Exception as e:  # noqa: BLE001
        report["error"] = str(e)
    return report
