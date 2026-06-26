"""
Chargement de la configuration par crise (multi-crises).

Permet de généraliser le projet : au lieu de prompts codés en dur pour le CNC,
les agents lisent une configuration YAML (narratifs, faits validés, mots interdits,
ton recommandé) dans configs/crises/<id>.yml.
"""
from pathlib import Path
from functools import lru_cache
from typing import Any
import yaml

from config import CRISES_CONFIG_DIR, CRISE_ACTIVE
from utils.logging import logger

# Configuration de repli si aucun fichier n'est trouvé (évite tout crash).
_FALLBACK = {
    "crise_id": "generique",
    "organisation": "Organisation",
    "secteur": "générique",
    "description": "Crise informationnelle (configuration générique de secours).",
    "langue_principale": "fr",
    "narratifs": [],
    "faits_valides": [],
    "mots_interdits": ["complot", "manipulé"],
    "ton_recommande": ["factuel", "calme", "pédagogique"],
}


@lru_cache(maxsize=16)
def load_crisis_config(crise_id: str | None = None) -> dict[str, Any]:
    """
    Charge la configuration d'une crise.

    Args:
        crise_id: identifiant (= nom de fichier sans extension). Défaut : CRISE_ACTIVE.

    Returns:
        dict de configuration (avec repli sûr si fichier absent/invalide).
    """
    crise_id = crise_id or CRISE_ACTIVE
    path = Path(CRISES_CONFIG_DIR) / f"{crise_id}.yml"
    if not path.exists():
        logger.warning("Config crise '%s' introuvable (%s). Repli générique.", crise_id, path)
        return dict(_FALLBACK)
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        # Fusion avec le fallback pour garantir toutes les clés
        merged = {**_FALLBACK, **data}
        return merged
    except Exception as e:  # noqa: BLE001
        logger.error("Erreur de lecture config crise '%s' : %s", crise_id, e)
        return dict(_FALLBACK)


def list_crises() -> list[str]:
    """Liste les crises configurées (ids = noms de fichiers .yml)."""
    d = Path(CRISES_CONFIG_DIR)
    if not d.exists():
        return []
    return sorted(p.stem for p in d.glob("*.yml"))
