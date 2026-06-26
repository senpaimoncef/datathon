"""
Cache LRU pour les lectures CSV et les appels API.
Évite les re-lectures coûteuses du dataset et les appels API redondants.

Améliorations :
- load_dataframe accepte un chemin explicite (plus de couplage rigide).
- load_dataset_stats est robuste aux colonnes absentes (ne plante plus si
  un dataset ne contient pas `crise` ou `Sentiment`).
"""
from functools import lru_cache
from typing import Optional
import pandas as pd
import hashlib
import time
from config import DATASET_PATH


@lru_cache(maxsize=8)
def load_dataframe(path: str = DATASET_PATH) -> pd.DataFrame:
    """
    Charge un CSV une seule fois avec cache LRU.

    Args:
        path: Chemin du CSV (défaut = DATASET_PATH de config).
    """
    return pd.read_csv(path)


@lru_cache(maxsize=8)
def load_dataset_stats(path: str = DATASET_PATH) -> dict:
    """
    Statistiques globales du dataset (mises en cache).
    Robuste : ne plante pas si une colonne attendue est absente.
    """
    df = load_dataframe(path)
    return {
        "total": int(len(df)),
        "colonnes": list(df.columns),
        "crises": (
            df["crise"].value_counts().to_dict() if "crise" in df.columns else {}
        ),
        "sentiments": (
            df["Sentiment"].value_counts().to_dict()
            if "Sentiment" in df.columns
            else {}
        ),
    }


def clear_dataframe_cache() -> None:
    """Vide le cache des DataFrames (utile après prétraitement/changement de dataset)."""
    load_dataframe.cache_clear()
    load_dataset_stats.cache_clear()


# Cache simple pour les réponses API (évite de re-consommer des tokens)
_api_response_cache: dict[str, tuple[float, str]] = {}
API_CACHE_TTL = 3600  # 1 heure


def get_cached_api_response(prompt: str) -> Optional[str]:
    """Récupère une réponse API en cache si elle existe et est encore valide."""
    key = hashlib.md5(prompt.encode()).hexdigest()
    if key in _api_response_cache:
        timestamp, response = _api_response_cache[key]
        if time.time() - timestamp < API_CACHE_TTL:
            return response
        del _api_response_cache[key]
    return None


def set_cached_api_response(prompt: str, response: str) -> None:
    """Stocke une réponse API dans le cache."""
    key = hashlib.md5(prompt.encode()).hexdigest()
    _api_response_cache[key] = (time.time(), response)


def clear_api_cache() -> None:
    """Vide le cache des réponses API."""
    _api_response_cache.clear()


def get_cache_stats() -> dict:
    """Retourne les statistiques du cache."""
    return {
        "api_cache_size": len(_api_response_cache),
        "csv_cache_size": load_dataframe.cache_info().currsize,
        "stats_cache_hits": load_dataset_stats.cache_info().hits,
    }
