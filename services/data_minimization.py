"""
Minimisation des données avant envoi à un LLM (RGPD - minimisation).

Le LLM ne doit PAS recevoir :
- pseudonymes / identifiants auteurs,
- URLs complètes,
- localisation fine,
- genre supposé,
- toute donnée personnelle non nécessaire à l'analyse agrégée.

`prepare_llm_context(df)` :
- pseudonymise les auteurs en Auteur_001, Auteur_002, ...
- ne conserve que les champs utiles à l'analyse,
- retourne un DataFrame minimisé prêt à être résumé/agrégé pour le LLM.
"""
from __future__ import annotations
import pandas as pd

# Champs à TRANSMETTRE au LLM (allow-list stricte)
CHAMPS_UTILES = [
    "date",
    "texte_nettoye",
    "sentiment",
    "engagement",
    "crise",
    "narratif",
    "agressivite",
]

# Colonnes sources -> colonnes minimisées
_SOURCE_MAP = {
    "DateOnly": "date",
    "Date": "date",
    "Full Text Clean": "texte_nettoye",
    "Full Text": "texte_nettoye",
    "Sentiment": "sentiment",
    "Engagement Type": "engagement",
    "crise": "crise",
    "narratif": "narratif",
    "agressivite": "agressivite",
}


def pseudonymize_authors(df: pd.DataFrame, author_col: str = "Author") -> tuple[pd.DataFrame, dict]:
    """
    Remplace les auteurs réels par Auteur_001, Auteur_002, ...

    Returns:
        (df_pseudonymisé, table_de_correspondance)  # la table NE DOIT PAS être envoyée au LLM
    """
    df = df.copy()
    mapping: dict[str, str] = {}
    if author_col in df.columns:
        uniques = df[author_col].astype(str).fillna("inconnu").unique()
        mapping = {a: f"Auteur_{i+1:03d}" for i, a in enumerate(uniques)}
        df[author_col] = df[author_col].astype(str).map(mapping)
    return df, mapping


def prepare_llm_context(df: pd.DataFrame, max_rows: int | None = None) -> pd.DataFrame:
    """
    Prépare un contexte minimisé pour les agents IA.
    Supprime ou pseudonymise les données personnelles non nécessaires.

    Args:
        df: DataFrame source.
        max_rows: limite optionnelle de lignes (réduction du volume envoyé).

    Returns:
        DataFrame ne contenant que les champs de CHAMPS_UTILES (présents).
    """
    out = pd.DataFrame()
    for src, dst in _SOURCE_MAP.items():
        if src in df.columns and dst not in out.columns:
            out[dst] = df[src]

    # On ne garde que l'allow-list, dans l'ordre canonique.
    cols = [c for c in CHAMPS_UTILES if c in out.columns]
    out = out[cols]

    if max_rows is not None:
        out = out.head(max_rows)
    return out.reset_index(drop=True)


def assert_no_personal_data(df: pd.DataFrame) -> list[str]:
    """
    Vérifie qu'aucun champ personnel interdit ne subsiste (utilisable dans les tests).

    Returns:
        liste des colonnes interdites encore présentes (vide = conforme).
    """
    interdits = {
        "Author", "X Author ID", "X Followers", "X Following",
        "City", "City Code", "Gender", "Url", "Expanded URLs",
        "Mentioned Authors",
    }
    return [c for c in df.columns if c in interdits]
