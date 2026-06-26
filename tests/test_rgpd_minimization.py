"""Tests de minimisation RGPD."""
import os
import glob
import pandas as pd
from services.data_minimization import (
    prepare_llm_context, pseudonymize_authors, assert_no_personal_data, CHAMPS_UTILES,
)


def _sample():
    return pd.DataFrame({
        "Author": ["alice", "bob", "alice"],
        "Full Text Clean": ["t1", "t2", "t3"],
        "Sentiment": ["negative", "neutral", "positive"],
        "City": ["Paris", "Lyon", "Paris"],
        "Gender": ["female", "male", "female"],
        "DateOnly": ["2026-01-01"] * 3,
    })


def test_context_contains_only_allowed_fields():
    ctx = prepare_llm_context(_sample())
    assert all(c in CHAMPS_UTILES for c in ctx.columns)
    assert assert_no_personal_data(ctx) == []


def test_pseudonymization():
    pdf, mapping = pseudonymize_authors(_sample())
    assert set(pdf["Author"]) <= {"Auteur_001", "Auteur_002"}
    assert "alice" in mapping


def test_no_api_key_in_repo():
    """Aucune vraie clé ne doit être assignée en dur dans le code source."""
    import re
    root = os.path.dirname(os.path.dirname(__file__))
    # Détecte une assignation littérale : MISTRAL_API_KEY = "valeur_non_vide"
    pattern = re.compile(r'MISTRAL_API_KEY\s*=\s*[\'"][^\'"\n]{8,}[\'"]')
    offenders = []
    for fpath in glob.glob(os.path.join(root, "**", "*.py"), recursive=True):
        if os.sep + "tests" + os.sep in fpath:
            continue  # ne pas scanner les tests eux-mêmes
        with open(fpath, "r", encoding="utf-8", errors="ignore") as fh:
            if pattern.search(fh.read()):
                offenders.append(fpath)
    assert offenders == [], f"Clés codées en dur : {offenders}"


def test_env_not_in_repo():
    """Le fichier .env ne doit pas être présent dans le dépôt."""
    root = os.path.dirname(os.path.dirname(__file__))
    assert not os.path.exists(os.path.join(root, ".env")), ".env présent : à supprimer !"
