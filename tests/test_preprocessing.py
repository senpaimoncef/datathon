"""Tests du sous-agent de prétraitement."""
import pandas as pd
import pytest
from services import preprocessing_service as pp


def test_clean_text():
    txt = "Bonjour http://x.fr @ami #crise   espace"
    out = pp.clean_text(txt)
    assert "http" not in out and "@ami" not in out
    assert "crise" in out  # le mot du hashtag est conservé
    assert "  " not in out


def test_map_columns_aliases():
    schema = pp.load_schema()
    df = pd.DataFrame({"text": ["a"], "created_at": ["2026-01-01"], "sentiment": ["negative"]})
    df2, mapping = pp.map_columns(df, schema)
    assert "Full Text" in df2.columns
    assert "Date" in df2.columns
    assert mapping["missing_required"] == []


def test_blocks_incomplete_dataset(tmp_path):
    f = tmp_path / "bad.csv"
    pd.DataFrame({"text": ["a", "b"]}).to_csv(f, index=False)
    res = pp.preprocess(f, write=False)
    assert res["blocked"] is True
    assert res["ok"] is False
    assert "Sentiment" in res["report"]["missing_columns"]


def test_derived_columns_added():
    df = pd.DataFrame({"Full Text": ["bonjour le monde"], "Date": ["2026-01-01"], "Sentiment": ["neutral"]})
    out = pp.add_derived_columns(df, "test.csv")
    for c in ["Full Text Clean", "text_length", "word_count", "schema_version", "source_dataset", "processing_date"]:
        assert c in out.columns
