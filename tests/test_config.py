"""Tests de configuration et validation du dataset."""
import os
import config


def test_dataset_path_is_absolute():
    assert os.path.isabs(config.DATASET_PATH)


def test_default_dataset_has_required_columns():
    report = config.validate_dataset()
    assert report["error"] is None, report["error"]
    assert report["ok"] is True
    assert report["missing_required"] == []


def test_default_dataset_has_enriched_columns():
    # Le dataset par défaut doit être le plus complet (crise, agressivite...)
    report = config.validate_dataset()
    assert "crise" not in report["missing_optional"]
    assert "agressivite" not in report["missing_optional"]
