"""
Sous-agent de prétraitement des datasets de crise.

Objectif : permettre d'importer N'IMPORTE QUEL nouveau dataset de crise (pas
seulement le cas CNC), de le restructurer selon le dictionnaire de référence
(schema/dictionnaire_bdd_v2.yml), de le nettoyer, de vérifier sa qualité et de
produire un dataset propre + un rapport qualité.

Sorties produites :
    data/processed/dataset_clean.csv
    data/quality_reports/rapport_qualite.json
    data/quality_reports/rapport_qualite.html

Usage CLI :
    python -m services.preprocessing_service chemin/vers/dataset.csv --crise cnc
"""
from __future__ import annotations

import json
import re
import unicodedata
from datetime import datetime, date
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import yaml

try:
    from utils.logging import logger
except Exception:  # noqa: BLE001 - utilisable hors app
    import logging
    logger = logging.getLogger("preprocessing")

BASE_DIR = Path(__file__).resolve().parent.parent
SCHEMA_PATH = BASE_DIR / "schema" / "dictionnaire_bdd_v2.yml"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
REPORTS_DIR = BASE_DIR / "data" / "quality_reports"
SCHEMA_VERSION = "2.0"

# Seuil de blocage : si trop de colonnes obligatoires manquent, on bloque l'analyse.
REQUIRED_CANONICAL = ["Date", "Full Text", "Sentiment"]


# ---------------------------------------------------------------------------
# 1-2. Chargement + détection automatique
# ---------------------------------------------------------------------------
def _detect_encoding(path: Path) -> str:
    """Détecte l'encodage (chardet si dispo, sinon repli utf-8/latin-1)."""
    try:
        import chardet  # optionnel
        raw = path.read_bytes()[:100_000]
        guess = chardet.detect(raw)
        return guess.get("encoding") or "utf-8"
    except Exception:  # noqa: BLE001
        for enc in ("utf-8", "latin-1", "cp1252"):
            try:
                path.read_text(encoding=enc)
                return enc
            except Exception:  # noqa: BLE001
                continue
        return "utf-8"


def _detect_separator(path: Path, encoding: str) -> str:
    """Détecte le séparateur CSV à partir de la première ligne."""
    try:
        with open(path, "r", encoding=encoding, errors="replace") as f:
            first = f.readline()
        candidates = {sep: first.count(sep) for sep in [",", ";", "\t", "|"]}
        return max(candidates, key=candidates.get) or ","
    except Exception:  # noqa: BLE001
        return ","


def load_dataset(path: str | Path) -> tuple[pd.DataFrame, dict]:
    """
    Charge un CSV ou Excel en détectant encodage, séparateur, colonnes.

    Returns:
        (DataFrame, info_detection)
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset introuvable : {path}")

    if path.suffix.lower() in (".xlsx", ".xls"):
        df = pd.read_excel(path)
        info = {"format": "excel", "encoding": None, "separator": None}
    else:
        enc = _detect_encoding(path)
        sep = _detect_separator(path, enc)
        df = pd.read_csv(path, encoding=enc, sep=sep, on_bad_lines="skip", engine="python")
        info = {"format": "csv", "encoding": enc, "separator": sep}

    info["source_dataset"] = path.name
    info["columns_detected"] = list(df.columns)
    return df, info


# ---------------------------------------------------------------------------
# 3-6. Mapping des colonnes vers le schéma canonique
# ---------------------------------------------------------------------------
def load_schema(schema_path: str | Path = SCHEMA_PATH) -> dict:
    with open(schema_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _norm(s: str) -> str:
    """Normalise un nom de colonne pour la comparaison (minuscule, sans accents/espaces)."""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", s.lower())


def map_columns(df: pd.DataFrame, schema: dict) -> tuple[pd.DataFrame, dict]:
    """
    Mappe les colonnes du DataFrame vers les noms canoniques du schéma.

    Returns:
        (df_renommé, {renamed, unknown, missing_required, missing_optional})
    """
    canon = list(schema.get("colonnes_brutes", {}).keys()) + list(schema.get("colonnes_derivees", {}).keys())
    alias = {_norm(k): v for k, v in schema.get("alias", {}).items()}
    canon_by_norm = {_norm(c): c for c in canon}

    renamed: dict[str, str] = {}
    unknown: list[str] = []
    rename_map: dict[str, str] = {}

    for col in df.columns:
        n = _norm(col)
        if n in canon_by_norm and canon_by_norm[n] != col:
            rename_map[col] = canon_by_norm[n]
            renamed[col] = canon_by_norm[n]
        elif n in canon_by_norm:
            pass  # déjà canonique
        elif n in alias:
            rename_map[col] = alias[n]
            renamed[col] = alias[n]
        else:
            unknown.append(col)

    df = df.rename(columns=rename_map)
    present = set(df.columns)
    missing_required = [c for c in REQUIRED_CANONICAL if c not in present]
    optional = [c for c in schema.get("colonnes_brutes", {}) if schema["colonnes_brutes"][c].get("requis") is False]
    missing_optional = [c for c in optional if c not in present]

    return df, {
        "renamed": renamed,
        "unknown": unknown,
        "missing_required": missing_required,
        "missing_optional": missing_optional,
    }


# ---------------------------------------------------------------------------
# 7. Normalisation des types
# ---------------------------------------------------------------------------
def normalize_types(df: pd.DataFrame, schema: dict) -> tuple[pd.DataFrame, int]:
    """Normalise les types (date, numérique, booléen). Retourne (df, nb_dates_invalides)."""
    df = df.copy()
    invalid_dates = 0
    specs = {**schema.get("colonnes_brutes", {}), **schema.get("colonnes_derivees", {})}

    for col, spec in specs.items():
        if col not in df.columns:
            continue
        t = spec.get("type")
        try:
            if t in ("datetime", "date"):
                parsed = pd.to_datetime(df[col], errors="coerce")
                invalid_dates += int(parsed.isna().sum() - df[col].isna().sum())
                df[col] = parsed
            elif t == "int":
                df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
            elif t == "float":
                df[col] = pd.to_numeric(df[col], errors="coerce")
            elif t == "bool":
                df[col] = df[col].map(
                    {"True": True, "False": False, True: True, False: False,
                     "true": True, "false": False, 1: True, 0: False}
                )
        except Exception as e:  # noqa: BLE001
            logger.warning("Normalisation type échouée pour %s : %s", col, e)

    return df, max(invalid_dates, 0)


# ---------------------------------------------------------------------------
# 8. Nettoyage des textes
# ---------------------------------------------------------------------------
_URL_RE = re.compile(r"http\S+|www\.\S+")
_MENTION_RE = re.compile(r"@\w+")
_HASHTAG_RE = re.compile(r"#(\w+)")
_SPACES_RE = re.compile(r"\s+")


def clean_text(text: Any) -> str:
    """Nettoie un texte : URLs, mentions, hashtags (garde le mot), espaces."""
    if not isinstance(text, str):
        return ""
    t = _URL_RE.sub(" ", text)
    t = _MENTION_RE.sub(" ", t)
    t = _HASHTAG_RE.sub(r"\1", t)
    t = t.replace("\u00a0", " ")
    t = _SPACES_RE.sub(" ", t).strip()
    return t


# ---------------------------------------------------------------------------
# 9. Normalisation des labels
# ---------------------------------------------------------------------------
_SENTIMENT_MAP = {
    "positive": "positive", "positif": "positive", "pos": "positive",
    "neutral": "neutral", "neutre": "neutral", "neu": "neutral",
    "negative": "negative", "negatif": "negative", "neg": "negative",
}


def normalize_labels(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Normalise sentiment / crise (corrige l'URL-encoding type %C3%A9). Retourne warnings."""
    df = df.copy()
    warnings: list[str] = []

    if "Sentiment" in df.columns:
        df["Sentiment"] = df["Sentiment"].astype(str).str.lower().str.strip().map(
            lambda v: _SENTIMENT_MAP.get(v, v)
        )
        bad = set(df["Sentiment"].dropna().unique()) - {"positive", "neutral", "negative", "nan"}
        if bad:
            warnings.append(f"Valeurs de sentiment hors référentiel : {sorted(bad)}")

    # Corriger l'URL-encoding résiduel (ex: 'Non class%C3%A9' -> 'Non classé')
    from urllib.parse import unquote
    for col in ("crise", "narratif"):
        if col in df.columns:
            df[col] = df[col].astype(str).map(lambda v: unquote(v) if "%" in v else v)

    if "agressivite" in df.columns:
        df["agressivite"] = pd.to_numeric(df["agressivite"], errors="coerce")
        if df["agressivite"].dropna().apply(lambda x: x not in (0, 1, 2, 3)).any():
            warnings.append("Niveaux d'agressivité hors {0,1,2,3} détectés.")

    return df, warnings


# ---------------------------------------------------------------------------
# 10-13. Colonnes dérivées + rapport qualité + export
# ---------------------------------------------------------------------------
def add_derived_columns(df: pd.DataFrame, source_dataset: str) -> pd.DataFrame:
    """Ajoute les colonnes dérivées standardisées."""
    df = df.copy()
    base_text = "Full Text" if "Full Text" in df.columns else None
    if base_text:
        df["Full Text Clean"] = df[base_text].map(clean_text)
        df["text_length"] = df["Full Text Clean"].str.len()
        df["word_count"] = df["Full Text Clean"].str.split().map(len)
    if "Date" in df.columns:
        dt = pd.to_datetime(df["Date"], errors="coerce")
        df["DateOnly"] = dt.dt.date.astype(str)
        df["Week"] = dt.dt.isocalendar().week.astype("Int64").astype(str)
    df["schema_version"] = SCHEMA_VERSION
    df["source_dataset"] = source_dataset
    df["processing_date"] = datetime.now().isoformat(timespec="seconds")
    return df


def build_quality_report(df: pd.DataFrame, mapping: dict, invalid_dates: int,
                         label_warnings: list[str], schema: dict) -> dict:
    """Construit le rapport qualité structuré (section 7.2)."""
    null_rates = {c: round(float(df[c].isna().mean()), 4) for c in df.columns}
    duplicate_count = 0
    if "Full Text" in df.columns:
        duplicate_count = int(df.duplicated(subset=["Full Text"]).sum())

    # Avertissements RGPD : colonnes personnelles/sensibles présentes
    rgpd_cfg = schema.get("rgpd", {})
    rgpd_warnings = []
    for c in rgpd_cfg.get("champs_a_pseudonymiser", []):
        if c in df.columns:
            rgpd_warnings.append(f"Champ personnel présent (à pseudonymiser) : {c}")
    for c in rgpd_cfg.get("champs_a_supprimer_export", []):
        if c in df.columns:
            rgpd_warnings.append(f"Champ sensible/perso à retirer des exports : {c}")

    return {
        "schema_valid": len(mapping["missing_required"]) == 0,
        "missing_columns": mapping["missing_required"],
        "unknown_columns": mapping["unknown"],
        "renamed_columns": mapping["renamed"],
        "null_rates": null_rates,
        "duplicate_count": duplicate_count,
        "invalid_dates": int(invalid_dates),
        "label_warnings": label_warnings,
        "rgpd_warnings": rgpd_warnings,
        "row_count": int(len(df)),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }


def _report_to_html(report: dict) -> str:
    rows = "".join(
        f"<tr><td>{k}</td><td><pre>{json.dumps(v, ensure_ascii=False, indent=2)}</pre></td></tr>"
        for k, v in report.items()
    )
    badge = "OK" if report.get("schema_valid") else "BLOQUANT"
    color = "#16a34a" if report.get("schema_valid") else "#dc2626"
    return (
        "<!doctype html><html lang='fr'><head><meta charset='utf-8'>"
        "<title>Rapport qualité</title>"
        "<style>body{font-family:system-ui,Arial;margin:2rem;color:#111}"
        "table{border-collapse:collapse;width:100%}td{border:1px solid #ddd;padding:8px;vertical-align:top}"
        "pre{margin:0;white-space:pre-wrap}</style></head><body>"
        f"<h1>Rapport qualité du dataset</h1>"
        f"<p>Schéma : <b style='color:{color}'>{badge}</b> — {report.get('row_count')} lignes — "
        f"{report.get('generated_at')}</p><table>{rows}</table></body></html>"
    )


def save_outputs(df: pd.DataFrame, report: dict,
                 clean_path: Path = PROCESSED_DIR / "dataset_clean.csv",
                 json_path: Path = REPORTS_DIR / "rapport_qualite.json",
                 html_path: Path = REPORTS_DIR / "rapport_qualite.html") -> dict:
    """Écrit le dataset propre + les rapports JSON et HTML."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(clean_path, index=False, encoding="utf-8")
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    html_path.write_text(_report_to_html(report), encoding="utf-8")
    return {"clean": str(clean_path), "json": str(json_path), "html": str(html_path)}


# ---------------------------------------------------------------------------
# Orchestration complète
# ---------------------------------------------------------------------------
def preprocess(path: str | Path, crise_id: Optional[str] = None,
               write: bool = True) -> dict:
    """
    Pipeline complet de prétraitement.

    Returns:
        {ok, report, outputs, rows, blocked}
        - `blocked=True` et `ok=False` si le dataset est trop incomplet
          (colonnes obligatoires manquantes) : l'analyse doit être bloquée (section 7, point 14).
    """
    schema = load_schema()
    df, info = load_dataset(path)
    df, mapping = map_columns(df, schema)
    df, invalid_dates = normalize_types(df, schema)
    df, label_warnings = normalize_labels(df)
    df = add_derived_columns(df, info["source_dataset"])
    report = build_quality_report(df, mapping, invalid_dates, label_warnings, schema)
    report["detection"] = info

    blocked = not report["schema_valid"]
    outputs = {}
    if write and not blocked:
        outputs = save_outputs(df, report)
    elif write and blocked:
        # On écrit quand même le rapport pour diagnostic, mais pas de dataset "propre".
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        (REPORTS_DIR / "rapport_qualite.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "ok": not blocked,
        "blocked": blocked,
        "report": report,
        "outputs": outputs,
        "rows": int(len(df)),
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Prétraitement d'un dataset de crise.")
    parser.add_argument("path", help="Chemin du dataset CSV/Excel")
    parser.add_argument("--crise", default=None, help="Identifiant de crise")
    args = parser.parse_args()
    res = preprocess(args.path, crise_id=args.crise)
    print(json.dumps({k: v for k, v in res.items() if k != "report"}, ensure_ascii=False, indent=2))
    print("schema_valid:", res["report"]["schema_valid"], "| bloqué:", res["blocked"])
