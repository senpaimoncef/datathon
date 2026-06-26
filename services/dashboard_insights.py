"""
Aide à la décision pour le dashboard.

Transforme des métriques brutes en :
- un SCORE DE RISQUE global sur 100 (pondéré),
- des INTERPRÉTATIONS automatiques par métrique,
- une SYNTHÈSE EXÉCUTIVE,
- une CONCLUSION opérationnelle.

Conçu comme un module réutilisable : il peut être branché dans dashboard.py
ou appelé directement dans des tests.
"""
from __future__ import annotations
from typing import Optional
import pandas as pd


# ---------------------------------------------------------------------------
# 10.2 — Score de risque /100
# ---------------------------------------------------------------------------
def compute_metrics(df: pd.DataFrame) -> dict:
    """
    Calcule les métriques de base nécessaires au score de risque.
    Robuste aux colonnes absentes.
    """
    n = max(len(df), 1)
    m: dict[str, float] = {}

    # % sentiment négatif
    if "Sentiment" in df.columns:
        neg = (df["Sentiment"].astype(str).str.lower() == "negative").sum()
        m["pct_negatif"] = round(100 * neg / n, 1)
    else:
        m["pct_negatif"] = 0.0

    # viralité moyenne (likes + shares normalisés)
    likes = df["Likes"].fillna(0) if "Likes" in df.columns else pd.Series([0] * n)
    shares = df["Shares"].fillna(0) if "Shares" in df.columns else pd.Series([0] * n)
    impact = (likes + shares)
    m["viralite_moyenne"] = round(float(impact.mean()), 1)
    # score viralité 0-100 (saturation à 100 interactions/msg en moyenne)
    m["score_viralite"] = min(100.0, m["viralite_moyenne"])

    # concentration des auteurs (part des 5 premiers)
    if "Author" in df.columns and n > 0:
        top5 = df["Author"].value_counts().head(5).sum()
        m["concentration_top5"] = round(100 * top5 / n, 1)
    else:
        m["concentration_top5"] = 0.0

    # agressivité moyenne normalisée (0-3 -> 0-100)
    if "agressivite" in df.columns:
        agg = pd.to_numeric(df["agressivite"], errors="coerce").fillna(0)
        m["agressivite_moyenne"] = round(float(agg.mean()), 2)
        m["score_agressivite"] = round(100 * m["agressivite_moyenne"] / 3, 1)
    else:
        m["agressivite_moyenne"] = 0.0
        m["score_agressivite"] = 0.0

    # accélération de volume (dernier jour vs moyenne quotidienne)
    if "DateOnly" in df.columns:
        vol = df.groupby("DateOnly").size()
        if len(vol) > 1:
            m["score_volume"] = min(100.0, round(100 * vol.iloc[-1] / max(vol.mean(), 1), 1))
        else:
            m["score_volume"] = 50.0
    else:
        m["score_volume"] = 50.0

    return m


def risk_score(metrics: dict) -> dict:
    """
    Score de risque global sur 100 (pondération de la section 10.2) :
        30% sentiment négatif
      + 25% volume / accélération
      + 20% viralité
      + 15% concentration des auteurs
      + 10% agressivité
    """
    score = (
        0.30 * metrics.get("pct_negatif", 0)
        + 0.25 * metrics.get("score_volume", 0)
        + 0.20 * metrics.get("score_viralite", 0)
        + 0.15 * metrics.get("concentration_top5", 0)
        + 0.10 * metrics.get("score_agressivite", 0)
    )
    score = round(min(max(score, 0), 100), 1)

    if score <= 25:
        niveau = "faible"
    elif score <= 50:
        niveau = "modéré"
    elif score <= 75:
        niveau = "élevé"
    else:
        niveau = "critique"

    return {"score": score, "niveau": niveau}


# ---------------------------------------------------------------------------
# 10.3 — Interprétations automatiques
# ---------------------------------------------------------------------------
def interpret(metrics: dict, gini_impact: Optional[float] = None) -> list[str]:
    """Génère des phrases d'interprétation selon les seuils (section 10.3)."""
    out: list[str] = []

    if metrics.get("pct_negatif", 0) > 60:
        out.append(
            "Sentiment négatif > 60 % : la perception est fortement défavorable. "
            "Une réponse publique est recommandée."
        )
    if gini_impact is not None and gini_impact > 0.8:
        out.append(
            "Gini d'impact > 0.8 : quelques publications concentrent l'essentiel de "
            "l'impact. Il faut identifier les relais principaux."
        )
    if metrics.get("concentration_top5", 0) > 40:
        out.append(
            "Les 5 premiers auteurs concentrent > 40 % du volume : "
            "risque de concentration ou d'amplification coordonnée."
        )
    if metrics.get("score_agressivite", 0) >= 50:
        out.append(
            "Agressivité élevée : le débat se durcit, surveiller les attaques personnelles."
        )
    if metrics.get("score_volume", 0) > 70:
        out.append(
            "Volume en forte accélération : la crise gagne en intensité sur la période récente."
        )
    if not out:
        out.append("Aucun signal critique franchi : situation à surveiller sans alerte majeure.")
    return out


# ---------------------------------------------------------------------------
# 10.1 & 10.4 — Synthèse exécutive + conclusion
# ---------------------------------------------------------------------------
_ACTIONS = {
    "faible": "Surveillance de routine. Pas de communication d'urgence.",
    "modéré": "Préparer des éléments de langage factuels et surveiller l'évolution.",
    "élevé": "Activer la cellule de crise : réponse publique factuelle sous 24h.",
    "critique": "Réponse immédiate coordonnée, porte-parole désigné, suivi en continu.",
}


def executive_summary(df: pd.DataFrame, gini_impact: Optional[float] = None) -> dict:
    """
    Produit la synthèse exécutive complète (sections 10.1, 10.2, 10.4).

    Returns:
        dict prêt à afficher : niveau, score, diagnostic, importance,
        interpretations, conclusion, priorite, action.
    """
    metrics = compute_metrics(df)
    rs = risk_score(metrics)
    interpretations = interpret(metrics, gini_impact)

    diagnostic = (
        f"{metrics['pct_negatif']}% de messages négatifs, "
        f"viralité moyenne {metrics['viralite_moyenne']}, "
        f"concentration top-5 auteurs {metrics['concentration_top5']}%, "
        f"agressivité moyenne {metrics['agressivite_moyenne']}/3."
    )
    importance = (
        "Une perception défavorable couplée à une forte diffusion peut dégrader durablement "
        "l'image de l'organisation si elle n'est pas adressée."
    )
    action = _ACTIONS[rs["niveau"]]

    return {
        "niveau": rs["niveau"],
        "score": rs["score"],
        "metrics": metrics,
        "diagnostic": diagnostic,
        "importance": importance,
        "interpretations": interpretations,
        "conclusion": f"Niveau de crise {rs['niveau']} (score {rs['score']}/100). {action}",
        "priorite": {"faible": "basse", "modéré": "moyenne", "élevé": "haute", "critique": "haute"}[rs["niveau"]],
        "action": action,
    }


def render_markdown(summary: dict) -> str:
    """Rend la synthèse exécutive en Markdown (affichable via st.markdown)."""
    interp = "\n".join(f"- {i}" for i in summary["interpretations"])
    return (
        "### Synthèse exécutive\n\n"
        f"**Niveau de crise : {summary['niveau'].upper()}** (score {summary['score']}/100)\n\n"
        f"**Diagnostic :** {summary['diagnostic']}\n\n"
        f"**Pourquoi c'est important :** {summary['importance']}\n\n"
        f"**Interprétations :**\n{interp}\n\n"
        f"**Conclusion :** {summary['conclusion']}\n\n"
        f"**Priorité :** {summary['priorite']}\n\n"
        f"**Prochaine action :** {summary['action']}\n"
    )
