"""
Outils (tools) pour les agents ReAct.
Utilise le cache pour éviter les re-lectures coûteuses du dataset.

Corrections :
- La liste TOOLS est désormais définie À LA FIN du fichier, après toutes les
  fonctions. Auparavant `analyser_sentiment_score` était défini APRÈS TOOLS et
  n'était donc jamais exposé aux agents.
- Chaque outil gère ses erreurs et retourne un texte exploitable (jamais
  d'exception non capturée qui ferait planter l'agent).
- Aucun chemin de fichier codé en dur : tout passe par le cache/config.
"""
from langchain.tools import tool
from utils.cache import load_dataframe, load_dataset_stats
from utils.logging import logger
from sentiment_model import analyser_sentiment_bert


@tool
def charger_dataset() -> str:
    """Charge le dataset actif et retourne ses statistiques globales (volume, colonnes)."""
    try:
        stats = load_dataset_stats()
        return (
            f"Dataset chargé : {stats['total']} messages\n"
            f"Colonnes ({len(stats['colonnes'])}) : {', '.join(stats['colonnes'])}"
        )
    except Exception as e:  # noqa: BLE001
        logger.error("Outil charger_dataset a échoué", exc_info=True)
        return f"Erreur lors du chargement du dataset : {e}"


@tool
def chercher_tweets(mot_cle: str, limite: int = 5) -> str:
    """Cherche des messages contenant un mot-clé dans le corpus actif."""
    try:
        df = load_dataframe()
        # Colonne texte robuste : Full Text Clean sinon Full Text
        text_col = "Full Text Clean" if "Full Text Clean" in df.columns else "Full Text"
        if text_col not in df.columns:
            return "Aucune colonne de texte exploitable dans le dataset."

        results = df[df[text_col].astype(str).str.contains(mot_cle, case=False, na=False)].head(limite)
        if len(results) == 0:
            return f"Aucun message trouvé pour '{mot_cle}'."

        output = f"{len(results)} message(s) trouvé(s) pour '{mot_cle}' :\n\n"
        for _, row in results.iterrows():
            author = row.get("Author", "Inconnu")
            text = str(row[text_col])[:150]
            output += f"- [{author}] {text}...\n\n"
        return output
    except Exception as e:  # noqa: BLE001
        logger.error("Outil chercher_tweets a échoué", exc_info=True)
        return f"Erreur lors de la recherche : {e}"


@tool
def statistiques_crises() -> str:
    """Retourne les statistiques globales du corpus (répartition crise et sentiment)."""
    try:
        stats = load_dataset_stats()
        output = f"STATISTIQUES DU CORPUS\n======================\nTotal messages : {stats['total']}\n"
        if stats["crises"]:
            output += "\nRépartition par crise :\n"
            for crise, count in stats["crises"].items():
                output += f"  - {crise} : {count}\n"
        if stats["sentiments"]:
            output += "\nRépartition par sentiment :\n"
            for sent, count in stats["sentiments"].items():
                output += f"  - {sent} : {count}\n"
        return output
    except Exception as e:  # noqa: BLE001
        logger.error("Outil statistiques_crises a échoué", exc_info=True)
        return f"Erreur lors du calcul des statistiques : {e}"


@tool
def top_tweets_viraux(n: int = 5) -> str:
    """Retourne les N messages les plus viraux (likes + partages)."""
    try:
        df = load_dataframe()
        if "Likes" not in df.columns or "Shares" not in df.columns:
            return "Colonnes Likes/Shares non disponibles dans ce dataset."

        df = df.copy()
        df["Impact"] = df["Likes"].fillna(0) + df["Shares"].fillna(0)
        top = df.nlargest(n, "Impact")
        text_col = "Full Text Clean" if "Full Text Clean" in df.columns else "Full Text"

        output = f"TOP {n} DES MESSAGES LES PLUS VIRAUX :\n\n"
        for _, row in top.iterrows():
            author = row.get("Author", "?")
            impact = int(row["Impact"])
            text = str(row.get(text_col, ""))[:150]
            output += f"- @{author} ({impact} interactions)\n  {text}...\n\n"
        return output
    except Exception as e:  # noqa: BLE001
        logger.error("Outil top_tweets_viraux a échoué", exc_info=True)
        return f"Erreur lors du calcul des tweets viraux : {e}"


@tool
def analyser_sentiment_score(texte: str) -> str:
    """
    Analyse le sentiment d'un texte avec BERT et retourne un score de confiance (0-100%).
    Plus précis qu'une analyse LLM pour le sentiment pur.
    """
    try:
        result = analyser_sentiment_bert(texte)
        return (
            "ANALYSE DE SENTIMENT (BERT)\n"
            "===========================\n"
            f"- Sentiment détecté : {result['label'].upper()}\n"
            f"- Score de confiance : {result['score']}%\n"
            f"- Niveau de confiance : {result.get('confiance', 'N/A')}\n"
            f"- Label brut du modèle : {result.get('label_brut', 'N/A')}\n\n"
            "Interprétation :\n"
            "- Score > 90% = sentiment très clair\n"
            "- 75-90% = sentiment probable\n"
            "- 60-75% = sentiment incertain\n"
            "- < 60% = texte ambigu ou mixte"
        )
    except Exception as e:  # noqa: BLE001
        logger.error("Outil analyser_sentiment_score a échoué", exc_info=True)
        return f"Erreur lors de l'analyse de sentiment : {e}"


# ---------------------------------------------------------------------------
# Liste des outils — DÉFINIE À LA FIN, après toutes les fonctions.
# (Correction du bug : analyser_sentiment_score était auparavant exclu.)
# ---------------------------------------------------------------------------
TOOLS = [
    charger_dataset,
    chercher_tweets,
    statistiques_crises,
    top_tweets_viraux,
    analyser_sentiment_score,
]
