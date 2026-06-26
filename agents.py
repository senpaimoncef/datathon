"""
Agents IA spécialisés pour l'analyse de crise informationnelle.
Orchestration via LangGraph (agents ReAct).

Améliorations v3 :
- Suppression de l'import `ollama` inutilisé.
- Exécution sécurisée des agents via `safe_invoke_agent()` (capture d'erreurs,
  log complet, statut clair) -> plus d'effet domino : si un agent échoue, le
  pipeline continue avec un fallback.
- Prompts pilotés par la configuration de crise (configs/crises/<id>.yml) :
  le projet n'est plus codé en dur pour le CNC.
- L'orchestrateur retourne un statut réel par agent (OK / fallback / erreur),
  l'horodatage et le temps de réponse de chacun.
- Contexte BERT injecté (économie de tokens) conservé.
"""
import time
from datetime import datetime
from typing import Dict, Any, Optional, Callable

from langchain_mistralai import ChatMistralAI
from langgraph.prebuilt import create_react_agent

from config import MISTRAL_API_KEY, MISTRAL_MODEL
from tools import TOOLS
from utils.logging import logger, log_llm_call, log_llm_response
from sentiment_model import analyser_pour_agent
from crisis_config import load_crisis_config

# Coût estimé par token Mistral Large (approximatif)
COST_PER_INPUT_TOKEN = 0.000002   # ~$2/M tokens
COST_PER_OUTPUT_TOKEN = 0.000006  # ~$6/M tokens


def get_llm(temperature: float = 0.2) -> ChatMistralAI:
    """Crée une instance du modèle Mistral."""
    return ChatMistralAI(
        model=MISTRAL_MODEL,
        api_key=MISTRAL_API_KEY,
        temperature=temperature,
    )


def estimate_cost(text: str, response_length: int = 500) -> float:
    """Estime le coût d'un appel LLM (approximation ~4 chars/token)."""
    input_tokens = len(text) / 4
    output_tokens = response_length / 4
    return (input_tokens * COST_PER_INPUT_TOKEN) + (output_tokens * COST_PER_OUTPUT_TOKEN)


# =====================================================================
# EXÉCUTION SÉCURISÉE D'UN AGENT (anti effet-domino)
# =====================================================================
def safe_invoke_agent(agent_name: str, agent: Any, prompt: str) -> Dict[str, Any]:
    """
    Exécute un agent de façon sécurisée.

    - capture toute exception ;
    - logue l'erreur complète (stacktrace) ;
    - retourne un statut clair et structuré ;
    - n'interrompt JAMAIS le pipeline (l'appelant décide du fallback).

    Returns:
        {agent, success, output, error, duration, timestamp}
    """
    start = time.time()
    timestamp = datetime.now().isoformat(timespec="seconds")
    try:
        result = agent.invoke({"messages": [("user", prompt)]})
        output = result["messages"][-1].content
        duration = round(time.time() - start, 2)
        logger.info("Agent %s OK (%.2fs)", agent_name, duration)
        return {
            "agent": agent_name,
            "success": True,
            "output": output,
            "error": None,
            "duration": duration,
            "timestamp": timestamp,
        }
    except Exception as e:  # noqa: BLE001
        duration = round(time.time() - start, 2)
        logger.error("Erreur agent %s", agent_name, exc_info=True)
        return {
            "agent": agent_name,
            "success": False,
            "output": None,
            "error": str(e),
            "duration": duration,
            "timestamp": timestamp,
        }


# =====================================================================
# CONTEXTE BERT (sentiment + émotions, local et gratuit)
# =====================================================================
def get_contexte_bert(tweet: str, seuil_confiance: float = 10.0) -> Optional[str]:
    """Analyse BERT et renvoie un bloc de contexte à injecter dans les prompts."""
    try:
        bert = analyser_pour_agent(tweet, seuil_confiance=seuil_confiance)
        fiabilite = "Fiable" if bert.get("fiable") else "Peu fiable"
        if bert.get("emotion_dominante"):
            return (
                "=== ANALYSE BERT (locale, gratuite) ===\n"
                f"- Sentiment : {bert['label'].upper()} ({bert['score']}% - {fiabilite})\n"
                f"- Émotion dominante : {bert['emotion_dominante']} ({bert.get('emotion_dominante_score', 'N/A')}%)\n"
                f"- Toutes émotions : {bert.get('emotions_resume', 'N/A')}\n"
                "======================================="
            )
        return (
            "=== ANALYSE BERT (locale, gratuite) ===\n"
            f"- Sentiment : {bert['label'].upper()} ({bert['score']}% - {fiabilite})\n"
            "- Émotions : non disponibles\n"
            "======================================="
        )
    except Exception as e:  # noqa: BLE001
        logger.warning("get_contexte_bert a échoué : %s", e)
        return None


def _crise_header(cfg: dict) -> str:
    """Bloc de contexte de crise commun aux 3 agents (piloté par la config)."""
    faits = "\n".join(f"  - {f}" for f in cfg.get("faits_valides", [])) or "  - (aucun fait fourni)"
    interdits = ", ".join(cfg.get("mots_interdits", [])) or "(aucun)"
    ton = ", ".join(cfg.get("ton_recommande", [])) or "factuel, calme"
    narratifs = ", ".join(cfg.get("narratifs", [])) or "(à identifier)"
    return (
        f"CONTEXTE DE CRISE\n"
        f"- Organisation : {cfg.get('organisation')}\n"
        f"- Secteur : {cfg.get('secteur')}\n"
        f"- Description : {cfg.get('description')}\n"
        f"- Narratifs connus : {narratifs}\n"
        f"- Faits validés (à utiliser, ne pas inventer) :\n{faits}\n"
        f"- Mots INTERDITS dans toute production : {interdits}\n"
        f"- Ton recommandé : {ton}\n"
    )


# =====================================================================
# AGENTS (prompts enrichis, pilotés par la config de crise)
# =====================================================================
def create_agent_analyste(contexte_bert: Optional[str] = None, cfg: Optional[dict] = None) -> Any:
    """Agent Analyste : diagnostic structuré de la crise."""
    cfg = cfg or load_crisis_config()
    llm = get_llm()
    bert_section = f"\nContexte BERT :\n{contexte_bert}\n" if contexte_bert else "\n(Aucune analyse BERT préalable.)\n"
    system_prompt = (
        f"Tu es un ANALYSTE expert en crise informationnelle.\n\n{_crise_header(cfg)}\n"
        "Produis un rapport STRUCTURÉ avec des titres clairs couvrant :\n"
        "1. Résumé de la crise\n2. Narratifs dominants\n3. Signaux faibles\n4. Signaux forts\n"
        "5. Publics impliqués\n6. Niveau de risque (faible/modéré/élevé/critique)\n"
        "7. Messages représentatifs\n8. Évolution temporelle\n9. Facteurs d'amplification\n"
        "10. Limites de l'analyse\n"
        f"{bert_section}"
        "Utilise les outils pour chercher des messages dans le corpus. Sois FACTUEL et NEUTRE."
    )
    return create_react_agent(llm, TOOLS, prompt=system_prompt)


def create_agent_stratege(contexte_bert: Optional[str] = None, cfg: Optional[dict] = None) -> Any:
    """Agent Stratège : diagnostic stratégique et recommandations."""
    cfg = cfg or load_crisis_config()
    llm = get_llm()
    bert_section = f"\nContexte émotionnel BERT :\n{contexte_bert}\n" if contexte_bert else "\n(Aucune donnée BERT.)\n"
    system_prompt = (
        f"Tu es un STRATÈGE en communication de crise.\n\n{_crise_header(cfg)}\n"
        "À partir de l'analyse fournie, produis un plan STRUCTURÉ avec titres :\n"
        "1. Diagnostic stratégique\n2. Niveau d'urgence\n3. Objectifs de communication\n"
        "4. Publics prioritaires\n5. Risques à éviter\n6. Recommandations immédiates\n"
        "7. Recommandations à 24h\n8. Recommandations à 72h\n9. Éléments de langage\n"
        "10. Posture recommandée\n11. Canaux recommandés\n"
        f"{bert_section}"
        "Règles : répondre aux arguments (pas aux émotions), s'appuyer sur les faits validés, "
        "rester apolitique, ne jamais publier sans validation humaine."
    )
    return create_react_agent(llm, TOOLS, prompt=system_prompt)


def create_agent_redacteur(contexte_bert: Optional[str] = None, cfg: Optional[dict] = None) -> Any:
    """Agent Rédacteur : production des messages de crise."""
    cfg = cfg or load_crisis_config()
    llm = get_llm(temperature=0.7)
    bert_section = f"\nContexte émotionnel BERT :\n{contexte_bert}\n" if contexte_bert else "\n(Aucune donnée BERT.)\n"
    system_prompt = (
        f"Tu es un RÉDACTEUR expert en communication de crise.\n\n{_crise_header(cfg)}\n"
        "À partir de la stratégie fournie, rédige des productions STRUCTURÉES avec titres :\n"
        "1. Communiqué institutionnel\n2. Message court réseaux sociaux (<= 280 car.)\n"
        "3. Réponse pédagogique\n4. Q/R de crise (3 à 5 questions)\n"
        "5. Éléments de langage pour porte-parole\n"
        "6. Version sobre\n7. Version empathique\n8. Version factuelle\n"
        f"{bert_section}"
        "Respecte le ton recommandé, évite strictement les mots interdits, reste factuel. "
        "Rappelle en fin de sortie que ces messages doivent être validés par un humain avant publication."
    )
    return create_react_agent(llm, TOOLS, prompt=system_prompt)


# =====================================================================
# FALLBACKS (si un agent échoue, on continue le pipeline)
# =====================================================================
def _fallback_strategie(analyse_text: Optional[str], cfg: dict) -> str:
    return (
        "[STRATÉGIE DE SECOURS — générée automatiquement, agent stratège indisponible]\n\n"
        "1. Diagnostic stratégique : analyse complète indisponible, prudence requise.\n"
        "2. Niveau d'urgence : à confirmer manuellement.\n"
        "3. Objectifs : rétablir les faits, rassurer, éviter l'amplification.\n"
        f"4. Publics prioritaires : parties prenantes de {cfg.get('organisation')}.\n"
        "5. Risques à éviter : sur-réaction, ton polémique, communication non validée.\n"
        "6. Recommandations immédiates : surveiller, préparer des éléments factuels.\n"
        "7-8. 24h/72h : valider les faits, désigner un porte-parole, suivre l'évolution.\n"
        "9. Éléments de langage : s'appuyer uniquement sur les faits validés.\n"
        "10. Posture : factuelle et calme. 11. Canaux : officiels.\n\n"
        "⚠️ Stratégie issue d'un FALLBACK : à relancer / valider par un humain."
    )


def _fallback_redaction(strategie_text: Optional[str], cfg: dict) -> str:
    org = cfg.get("organisation", "L'organisation")
    return (
        "[BROUILLON MINIMAL — généré automatiquement, agent rédacteur indisponible]\n\n"
        "Communiqué (brouillon) :\n"
        f"{org} a connaissance des discussions en cours. Nous rappelons les faits établis "
        "et restons mobilisés pour apporter des informations vérifiées.\n\n"
        "Message court : Nous suivons la situation et communiquerons des éléments factuels prochainement.\n\n"
        "⚠️ Brouillon de FALLBACK : à relancer / réécrire et à valider par un humain avant publication."
    )


# =====================================================================
# ORCHESTRATEUR ROBUSTE
# =====================================================================
def orchestrer_crise(tweet_a_analyser: str, crise_id: Optional[str] = None) -> Dict[str, Any]:
    """
    Enchaîne les 3 agents de façon robuste sur un message.

    Garanties :
    - Aucun agent ne fait planter le pipeline (safe_invoke_agent + fallbacks).
    - Retourne un statut réel par agent : "ok", "fallback" ou "erreur".

    Returns:
        dict avec : tweet_original, analyse, strategie, messages, analyse_bert,
        contexte_bert_injecte, cout_total, duree_totale, statuts.
    """
    cfg = load_crisis_config(crise_id)
    logger.info("Début pipeline crise | crise=%s | tweet=%.80s...", cfg.get("crise_id"), tweet_a_analyser)
    start_time = time.time()
    total_cost = 0.0
    statuts: Dict[str, Dict[str, Any]] = {}

    # Étape 0 : BERT
    contexte_bert = get_contexte_bert(tweet_a_analyser)

    # Étape 1 : Analyste
    analyste = create_agent_analyste(contexte_bert=contexte_bert, cfg=cfg)
    user_msg = f"Analyse ce message :\n\n{tweet_a_analyser}"
    r1 = safe_invoke_agent("analyste", analyste, user_msg)
    if r1["success"]:
        analyse_text = r1["output"]
        statuts["analyste"] = {"etat": "ok", **{k: r1[k] for k in ("duration", "timestamp", "error")}}
    else:
        analyse_text = f"[Analyse indisponible : {r1['error']}]"
        statuts["analyste"] = {"etat": "erreur", **{k: r1[k] for k in ("duration", "timestamp", "error")}}
    total_cost += estimate_cost(tweet_a_analyser, len(analyse_text or "")) * (0.7 if contexte_bert else 1.0)
    log_llm_call("Analyste", tweet_a_analyser, r1["duration"])

    # Étape 2 : Stratège (n'est PAS bloqué par l'échec de l'analyste)
    stratege = create_agent_stratege(contexte_bert=contexte_bert, cfg=cfg)
    r2 = safe_invoke_agent("stratege", stratege, f"Analyse reçue :\n{analyse_text}\n\nPropose une stratégie.")
    if r2["success"]:
        strategie_text = r2["output"]
        statuts["stratege"] = {"etat": "ok", **{k: r2[k] for k in ("duration", "timestamp", "error")}}
    else:
        # Fallback : on continue malgré tout
        strategie_text = _fallback_strategie(analyse_text, cfg)
        statuts["stratege"] = {"etat": "fallback", **{k: r2[k] for k in ("duration", "timestamp", "error")}}
    total_cost += estimate_cost(analyse_text or "", len(strategie_text)) * (0.7 if contexte_bert else 1.0)

    # Étape 3 : Rédacteur (n'est PAS bloqué par l'échec du stratège)
    redacteur = create_agent_redacteur(contexte_bert=contexte_bert, cfg=cfg)
    r3 = safe_invoke_agent("redacteur", redacteur, f"Stratégie reçue :\n{strategie_text}\n\nRédige les messages.")
    if r3["success"]:
        messages_text = r3["output"]
        statuts["redacteur"] = {"etat": "ok", **{k: r3[k] for k in ("duration", "timestamp", "error")}}
    else:
        messages_text = _fallback_redaction(strategie_text, cfg)
        statuts["redacteur"] = {"etat": "fallback", **{k: r3[k] for k in ("duration", "timestamp", "error")}}
    total_cost += estimate_cost(strategie_text, len(messages_text)) * (0.7 if contexte_bert else 1.0)

    total_duration = round(time.time() - start_time, 2)
    logger.info("Pipeline terminé | %.2fs | statuts=%s", total_duration,
                {k: v["etat"] for k, v in statuts.items()})

    # Rapport BERT complet
    analyse_bert_complete = None
    if contexte_bert:
        try:
            from sentiment_model import analyser_sentiment_bert
            analyse_bert_complete = analyser_sentiment_bert(tweet_a_analyser, seuil_confiance=10.0, avec_emotions=True)
        except Exception:  # noqa: BLE001
            analyse_bert_complete = None

    return {
        "tweet_original": tweet_a_analyser,
        "analyse": analyse_text,
        "strategie": strategie_text,
        "messages": messages_text,
        "analyse_bert": analyse_bert_complete,
        "contexte_bert_injecte": contexte_bert,
        "cout_total": round(total_cost, 4),
        "duree_totale": total_duration,
        "statuts": statuts,
    }


def relancer_agent(nom_agent: str, contexte: str, crise_id: Optional[str] = None) -> Dict[str, Any]:
    """
    Relance UN seul agent (pour le bouton 'Relancer l'agent' dans l'UI).

    Args:
        nom_agent: "analyste" | "stratege" | "redacteur"
        contexte: texte d'entrée (message brut, analyse, ou stratégie selon l'agent)
    """
    cfg = load_crisis_config(crise_id)
    contexte_bert = get_contexte_bert(contexte)
    factory: Dict[str, Callable] = {
        "analyste": create_agent_analyste,
        "stratege": create_agent_stratege,
        "redacteur": create_agent_redacteur,
    }
    if nom_agent not in factory:
        return {"agent": nom_agent, "success": False, "output": None, "error": "Agent inconnu"}
    agent = factory[nom_agent](contexte_bert=contexte_bert, cfg=cfg)
    return safe_invoke_agent(nom_agent, agent, contexte)
