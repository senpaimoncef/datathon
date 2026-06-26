"""
Modèle BERT spécialisé pour l'analyse de sentiment des tweets français.
Utilise camembert (modèle français) + un classifieur de sentiment + émotions.

Améliorations v2 :
- Cache LRU pour éviter les re-calculs BERT coûteux
- Analyse d'émotions granulaires (colère, joie, tristesse, peur, surprise, dégoût)
- Seuil de confiance pour filtrer les prédictions incertaines
- Modèle de fallback (règles simples) si BERT échoue
- Résultat structuré enrichi pour les agents
"""
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
import torch
import hashlib
import time
from typing import Optional, Dict, Any

print("🔄 Chargement du modèle BERT de sentiment...")

# =====================================================================
# CACHE BERT (évite de re-analyser le même texte)
# =====================================================================
_bert_cache: Dict[str, tuple[float, dict]] = {}
BERT_CACHE_TTL = 7200  # 2 heures

def _cache_key(texte: str, prefix: str = "sentiment") -> str:
    """Génère une clé de cache pour un texte."""
    return f"{prefix}:{hashlib.md5(texte.encode()).hexdigest()}"

def _get_cached(texte: str, prefix: str = "sentiment") -> Optional[dict]:
    """Récupère un résultat BERT en cache."""
    key = _cache_key(texte, prefix)
    if key in _bert_cache:
        timestamp, result = _bert_cache[key]
        if time.time() - timestamp < BERT_CACHE_TTL:
            return result
        del _bert_cache[key]
    return None

def _set_cache(texte: str, result: dict, prefix: str = "sentiment") -> None:
    """Stocke un résultat BERT dans le cache."""
    key = _cache_key(texte, prefix)
    _bert_cache[key] = (time.time(), result)

def clear_bert_cache() -> int:
    """Vide le cache BERT. Retourne le nombre d'entrées supprimées."""
    n = len(_bert_cache)
    _bert_cache.clear()
    return n

def get_bert_cache_stats() -> dict:
    """Statistiques du cache BERT."""
    return {"size": len(_bert_cache), "ttl_hours": BERT_CACHE_TTL / 3600}

# =====================================================================
# MODÈLE PRINCIPAL : Sentiment
# =====================================================================
# 🛠️ FIX : Contourner le bug tiktoken/sentencepiece en forçant use_fast=False
tokenizer = AutoTokenizer.from_pretrained(
    "cmarkea/distilcamembert-base-sentiment", 
    use_fast=False
)
model = AutoModelForSequenceClassification.from_pretrained(
    "cmarkea/distilcamembert-base-sentiment"
)

sentiment_analyzer = pipeline(
    "sentiment-analysis",
    model=model,
    tokenizer=tokenizer,
    truncation=True,
    max_length=512,
    device=0 if torch.cuda.is_available() else -1
)

print("✅ Modèle BERT de sentiment chargé avec succès !")

# =====================================================================
# MODÈLE SECONDAIRE : Émotions granulaires (optionnel)
# =====================================================================
_emotion_analyzer = None

def _load_emotion_model():
    """Charge le modèle d'émotions (lazy loading pour mémoire)."""
    global _emotion_analyzer
    if _emotion_analyzer is None:
        try:
            print("🔄 Chargement du modèle BERT d'émotions...")
            # Modèle multilingue pour les émotions
            emotion_tokenizer = AutoTokenizer.from_pretrained(
                "bhadresh-savani/distilbert-base-uncased-emotion",
                use_fast=False
            )
            emotion_model = AutoModelForSequenceClassification.from_pretrained(
                "bhadresh-savani/distilbert-base-uncased-emotion"
            )
            _emotion_analyzer = pipeline(
                "text-classification",
                model=emotion_model,
                tokenizer=emotion_tokenizer,
                truncation=True,
                max_length=512,
                top_k=None,  # Retourne tous les scores
                device=0 if torch.cuda.is_available() else -1
            )
            print("✅ Modèle d'émotions chargé avec succès !")
        except Exception as e:
            print(f"⚠️ Impossible de charger le modèle d'émotions : {e}")
            _emotion_analyzer = "unavailable"
    return _emotion_analyzer if _emotion_analyzer != "unavailable" else None

# =====================================================================
# MODÈLE DE FALLBACK : Analyse par règles
# =====================================================================
def _fallback_analyse(texte: str) -> dict:
    """
    Analyse de sentiment par règles simples (fallback si BERT échoue).
    Utilise des mots-clés français pour estimer le sentiment.
    """
    texte_lower = texte.lower()
    
    # Mots-clés négatifs
    mots_negatifs = [
        "insulte", "scandale", "honte", "corruption", "copinage", "arnaque",
        "incompétent", "inutile", "détester", "rage", "colère", "triste",
        "dégoût", "horrible", "terrible", "nul", "nulle", "pourri",
        "gâchis", "mépris", "manipulation", "mensonge", "hypocrite",
        "casser", "détruire", "violence", "agresser", "haine", "haineux"
    ]
    
    # Mots-clés positifs
    mots_positifs = [
        "bravo", "super", "excellent", "génial", "formidable", "merveilleux",
        "magnifique", "incroyable", "parfait", "soutien", "merci",
        "félicitations", "respect", "admirable", "brillant", "utile",
        "nécessaire", "important", "bonne initiative", "enfin",
        "espérer", "confiance", "espoir", "positif", "bien"
    ]
    
    score_neg = sum(1 for mot in mots_negatifs if mot in texte_lower)
    score_pos = sum(1 for mot in mots_positifs if mot in texte_lower)
    
    if score_neg > score_pos:
        return {
            "label": "négatif",
            "score": min(70 + (score_neg - score_pos) * 10, 95),
            "confiance": "Faible (fallback)",
            "label_brut": "NEGATIVE (fallback)"
        }
    elif score_pos > score_neg:
        return {
            "label": "positif",
            "score": min(70 + (score_pos - score_neg) * 10, 95),
            "confiance": "Faible (fallback)",
            "label_brut": "POSITIVE (fallback)"
        }
    else:
        return {
            "label": "neutre",
            "score": 50.0,
            "confiance": "Faible (fallback)",
            "label_brut": "NEUTRAL (fallback)"
        }


# =====================================================================
# FONCTION PRINCIPALE : Analyse de sentiment avec BERT + cache + fallback
# =====================================================================
def analyser_sentiment_bert(
    texte: str,
    seuil_confiance: float = 10.0,
    avec_emotions: bool = True
) -> dict:
    """
    Analyse le sentiment d'un texte avec BERT (avec cache et fallback).
    
    Args:
        texte: Le texte à analyser
        seuil_confiance: Score minimum pour considérer la prédiction comme fiable
        avec_emotions: Si True, charge aussi l'analyse d'émotions granulaires
    
    Retourne:
        dict avec label, score, confiance, label_brut, et éventuellement emotions
    """
    if not texte or not isinstance(texte, str):
        return {
            "label": "NEUTRE",
            "score": 0.0,
            "confiance": "N/A",
            "label_brut": "NONE",
            "emotions": {},
            "fiable": False
        }
    
    # Vérifier le cache
    cached = _get_cached(texte)
    if cached is not None:
        return cached
    
    # Limiter la longueur
    texte_clean = texte[:500]
    
    try:
        result = sentiment_analyzer(texte_clean)[0]
        
        # Mapper les labels (CamemBERT retourne souvent POSITIVE/NEGATIVE ou 1 to 5 stars)
        label_map = {
            'POSITIVE': 'positif',
            'NEGATIVE': 'négatif',
            'NEUTRAL': 'neutre',
            '5 stars': 'positif',
            '4 stars': 'positif',
            '3 stars': 'neutre',
            '2 stars': 'négatif',
            '1 star': 'négatif',
        }
        
        label_brut = result['label']
        label = label_map.get(label_brut.upper(), label_brut.lower())
        score = round(result['score'] * 100, 2)
        
        # Interprétation du score
        if score >= 90:
            confiance = "Très haute"
        elif score >= 75:
            confiance = "Haute"
        elif score >= 60:
            confiance = "Moyenne"
        else:
            confiance = "Faible (incertain)"
        
        # Vérifier le seuil de confiance
        fiable = score >= seuil_confiance
        
        output = {
            "label": label,
            "score": score,
            "confiance": confiance,
            "label_brut": label_brut,
            "fiable": fiable,
        }
        
        # Ajouter les émotions si demandé
        if avec_emotions:
            emotions = analyser_emotions_bert(texte_clean)
            if emotions:
                output["emotions"] = emotions
                # Ajouter l'émotion dominante
                if emotions:
                    emotion_dominante = max(emotions, key=emotions.get)
                    output["emotion_dominante"] = emotion_dominante
                    output["emotion_dominante_score"] = emotions[emotion_dominante]
        
        # Mettre en cache
        _set_cache(texte, output)
        
        return output
    
    except Exception as e:
        # Fallback : utiliser l'analyse par règles
        fallback = _fallback_analyse(texte_clean)
        fallback["label_brut"] = f"{fallback['label_brut']} (BERT error: {str(e)[:50]})"
        fallback["fiable"] = False
        
        # Mettre en cache même le fallback (pour éviter de re-tenter BERT)
        _set_cache(texte, fallback)
        
        return fallback


# =====================================================================
# ANALYSE DES ÉMOTIONS GRANULAIRES
# =====================================================================
def analyser_emotions_bert(texte: str) -> Optional[Dict[str, float]]:
    """
    Analyse les émotions granulaires d'un texte.
    
    Retourne un dict des scores pour chaque émotion :
    - anger, fear, joy, sadness, surprise, love
    
    Args:
        texte: Le texte à analyser
    
    Returns:
        Dict {emotion: score} ou None si le modèle n'est pas disponible
    """
    if not texte or not isinstance(texte, str):
        return None
    
    # Vérifier le cache émotion
    cached = _get_cached(texte, prefix="emotion")
    if cached is not None:
        return cached
    
    emotion_model = _load_emotion_model()
    if emotion_model is None:
        return None
    
    try:
        result = emotion_model(texte[:500])
        
        # Le modèle bhadresh-savani/distilbert-base-uncased-emotion retourne
        # une liste de dicts ou un dict selon la config
        emotions = {}
        if isinstance(result, list):
            for item in result:
                if isinstance(item, dict):
                    emotions[item['label']] = round(item['score'] * 100, 2)
        elif isinstance(result, dict):
            emotions = {k: round(v * 100, 2) for k, v in result.items()}
        
        # Traduire les émotions en français
        traduction_emotions = {
            'anger': 'colère',
            'fear': 'peur',
            'joy': 'joie',
            'sadness': 'tristesse',
            'surprise': 'surprise',
            'love': 'amour',
            'disgust': 'dégoût',
        }
        
        emotions_fr = {}
        for en, fr in traduction_emotions.items():
            if en in emotions:
                emotions_fr[fr] = emotions[en]
            elif en.title() in emotions:
                emotions_fr[fr] = emotions[en.title()]
            elif en.upper() in emotions:
                emotions_fr[fr] = emotions[en.upper()]
        
        # Mettre en cache
        if emotions_fr:
            _set_cache(texte, emotions_fr, prefix="emotion")
        
        return emotions_fr if emotions_fr else None
    
    except Exception as e:
        print(f"⚠️ Erreur analyse émotions : {e}")
        return None


# =====================================================================
# FONCTION UTILITAIRE : Analyse enrichie pour les agents
# =====================================================================
def analyser_pour_agent(texte: str, seuil_confiance: float = 10.0) -> dict:
    """
    Analyse enrichie spécialement conçue pour être passée aux agents.
    Combine sentiment + émotions + métadonnées.
    
    Retourne un dict prêt à être injecté dans le contexte des agents.
    """
    resultat = analyser_sentiment_bert(texte, seuil_confiance=seuil_confiance, avec_emotions=True)
    
    # Résumé textuel pour l'agent
    if resultat.get("emotion_dominante"):
        resume = (
            f"📊 **Analyse BERT** : Sentiment **{resultat['label']}** "
            f"(confiance: {resultat['confiance']} - {resultat['score']}%)\n"
            f"🎭 **Émotion dominante** : {resultat['emotion_dominante']} "
            f"({resultat.get('emotion_dominante_score', 'N/A')}%)\n"
            f"{'✅ Prédiction fiable' if resultat.get('fiable') else '⚠️ Prédiction peu fiable (score bas)'}"
        )
    else:
        resume = (
            f"📊 **Analyse BERT** : Sentiment **{resultat['label']}** "
            f"(confiance: {resultat['confiance']} - {resultat['score']}%)\n"
            f"{'✅ Prédiction fiable' if resultat.get('fiable') else '⚠️ Prédiction peu fiable (score bas)'}"
        )
    
    resultat["resume_pour_agent"] = resume
    
    # Ajouter les émotions sous forme textuelle pour l'agent
    if resultat.get("emotions"):
        emotions_text = ", ".join(
            f"{emotion}: {score}%" 
            for emotion, score in sorted(
                resultat["emotions"].items(), 
                key=lambda x: x[1], 
                reverse=True
            )[:3]
        )
        resultat["emotions_resume"] = emotions_text
    else:
        resultat["emotions_resume"] = "Non disponible"
    
    return resultat