"""
Application Streamlit - Cellule de Crise CNC.
Interface utilisateur pour les 3 agents IA spécialisés.
"""
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import json
import io
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Optional

from agents import (
    orchestrer_crise,
    create_agent_analyste,
    estimate_cost,
)
from services.pdf import generate_pdf_report
from services.history import history, AnalysisRecord
from utils.cache import load_dataframe, load_dataset_stats, get_cache_stats
from utils.logging import logger

# =====================================================================
# Configuration de la page
# =====================================================================
st.set_page_config(
    page_title="🛡️ Cellule de Crise CNC - Agents IA",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =====================================================================
# Sidebar
# =====================================================================
with st.sidebar:
    st.title("🎬 CNC Crisis Cell")
    st.markdown("---")

    st.header("⚙️ Configuration")
    st.info("🤖 Modèle : Mistral Large + BERT (sentiment)")
    st.info("📊 Corpus : 5 601 tweets CNC")
    st.info(f"💰 Coût estimé/tweet : ~${estimate_cost('Tweet test (200 chars)', 800):.4f}")

    st.markdown("---")
    st.markdown("**3 Agents spécialisés :**")
    st.markdown("1. 🔍 **Analyste** - Classifie le tweet")
    st.markdown("2. 🎯 **Stratège** - Définit la stratégie")
    st.markdown("3. ✍️ **Rédacteur** - Rédige la réponse")
    
    st.markdown("---")
    st.markdown("**🧠 Modèles IA :**")
    st.markdown("• **Mistral Large** : Raisonnement stratégique")
    st.markdown("• **BERT (CamemBERT)** : Classification sentiment (93% précision)")

    # Stats cache
    with st.expander("📦 Cache stats"):
        cache_stats = get_cache_stats()
        st.metric("API cache entries", cache_stats["api_cache_size"])
        st.metric("CSV cache entries", cache_stats["csv_cache_size"])
        
        # Stats cache BERT
        try:
            from sentiment_model import get_bert_cache_stats, clear_bert_cache
            bert_cache = get_bert_cache_stats()
            col1, col2 = st.columns(2)
            with col1:
                st.metric("BERT cache entries", bert_cache["size"])
            with col2:
                if st.button("🗑️ Vider cache BERT", key="clear_bert"):
                    cleared = clear_bert_cache()
                    st.success(f"✅ Cache BERT vidé ({cleared} entrées)")
                    st.rerun()
        except ImportError:
            st.warning("BERT non disponible")

    # Historique sidebar
    st.markdown("---")
    st.header("📜 Historique")
    history_stats = history.get_stats()
    st.metric("Analyses totales", history_stats["total"])
    if history_stats["total"] > 0:
        st.metric("Coût total", f"${history_stats['total_cost']:.4f}")

# =====================================================================
# Titre principal
# =====================================================================
st.title("🎬 Cellule de Crise CNC - Agents IA")
st.markdown("---")

# =====================================================================
# Tabs
# =====================================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "🚨 Analyse d'un tweet",
    "📊 Dashboard dynamique",
    "📜 Historique",
    "ℹ️ À propos",
])

# =====================================================================
# TAB 1 : Analyse d'un tweet OU upload CSV
# =====================================================================
with tab1:
    st.header("🚨 Analyser des tweets de crise")

    # Choix du mode
    mode = st.radio(
        "Choisis ton mode d'analyse :",
        ["📝 Tweet unique", "📁 Upload CSV (analyse en masse)"],
        horizontal=True,
    )

    # =================================================================
    # MODE 1 : Tweet unique
    # =================================================================
    if mode == "📝 Tweet unique":
        tweet_input = st.text_area(
            "Colle un tweet à analyser :",
            height=150,
            placeholder="Ex: Le CNC finance des clips qui insultent la France avec l'argent de nos impôts...",
        )

        col1, col2, col3 = st.columns([1, 1, 2])
        with col1:
            bouton_analyse = st.button("🔍 Analyser (Agent 1 + BERT)", type="primary")
        with col2:
            bouton_complet = st.button("🚀 Pipeline complet (3 agents)")

        # Estimation coût
        if tweet_input:
            cost_estimate = estimate_cost(tweet_input, 800) * 3  # 3 agents
            st.caption(f"💰 Coût estimé (3 agents) : ~${cost_estimate:.4f}")

        # Exemples
        with st.expander("📝 Exemples de tweets à tester"):
            st.code("Le CNC finance des clips qui insultent la France avec l'argent de nos impôts !")
            st.code("Ultia a raison de dénoncer le copinage au CNC, c'est scandaleux")
            st.code("Pourquoi le CNC subventionne un rappeur suédois ?")

        # 🔍 BOUTON 1 : Analyse simple (Agent 1 + BERT)
        if bouton_analyse and tweet_input:
            with st.spinner("🔍 Analyse BERT + Agent Analyste..."):
                try:
                    # 🧠 Analyse BERT directe (rapide, locale, gratuite)
                    from sentiment_model import analyser_sentiment_bert
                    sentiment_bert = analyser_sentiment_bert(tweet_input)
                    
                    # 🤖 Analyse complète par l'agent Mistral
                    agent = create_agent_analyste()
                    result = agent.invoke({
                        "messages": [("user", f"Analyse ce tweet : {tweet_input}")]
                    })
                    analyse_text = result['messages'][-1].content

                    st.success("✅ Analyse terminée !")
                    
                    # 📊 Affichage du score BERT en métriques (enrichi v2)
                    st.markdown("### 🧠 Analyse de sentiment (BERT - CamemBERT)")
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric(
                            "🎭 Sentiment (BERT)",
                            sentiment_bert['label'].upper(),
                            delta=f"{sentiment_bert['score']}% confiance"
                        )
                    
                    with col2:
                        fiabilite_display = "✅ Fiable" if sentiment_bert.get('fiable', True) else "⚠️ Peu fiable"
                        st.metric("🔒 Fiabilité", fiabilite_display)
                    
                    with col3:
                        if sentiment_bert.get('emotion_dominante'):
                            st.metric(
                                "🎭 Émotion dominante",
                                sentiment_bert['emotion_dominante'].capitalize(),
                                delta=f"{sentiment_bert.get('emotion_dominante_score', 0)}%"
                            )
                        else:
                            st.metric(
                                "🎭 Confiance",
                                sentiment_bert['confiance'],
                            )
                    
                    # Détail des émotions graphique
                    if sentiment_bert.get('emotions'):
                        st.markdown("**Distribution des émotions :**")
                        emotions = sentiment_bert['emotions']
                        for emotion, score in sorted(emotions.items(), key=lambda x: x[1], reverse=True):
                            cols_e = st.columns([1, 4])
                            with cols_e[0]:
                                st.markdown(f"**{emotion.capitalize()}**")
                            with cols_e[1]:
                                st.progress(min(score / 100, 1.0), text=f"{score:.1f}%")
                    else:
                        st.progress(min(sentiment_bert['score'] / 100, 1.0))
                        st.caption(f"Confiance : {sentiment_bert['confiance']}")
                    
                    st.markdown("---")
                    st.markdown("### 📋 Rapport complet de l'agent (Mistral)")
                    st.markdown(analyse_text)

                    # Sauvegarder dans l'historique
                    record = AnalysisRecord(
                        tweet=tweet_input,
                        analyse=f"**Sentiment BERT** : {sentiment_bert['label'].upper()} ({sentiment_bert['score']}%)\n\n{analyse_text}",
                        mode="simple",
                        token_cost=estimate_cost(tweet_input, len(analyse_text)),
                    )
                    history.add(record)

                except Exception as e:
                    st.error(f"❌ Erreur : {e}")
                    logger.error("Erreur analyse simple", exc_info=True)

        # 🚀 BOUTON 2 : Pipeline complet (3 agents) + Export PDF
        if bouton_complet and tweet_input:
            with st.spinner("🚀 Pipeline complet en cours..."):
                try:
                    result = orchestrer_crise(tweet_input)

                    st.success("✅ Pipeline terminé !")

                    # 🧠 SECTION BERT ENRICHIE (affichée en premier)
                    analyse_bert = result.get('analyse_bert', {})
                    if analyse_bert:
                        with st.expander("🧠 **Analyse BERT enrichie** (local, gratuit)", expanded=True):
                            col_a, col_b, col_c = st.columns(3)
                            with col_a:
                                st.metric(
                                    "🎭 Sentiment",
                                    analyse_bert.get('label', 'N/A').upper(),
                                    delta=f"{analyse_bert.get('score', 0)}% confiance"
                                )
                            with col_b:
                                fiabilite = "✅ Fiable" if analyse_bert.get('fiable') else "⚠️ Peu fiable"
                                st.metric("🔒 Fiabilité", fiabilite)
                            with col_c:
                                if analyse_bert.get('emotion_dominante'):
                                    st.metric(
                                        "🎭 Émotion dominante",
                                        analyse_bert['emotion_dominante'].capitalize(),
                                        delta=f"{analyse_bert.get('emotion_dominante_score', 0)}%"
                                    )
                                else:
                                    st.metric("🎭 Émotion", "N/A (modèle indisponible)")
                            
                            # Détail des émotions graphique
                            if analyse_bert.get('emotions'):
                                st.markdown("**Distribution des émotions :**")
                                emotions = analyse_bert['emotions']
                                # Barre horizontale pour chaque émotion
                                for emotion, score in sorted(emotions.items(), key=lambda x: x[1], reverse=True):
                                    cols_emotion = st.columns([1, 4])
                                    with cols_emotion[0]:
                                        st.markdown(f"**{emotion.capitalize()}**")
                                    with cols_emotion[1]:
                                        st.progress(min(score / 100, 1.0), text=f"{score:.1f}%")
                            
                            # Contexte injecté aux agents
                            if result.get('contexte_bert_injecte'):
                                st.markdown("**Contexte transmis aux agents :**")
                                st.code(result['contexte_bert_injecte'], language="text")
                    
                    # Métriques
                    col_a, col_b, col_c = st.columns(3)
                    with col_a:
                        st.metric("Durée", f"{result['duree_totale']}s")
                    with col_b:
                        st.metric("Coût", f"${result['cout_total']:.4f}")
                    with col_c:
                        _statuts = result.get("statuts", {})
                        _ok = sum(1 for s in _statuts.values() if s.get("etat") == "ok")
                        st.metric("Agents OK", f"{_ok}/{len(_statuts) or 3}")

                    # --- Statut réel par agent (remplace l'ancien "3/3" figé) ---
                    with st.expander("🧩 Statut détaillé des agents", expanded=True):
                        _labels = {"analyste": "Agent analyste", "stratege": "Agent stratège", "redacteur": "Agent rédacteur"}
                        _icones = {"ok": "✅", "fallback": "⚠️", "erreur": "❌"}
                        for _ag, _info in result.get("statuts", {}).items():
                            _etat = _info.get("etat", "?")
                            _ic = _icones.get(_etat, "❓")
                            _dur = _info.get("duration", "?")
                            _ts = _info.get("timestamp", "")
                            st.markdown(f"{_ic} **{_labels.get(_ag, _ag)}** : {_etat} — {_dur}s — {_ts}")
                            if _info.get("error"):
                                st.caption(f"Erreur : {_info['error']}")
                            if _etat in ("erreur", "fallback"):
                                if st.button(f"🔄 Relancer {_labels.get(_ag, _ag)}", key=f"relancer_{_ag}"):
                                    from agents import relancer_agent
                                    _ctx = {"analyste": tweet_input, "stratege": result.get("analyse", ""), "redacteur": result.get("strategie", "")}.get(_ag, tweet_input)
                                    with st.spinner(f"Relance de {_labels.get(_ag, _ag)}..."):
                                        _res = relancer_agent(_ag, _ctx)
                                    if _res.get("success"):
                                        st.success("Agent relancé avec succès :")
                                        st.markdown(_res.get("output", ""))
                                    else:
                                        st.error(f"Échec : {_res.get('error')}")

                    col_a, col_b, col_c = st.columns(3)

                    with col_a:
                        st.markdown("### 🔍 Analyse")
                        st.markdown(result['analyse'])

                    with col_b:
                        st.markdown("### 🎯 Stratégie")
                        st.markdown(result['strategie'])

                    with col_c:
                        st.markdown("### ✍️ Messages")
                        st.markdown(result['messages'])

                    # Sauvegarder dans l'historique
                    record = AnalysisRecord(
                        tweet=tweet_input,
                        analyse=result['analyse'],
                        strategie=result['strategie'],
                        messages=result['messages'],
                        mode="complet",
                        token_cost=result['cout_total'],
                    )
                    history.add(record)

                    # 📥 EXPORT PDF
                    st.markdown("---")
                    pdf_path = generate_pdf_report(
                        tweet_input,
                        result['analyse'],
                        result['strategie'],
                        result['messages'],
                    )

                    with open(pdf_path, "rb") as pdf_file:
                        st.download_button(
                            label="📥 Télécharger le rapport PDF",
                            data=pdf_file,
                            file_name="rapport_crise_cnc.pdf",
                            mime="application/pdf",
                        )

                except Exception as e:
                    st.error(f"❌ Erreur : {e}")
                    logger.error("Erreur pipeline complet", exc_info=True)

    # =================================================================
    # MODE 2 : Upload CSV (analyse en masse parallélisée)
    # =================================================================
    elif mode == "📁 Upload CSV (analyse en masse)":
        st.info(
            "💡 Upload un CSV avec une colonne 'Full Text' ou 'text' "
            "pour analyser plusieurs tweets d'un coup."
        )
        st.warning(
            "⚠️ Recommandation : 10-20 tweets max pour la démo "
            "(sinon l'API Mistral peut bloquer)"
        )

        uploaded_file = st.file_uploader("Choisis un fichier CSV", type=["csv"], key="csv_upload_tab1")

        if uploaded_file is not None:
            # Lire le CSV
            df = pd.read_csv(uploaded_file)

            # Détecter la colonne de texte
            text_col = None
            for col in ['Full Text', 'text', 'message', 'tweet', 'content', 'Full Text Clean']:
                if col in df.columns:
                    text_col = col
                    break

            if text_col is None:
                st.error(
                    "❌ Aucune colonne de texte trouvée. "
                    "Colonnes disponibles : " + ", ".join(df.columns)
                )
            else:
                st.success(f"✅ Colonne détectée : '{text_col}' ({len(df)} tweets)")

                # Aperçu
                st.markdown("### 📋 Aperçu des tweets")
                st.dataframe(df[[text_col]].head(5), use_container_width=True)

                # Options d'analyse
                col1, col2 = st.columns(2)
                with col1:
                    max_tweets = st.slider(
                        "Nombre de tweets à analyser",
                        1,
                        min(50, len(df)),
                        min(5, len(df)),
                    )
                with col2:
                    agent_choice = st.selectbox(
                        "Agent à utiliser",
                        [
                            "Agent 1 (Analyste) + BERT - Rapide",
                            "Pipeline complet (3 agents) - Détaillé",
                        ],
                    )

                # Estimation coût
                if agent_choice == "Pipeline complet (3 agents) - Détaillé":
                    cost_per_tweet = estimate_cost("Tweet test (200 chars)", 800) * 3
                else:
                    cost_per_tweet = estimate_cost("Tweet test (200 chars)", 300)
                total_estimate = cost_per_tweet * max_tweets
                st.caption(f"💰 Coût estimé pour {max_tweets} tweets : ~${total_estimate:.4f}")

                # Bouton de lancement
                if st.button("🚀 Lancer l'analyse en masse", type="primary"):
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    results_container = st.container()

                    results: List[Dict] = []
                    narratifs_detectes: List[str] = []
                    sentiments_detectes: List[str] = []
                    sentiments_bert: List[Dict] = []

                    # Préparer les tweets à analyser
                    tweets_to_analyze = []
                    for i in range(max_tweets):
                        tweet_text = df[text_col].iloc[i]
                        if (
                            pd.isna(tweet_text)
                            or not isinstance(tweet_text, str)
                            or len(tweet_text.strip()) < 5
                        ):
                            continue
                        tweets_to_analyze.append((i, tweet_text))

                    # Analyse parallélisée
                    def analyze_single_tweet(args):
                        idx, tweet_text = args
                        try:
                            # 🧠 Analyse BERT (toujours, rapide et gratuite)
                            from sentiment_model import analyser_sentiment_bert
                            sentiment_bert = analyser_sentiment_bert(tweet_text)
                            
                            if agent_choice == "Agent 1 (Analyste) + BERT - Rapide":
                                agent = create_agent_analyste()
                                result = agent.invoke({
                                    "messages": [(
                                        "user",
                                        f"Analyse ce tweet en 3 lignes max "
                                        f"(narratif, sentiment, agressivité) : "
                                        f"{tweet_text[:200]}"
                                    )]
                                })
                                analyse_text = result['messages'][-1].content
                                return {
                                    'tweet': tweet_text[:200],
                                    'analyse': analyse_text,
                                    'sentiment_bert': sentiment_bert,
                                    'mode': 'rapide',
                                    'idx': idx,
                                }
                            else:
                                result = orchestrer_crise(tweet_text)
                                return {
                                    'tweet': tweet_text[:200],
                                    'analyse': result['analyse'],
                                    'strategie': result['strategie'],
                                    'messages': result['messages'],
                                    'sentiment_bert': sentiment_bert,
                                    'mode': 'complet',
                                    'idx': idx,
                                }
                        except Exception as e:
                            return {
                                'tweet': tweet_text[:200],
                                'erreur': str(e),
                                'mode': 'erreur',
                                'idx': idx,
                            }

                    # Lancer avec ThreadPoolExecutor
                    with ThreadPoolExecutor(max_workers=3) as executor:
                        futures = {
                            executor.submit(analyze_single_tweet, t): t
                            for t in tweets_to_analyze
                        }

                        for i, future in enumerate(as_completed(futures)):
                            res = future.result()
                            results.append(res)

                            # Extraire les infos pour les stats (mode rapide)
                            if res.get('mode') == 'rapide':
                                # Utiliser BERT pour le sentiment (plus précis)
                                if 'sentiment_bert' in res:
                                    sentiments_detectes.append(res['sentiment_bert']['label'])
                                    sentiments_bert.append(res['sentiment_bert'])
                                else:
                                    # Fallback sur l'analyse Mistral
                                    analyse_lower = res['analyse'].lower()
                                    if 'négatif' in analyse_lower or 'negative' in analyse_lower:
                                        sentiments_detectes.append('négatif')
                                    elif 'positif' in analyse_lower or 'positive' in analyse_lower:
                                        sentiments_detectes.append('positif')
                                    else:
                                        sentiments_detectes.append('neutre')

                                if 'argent' in res['analyse'].lower() or 'impot' in res['analyse'].lower():
                                    narratifs_detectes.append('Argent public')
                                elif 'gaming' in res['analyse'].lower() or 'twitch' in res['analyse'].lower() or 'ultia' in res['analyse'].lower():
                                    narratifs_detectes.append('Gaming/Twitch')
                                elif 'identité' in res['analyse'].lower() or 'france' in res['analyse'].lower() or 'storm' in res['analyse'].lower():
                                    narratifs_detectes.append('Identité française')
                                elif 'copinage' in res['analyse'].lower() or 'népotisme' in res['analyse'].lower():
                                    narratifs_detectes.append('Copinage')
                                elif 'politique' in res['analyse'].lower() or 'gauche' in res['analyse'].lower() or 'droite' in res['analyse'].lower():
                                    narratifs_detectes.append('Politique')
                                else:
                                    narratifs_detectes.append('Autre')

                            # Mettre à jour la progression
                            progress = (i + 1) / len(tweets_to_analyze)
                            progress_bar.progress(progress)
                            status_text.text(
                                f"🔍 Analyse du tweet {i+1}/{len(tweets_to_analyze)}..."
                            )

                    status_text.text(
                        f"✅ Analyse terminée ! {len(results)} tweets analysés."
                    )

                    # ============================================================
                    # 📊 RAPPORT DE SYNTHÈSE GLOBAL
                    # ============================================================
                    with results_container:
                        st.markdown("---")
                        st.markdown("## 📊 RAPPORT DE SYNTHÈSE")

                        # Métriques clés
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("Tweets analysés", len(results))
                        with col2:
                            neg_count = sentiments_detectes.count('négatif')
                            total_sent = len(sentiments_detectes)
                            st.metric(
                                "Tweets négatifs (BERT)",
                                f"{neg_count}/{total_sent}" if total_sent > 0 else "N/A",
                            )
                        with col3:
                            if narratifs_detectes:
                                top_narratif = Counter(narratifs_detectes).most_common(1)[0]
                                st.metric(
                                    "Narratif dominant",
                                    f"{top_narratif[0]} ({top_narratif[1]})",
                                )
                            else:
                                st.metric("Narratif dominant", "N/A")
                        with col4:
                            erreurs = sum(1 for r in results if r.get('mode') == 'erreur')
                            st.metric("Erreurs", erreurs)

                        # 🧠 Statistiques BERT détaillées
                        if sentiments_bert:
                            st.markdown("### 🧠 Analyse de sentiment (BERT - CamemBERT)")
                            
                            col1, col2, col3 = st.columns(3)
                            
                            with col1:
                                avg_score = sum(s['score'] for s in sentiments_bert) / len(sentiments_bert)
                                st.metric("Score de confiance moyen", f"{avg_score:.1f}%")
                            
                            with col2:
                                high_confidence = sum(1 for s in sentiments_bert if s['score'] >= 90)
                                st.metric("Haute confiance (≥90%)", f"{high_confidence}/{len(sentiments_bert)}")
                            
                            with col3:
                                low_confidence = sum(1 for s in sentiments_bert if s['score'] < 60)
                                st.metric("Faible confiance (<60%)", f"{low_confidence}/{len(sentiments_bert)}")
                            
                            # Graphique de distribution des scores BERT
                            scores = [s['score'] for s in sentiments_bert]
                            fig_scores = go.Figure(data=[go.Histogram(x=scores, nbinsx=20)])
                            fig_scores.update_layout(
                                title="Distribution des scores de confiance BERT",
                                xaxis_title="Score de confiance (%)",
                                yaxis_title="Nombre de tweets",
                            )
                            st.plotly_chart(fig_scores, use_container_width=True)

                        # Graphique des narratifs
                        if narratifs_detectes:
                            st.markdown("### 🎭 Répartition des narratifs")
                            narratif_counts = Counter(narratifs_detectes)
                            fig_narratif = px.pie(
                                values=list(narratif_counts.values()),
                                names=list(narratif_counts.keys()),
                                title="Narratifs détectés",
                            )
                            st.plotly_chart(fig_narratif, use_container_width=True)

                        # Graphique des sentiments (BERT)
                        if sentiments_detectes:
                            st.markdown("### 😠 Répartition des sentiments (BERT)")
                            sentiment_counts = Counter(sentiments_detectes)
                            fig_sentiment = px.pie(
                                values=list(sentiment_counts.values()),
                                names=list(sentiment_counts.keys()),
                                title="Sentiments détectés (BERT)",
                                color_discrete_map={
                                    'négatif': '#ff6b6b',
                                    'neutre': '#4ecdc4',
                                    'positif': '#95e1d3',
                                },
                            )
                            st.plotly_chart(fig_sentiment, use_container_width=True)

                        # Recommandations
                        st.markdown("### 💡 Recommandations pour le CNC")
                        if sentiments_detectes:
                            neg_ratio = sentiments_detectes.count('négatif') / len(sentiments_detectes)
                            if neg_ratio > 0.5:
                                st.error(
                                    "⚠️ **Plus de 50% des tweets sont négatifs** "
                                    "→ Réponse urgente recommandée"
                                )

                        if narratifs_detectes:
                            narratif_counts = Counter(narratifs_detectes)
                            if 'Argent public' in narratif_counts and \
                               narratif_counts['Argent public'] > len(results) * 0.3:
                                st.warning(
                                    "💰 **Narratif 'Argent public' dominant** "
                                    "→ Communiqué sur le financement sectoriel du CNC"
                                )
                            if 'Identité française' in narratif_counts and \
                               narratif_counts['Identité française'] > len(results) * 0.3:
                                st.warning(
                                    "🇫🇷 **Narratif 'Identité française' dominant** "
                                    "→ Réponse sur la diversité culturelle"
                                )

                        # ============================================================
                        # 📋 DÉTAIL DES ANALYSES
                        # ============================================================
                        st.markdown("---")
                        st.markdown("## 📋 Détail des analyses")

                        for i, res in enumerate(results):
                            tweet_preview = res['tweet'][:80]
                            with st.expander(f"Tweet {i+1} : {tweet_preview}..."):
                                if res.get('mode') == 'erreur':
                                    st.error(f"❌ Erreur : {res['erreur']}")
                                else:
                                    st.markdown(f"**Tweet** : {res['tweet']}...")
                                    
                                    # Afficher le sentiment BERT si disponible
                                    if 'sentiment_bert' in res:
                                        sb = res['sentiment_bert']
                                        st.info(
                                            f"🧠 **Sentiment BERT** : {sb['label'].upper()} "
                                            f"({sb['score']}% confiance - {sb['confiance']})"
                                        )
                                    
                                    st.markdown(f"**Analyse** : {res['analyse']}")
                                    if 'strategie' in res:
                                        st.markdown(f"**Stratégie** : {res['strategie']}")
                                        st.markdown(f"**Messages** : {res['messages']}")

                        # ============================================================
                        # 💾 EXPORT DU RAPPORT
                        # ============================================================
                        st.markdown("---")
                        st.markdown("## 💾 Exporter le rapport")

                        col1, col2 = st.columns(2)

                        with col1:
                            # Export JSON
                            json_data = json.dumps(
                                {
                                    'synthese': {
                                        'total_tweets': len(results),
                                        'narratifs': dict(Counter(narratifs_detectes)),
                                        'sentiments': dict(Counter(sentiments_detectes)),
                                        'bert_stats': {
                                            'avg_score': sum(s['score'] for s in sentiments_bert) / len(sentiments_bert) if sentiments_bert else 0,
                                            'high_confidence': sum(1 for s in sentiments_bert if s['score'] >= 90),
                                            'low_confidence': sum(1 for s in sentiments_bert if s['score'] < 60),
                                        } if sentiments_bert else None,
                                    },
                                    'details': results,
                                },
                                ensure_ascii=False,
                                indent=2,
                            )

                            st.download_button(
                                label="📥 Télécharger JSON",
                                data=json_data,
                                file_name="rapport_analyse_cnc.json",
                                mime="application/json",
                            )

                        with col2:
                            # Export CSV simplifié
                            csv_buffer = io.StringIO()
                            csv_buffer.write("Tweet,Sentiment_BERT,Score_BERT,Analyse\n")
                            for res in results:
                                tweet_clean = res['tweet'].replace('"', "'").replace('\n', ' ')
                                analyse_clean = res.get('analyse', '').replace('"', "'").replace('\n', ' ')
                                
                                if 'sentiment_bert' in res:
                                    sb = res['sentiment_bert']
                                    sentiment_bert_label = sb['label']
                                    sentiment_bert_score = sb['score']
                                else:
                                    sentiment_bert_label = "N/A"
                                    sentiment_bert_score = 0
                                
                                csv_buffer.write(f'"{tweet_clean}","{sentiment_bert_label}",{sentiment_bert_score},"{analyse_clean}"\n')

                            st.download_button(
                                label="📥 Télécharger CSV",
                                data=csv_buffer.getvalue(),
                                file_name="rapport_analyse_cnc.csv",
                                mime="text/csv",
                            )

# =====================================================================
# TAB 2 : Dashboard de crise (NOUVEAU - dynamique)
# =====================================================================
with tab2:
    from dashboard import render_dashboard
    render_dashboard()

# =====================================================================
# TAB 3 : Historique
# =====================================================================
with tab3:
    st.header("📜 Historique des analyses")

    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown("Consulte les analyses précédentes.")
    with col2:
        if st.button("🗑️ Vider l'historique"):
            history.clear()
            st.rerun()

    history_records = history.get_all()

    if not history_records:
        st.info("Aucune analyse pour le moment. Lance une analyse depuis l'onglet 🚨.")
    else:
        # Stats
        hist_stats = history.get_stats()
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total analyses", hist_stats["total"])
        with col2:
            st.metric("Coût total", f"${hist_stats['total_cost']:.4f}")
        with col3:
            st.metric("Coût moyen", f"${hist_stats['avg_cost']:.4f}")

        st.markdown("---")

        for record in history_records:
            with st.expander(
                f"{'🚀' if record['mode'] == 'complet' else '🔍'} "
                f"{record['timestamp'][:19]} - {record['tweet'][:60]}..."
            ):
                st.markdown(f"**Tweet** : {record['tweet']}")
                st.markdown(f"**Mode** : {'Pipeline complet' if record['mode'] == 'complet' else 'Analyse simple'}")
                st.markdown(f"**Coût** : ${record['token_cost']:.4f}")
                st.markdown(f"**Analyse** : {record['analyse']}")
                if record.get('strategie'):
                    st.markdown(f"**Stratégie** : {record['strategie']}")
                if record.get('messages'):
                    st.markdown(f"**Messages** : {record['messages']}")

# =====================================================================
# TAB 4 : À propos
# =====================================================================
with tab4:
    st.header("ℹ️ À propos")
    st.markdown("""
    ### 🎯 Objectif
    Outiller la cellule communication de crise du CNC avec des agents IA spécialisés.

    ### 🤖 Les 3 agents
    1. **🔍 Analyste** : Classifie les tweets par narratif, sentiment, agressivité
    2. **🎯 Stratège** : Propose des angles de réponse et éléments de langage
    3. **✍️ Rédacteur** : Rédige tweets et communiqués de réponse

    ### 🧠 Architecture hybride (Mixture of Experts)
    - **BERT (CamemBERT)** : Classification de sentiment (93% précision, local, gratuit)
    - **Mistral Large** : Raisonnement stratégique (API, payant)
    
    Chaque modèle fait ce qu'il fait de mieux :
    - BERT classifie rapidement le sentiment avec un score de confiance
    - Mistral raisonne sur les narratifs, la stratégie et la rédaction

    ### 🛠️ Stack technique
    - **LLM** : Mistral Large (API) + BERT (local)
    - **Framework** : LangGraph (agents ReAct)
    - **Interface** : Streamlit
    - **Données** : 5 601 tweets nettoyés (crise CNC mars-mai 2026)

    ### 🔁 Scalabilité
    Ce système est **replicable** pour toute crise informationnelle :
    - Changer le corpus (CSV)
    - Adapter les prompts au contexte
    - Réutiliser l'orchestration

    ### 📦 Améliorations v2
    - ✅ Cache LRU pour les lectures CSV
    - ✅ Parallélisation de l'analyse en masse
    - ✅ Agent 3 converti en vrai agent LangGraph
    - ✅ Historique persistant des analyses
    - ✅ Estimation des coûts API
    - ✅ Logging structuré
    - ✅ Code modulaire (utils/, services/)
    - ✅ **Intégration BERT pour le sentiment (scores de confiance)**
    
    ### 🆕 Améliorations BERT v2 (juin 2026)
    - ✅ **Cache BERT** : Évite les re-calculs coûteux (TTL 2h)
    - ✅ **Émotions granulaires** : Colère, peur, joie, tristesse, surprise, amour, dégoût
    - ✅ **Contexte BERT injecté** dans les 3 agents (économie ~30% tokens Mistral)
    - ✅ **Seuil de confiance** : Filtre les prédictions BERT peu fiables
    - ✅ **Modèle de fallback** : Analyse par mots-clés si BERT échoue
    - ✅ **Affichage enrichi** : Barres de progression pour chaque émotion
    - ✅ **Fiabilité affichée** : "Fiable" ou "Peu fiable" selon le score
    - ✅ **Dashboard dynamique** : Analyse de nouveaux CSV avec 12 KPIs automatiques
    """)