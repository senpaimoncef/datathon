"""
Dashboard d'analyse de crises informationnelles.
Analyse dynamique de CSV avec métriques avancées, visualisations pointues.

Fonctionnalités :
- 12 KPIs automatiques avec détection de colonnes
- Analyse temporelle : heatmap jour/heure, tendances, rolling mean
- Analyse de corrélation : heatmap, scatter matrix
- Analyse de viralité : distribution, outliers, scatter
- Analyse de contenu : nuage de mots, top n-grams
- Analyse réseau : top mentions, co-occurrence
- Analyse hiérarchique : sunburst crise/sentiment/auteur
- Stats descriptives avancées : boxplots, distribution
- Alertes automatiques avec seuils configurables
- Export JSON/CSV
"""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from typing import Tuple, Dict, Optional, List
from datetime import datetime, timedelta
from collections import Counter
import re
import io
import json
import numpy as np
from textblob import TextBlob
from wordcloud import WordCloud
import matplotlib.pyplot as plt


# =====================================================================
# 📥 CHARGEMENT ET DÉTECTION AUTOMATIQUE
# =====================================================================

@st.cache_data
def load_and_detect(file_path: str = None, uploaded_file=None) -> Tuple[pd.DataFrame, Dict]:
    """
    Charge un CSV et détecte automatiquement les colonnes importantes.
    Retourne (df, mapping_des_colonnes)
    """
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file, low_memory=False)
    elif file_path:
        df = pd.read_csv(file_path, low_memory=False)
    else:
        raise ValueError("Aucun fichier fourni")
    
    # Détection automatique des colonnes
    mapping = {
        'text': None,
        'date': None,
        'author': None,
        'likes': None,
        'shares': None,
        'comments': None,
        'impressions': None,
        'reach': None,
        'sentiment': None,
        'language': None,
        'country': None,
        'city': None,
        'gender': None,
        'followers': None,
        'engagement_type': None,
        'hashtags': None,
        'mentions': None,
        'verified': None,
        'url': None,
        'media': None,
    }
    
    # Patterns de détection (étendus)
    patterns = {
        'text': ['full text', 'full_text', 'text', 'message', 'tweet', 'content', 'message_normalizer',
                 'description', 'body', 'post_text', 'comment_text'],
        'date': ['date', 'postdate', 'tweet_created', 'created_at', 'timestamp', 'published_at',
                 'created', 'datetime', 'time', 'post_date'],
        'author': ['author', 'name', 'user', 'username', 'screen_name', 'author_name',
                   'creator', 'user_name', 'handle', 'user_name'],
        'likes': ['likes', 'favorite_count', 'favorites', 'like_count', 'nb_likes', 'likes_count'],
        'shares': ['shares', 'retweet_count', 'retweets', 'share_count', 'nb_shares', 'shares_count'],
        'comments': ['comments', 'replies', 'reply_count', 'comment_count', 'nb_comments'],
        'impressions': ['impressions', 'views', 'view_count', 'reach_count', 'impressions_count'],
        'reach': ['reach', 'reach_count', 'unique_reach'],
        'sentiment': ['sentiment', 'airline_sentiment', 'label', 'polarity', 'sentiment_label',
                      'vader_sentiment'],
        'language': ['language', 'lang', 'locale', 'language_code'],
        'country': ['country', 'pays', 'country_code', 'location_country'],
        'city': ['city', 'ville', 'city code', 'location_city'],
        'gender': ['gender', 'sexe', 'genre', 'gender_user'],
        'followers': ['x followers', 'followers', 'followers_count', 'follower_count', 'nb_followers'],
        'engagement_type': ['engagement type', 'engagement_type', 'type', 'post_type', 'engagement'],
        'hashtags': ['hashtags', 'hashtag', 'tags', 'hashtag_list'],
        'mentions': ['mentioned authors', 'mentions', 'mentioned_authors', 'user_mentions'],
        'verified': ['x verified', 'verified', 'is_verified', 'verified_user', 'account_verified'],
        'url': ['url', 'link', 'post_url', 'tweet_url', 'external_link'],
        'media': ['media', 'image', 'video', 'has_media', 'media_type', 'image_url'],
    }
    
    for key, possible_names in patterns.items():
        for col in df.columns:
            if col.lower().strip() in possible_names:
                mapping[key] = col
                break
    
    # Conversion des dates
    if mapping['date']:
        df[mapping['date']] = pd.to_datetime(df[mapping['date']], errors='coerce')
    
    # Conversion numérique
    for key in ['likes', 'shares', 'comments', 'impressions', 'reach', 'followers']:
        if mapping[key]:
            df[mapping[key]] = pd.to_numeric(df[mapping[key]], errors='coerce').fillna(0)
    
    return df, mapping


# =====================================================================
# 📊 CALCUL DES KPIS AVANCÉS
# =====================================================================

def calculate_kpis(df: pd.DataFrame, mapping: Dict) -> Dict:
    """Calcule tous les KPIs avancés pour le dashboard."""
    kpis = {}
    
    # Volume
    kpis['total_posts'] = len(df)
    
    if mapping['date']:
        df_valid = df[df[mapping['date']].notna()]
        if len(df_valid) > 0:
            date_range = (df_valid[mapping['date']].max() - df_valid[mapping['date']].min()).days
            kpis['posts_per_day'] = len(df_valid) / max(date_range, 1)
            kpis['date_min'] = df_valid[mapping['date']].min()
            kpis['date_max'] = df_valid[mapping['date']].max()
        else:
            kpis['posts_per_day'] = 0
            kpis['date_min'] = None
            kpis['date_max'] = None
    else:
        kpis['posts_per_day'] = 0
        kpis['date_min'] = None
        kpis['date_max'] = None
    
    # Engagement
    if mapping['likes']:
        kpis['total_likes'] = int(df[mapping['likes']].sum())
        kpis['avg_likes'] = round(df[mapping['likes']].mean(), 1)
        kpis['med_likes'] = int(df[mapping['likes']].median())
        kpis['max_likes'] = int(df[mapping['likes']].max())
        kpis['std_likes'] = round(df[mapping['likes']].std(), 1)
        # Top 1% likes
        top1 = df[mapping['likes']].quantile(0.99)
        kpis['top1pct_likes_threshold'] = int(top1)
        kpis['top1pct_likes_count'] = int((df[mapping['likes']] >= top1).sum())
    else:
        for k in ['total_likes', 'avg_likes', 'med_likes', 'max_likes', 'std_likes']:
            kpis[k] = 0
    
    if mapping['shares']:
        kpis['total_shares'] = int(df[mapping['shares']].sum())
        kpis['avg_shares'] = round(df[mapping['shares']].mean(), 1)
        kpis['max_shares'] = int(df[mapping['shares']].max())
        kpis['shares_ratio'] = round(df[mapping['shares']].sum() / max(df[mapping['likes']].sum(), 1), 3)
    else:
        kpis['total_shares'] = 0
        kpis['avg_shares'] = 0
        kpis['max_shares'] = 0
        kpis['shares_ratio'] = 0
    
    if mapping['comments']:
        kpis['total_comments'] = int(df[mapping['comments']].sum())
        kpis['avg_comments'] = round(df[mapping['comments']].mean(), 1)
    else:
        kpis['total_comments'] = 0
        kpis['avg_comments'] = 0
    
    # Viralité
    if mapping['impressions']:
        kpis['total_impressions'] = int(df[mapping['impressions']].sum())
        kpis['avg_impressions'] = round(df[mapping['impressions']].mean(), 0)
        total_engagement = kpis['total_likes'] + kpis['total_shares'] + kpis['total_comments']
        kpis['engagement_rate'] = round((total_engagement / max(kpis['total_impressions'], 1)) * 100, 2)
    else:
        kpis['total_impressions'] = 0
        kpis['avg_impressions'] = 0
        kpis['engagement_rate'] = 0
    
    # Score de viralité composite (si likes + shares disponibles)
    if mapping['likes'] and mapping['shares']:
        df['impact'] = df[mapping['likes']].fillna(0) + df[mapping['shares']].fillna(0)
        kpis['avg_impact'] = round(df['impact'].mean(), 0)
        kpis['max_impact'] = int(df['impact'].max())
        kpis['total_impact'] = int(df['impact'].sum())
        # Gini coefficient simplifié (concentration de l'impact)
        impact_sorted = df['impact'].sort_values().values
        n = len(impact_sorted)
        if n > 0 and impact_sorted.sum() > 0:
            cumsum = np.cumsum(impact_sorted)
            kpis['gini_impact'] = round((2 * np.sum(cumsum) / impact_sorted.sum() - (n + 1)) / n, 3)
        else:
            kpis['gini_impact'] = 0
    else:
        kpis['avg_impact'] = 0
        kpis['max_impact'] = 0
        kpis['total_impact'] = 0
        kpis['gini_impact'] = 0
    
    # Sentiment
    if mapping['sentiment']:
        sentiment_counts = df[mapping['sentiment']].value_counts()
        kpis['sentiment_distribution'] = sentiment_counts.to_dict()
        total = len(df)
        kpis['negative_pct'] = round((sentiment_counts.get('negative', 0) + sentiment_counts.get('négatif', 0)) / total * 100, 1)
        kpis['positive_pct'] = round((sentiment_counts.get('positive', 0) + sentiment_counts.get('positif', 0)) / total * 100, 1)
        kpis['neutral_pct'] = round((sentiment_counts.get('neutral', 0) + sentiment_counts.get('neutre', 0)) / total * 100, 1)
    else:
        kpis['sentiment_distribution'] = {}
        kpis['negative_pct'] = 0
        kpis['positive_pct'] = 0
        kpis['neutral_pct'] = 0
    
    # Acteurs
    if mapping['author']:
        kpis['unique_authors'] = df[mapping['author']].nunique()
        kpis['top_author'] = df[mapping['author']].value_counts().index[0] if len(df) > 0 else "N/A"
        top5 = df[mapping['author']].value_counts().head(5)
        kpis['top5_authors_pct'] = round((top5.sum() / len(df)) * 100, 1) if len(df) > 0 else 0
        # Concentration HHI (Herfindahl-Hirschman Index)
        author_shares = df[mapping['author']].value_counts(normalize=True)
        kpis['hhi_authors'] = round((author_shares ** 2).sum(), 3)
    else:
        kpis['unique_authors'] = 0
        kpis['top_author'] = "N/A"
        kpis['top5_authors_pct'] = 0
        kpis['hhi_authors'] = 0
    
    # Contenu
    if mapping['text']:
        texts = df[mapping['text']].astype(str)
        kpis['avg_text_length'] = round(texts.str.len().mean(), 0)
        kpis['avg_word_count'] = round(texts.str.split().str.len().mean(), 0)
        kpis['med_word_count'] = int(texts.str.split().str.len().median())
        kpis['total_words'] = int(texts.str.split().str.len().sum())
        # Posts avec URL
        kpis['has_url_pct'] = round((texts.str.contains(r'https?://', na=False).sum() / len(df)) * 100, 1)
        # Posts avec mentions
        kpis['has_mention_pct'] = round((texts.str.contains(r'@\w+', na=False).sum() / len(df)) * 100, 1)
        # Posts avec hashtags
        kpis['has_hashtag_pct'] = round((texts.str.contains(r'#\w+', na=False).sum() / len(df)) * 100, 1)
    else:
        for k in ['avg_text_length', 'avg_word_count', 'total_words']:
            kpis[k] = 0
        kpis['med_word_count'] = 0
        kpis['has_url_pct'] = 0
        kpis['has_mention_pct'] = 0
        kpis['has_hashtag_pct'] = 0
    
    # Type d'engagement
    if mapping['engagement_type']:
        kpis['engagement_type_dist'] = df[mapping['engagement_type']].value_counts().to_dict()
    else:
        kpis['engagement_type_dist'] = {}
    
    if mapping['followers']:
        kpis['avg_followers'] = int(df[mapping['followers']].mean())
        kpis['med_followers'] = int(df[mapping['followers']].median())
        kpis['max_followers'] = int(df[mapping['followers']].max())
        # Ratio likes/followers
        if mapping['likes']:
            df_temp = df[df[mapping['followers']] > 0].copy()
            if len(df_temp) > 0:
                kpis['engagement_per_follower'] = round(
                    (df_temp[mapping['likes']] / df_temp[mapping['followers']]).mean(), 4
                )
            else:
                kpis['engagement_per_follower'] = 0
        else:
            kpis['engagement_per_follower'] = 0
    else:
        kpis['avg_followers'] = 0
        kpis['med_followers'] = 0
        kpis['max_followers'] = 0
        kpis['engagement_per_follower'] = 0
    
    return kpis


# =====================================================================
# 🎨 FONCTIONS DE VISUALISATION
# =====================================================================

def plot_heatmap_correlation(df: pd.DataFrame, mapping: Dict):
    """Heatmap de corrélation entre métriques numériques."""
    numeric_cols = []
    labels = []
    for key, label in [
        ('likes', 'Likes'), ('shares', 'Shares'), ('comments', 'Comments'),
        ('impressions', 'Impressions'), ('followers', 'Followers'), ('reach', 'Reach')
    ]:
        if mapping[key]:
            numeric_cols.append(mapping[key])
            labels.append(label)
    
    if len(numeric_cols) < 2:
        st.info("ℹ️ Pas assez de colonnes numériques pour la corrélation")
        return
    
    corr = df[numeric_cols].corr()
    
    fig = go.Figure(data=go.Heatmap(
        z=corr.values,
        x=labels,
        y=labels,
        text=np.round(corr.values, 2),
        texttemplate='%{text}',
        textfont={"size": 10},
        colorscale='RdBu_r',
        zmin=-1, zmax=1,
        colorbar=dict(title="Corrélation"),
    ))
    fig.update_layout(
        title="📊 Matrice de corrélation entre métriques",
        height=400,
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Texte d'interprétation
    st.markdown("**🔍 Interprétation :**")
    strong_pairs = []
    for i in range(len(labels)):
        for j in range(i+1, len(labels)):
            val = corr.iloc[i, j]
            if abs(val) > 0.5:
                niveau = "très forte" if abs(val) > 0.8 else "forte"
                sens = "positive" if val > 0 else "négative"
                strong_pairs.append(f"{labels[i]} ↔ {labels[j]} : corrélation {niveau} **{sens}** ({val:.2f})")
    
    if strong_pairs:
        for pair in strong_pairs:
            st.markdown(f"- {pair}")
    else:
        st.markdown("- Aucune corrélation forte détectée entre les métriques")


def plot_scatter_matrix(df: pd.DataFrame, mapping: Dict):
    """Matrice de scatter plots pour analyse multivariée."""
    numeric_cols = []
    labels = []
    for key, label in [
        ('likes', 'Likes'), ('shares', 'Shares'), ('comments', 'Comments'),
        ('impressions', 'Impressions'), ('followers', 'Followers')
    ]:
        if mapping[key]:
            numeric_cols.append(mapping[key])
            labels.append(label)
    
    if len(numeric_cols) < 2:
        return
    
    # Limiter à 1000 points pour performance
    df_sample = df[numeric_cols].sample(min(1000, len(df)))
    
    fig = px.scatter_matrix(
        df_sample,
        dimensions=numeric_cols,
        labels={col: label for col, label in zip(numeric_cols, labels)},
        title="🔬 Matrice de dispersion multivariée",
        opacity=0.5,
    )
    fig.update_traces(diagonal_visible=False)
    fig.update_layout(height=600)
    st.plotly_chart(fig, use_container_width=True)


def plot_virality_scatter(df: pd.DataFrame, mapping: Dict):
    """Scatter plot Likes vs Shares avec tendance et outliers."""
    if not mapping['likes'] or not mapping['shares']:
        return
    
    x_col = mapping['likes']
    y_col = mapping['shares']
    
    df['log_likes'] = np.log1p(df[x_col])
    df['log_shares'] = np.log1p(df[y_col])
    df['impact'] = df[x_col] + df[y_col]
    
    # Détection des outliers (top 1%)
    threshold = df['impact'].quantile(0.99)
    df['is_outlier'] = df['impact'] >= threshold
    
    # Couleur selon sentiment si disponible
    color_col = mapping['sentiment'] if mapping['sentiment'] else None
    
    fig = px.scatter(
        df,
        x='log_likes',
        y='log_shares',
        color=color_col if color_col else 'is_outlier',
        hover_data={mapping['text'] if mapping['text'] else None: False,
                    mapping['author'] if mapping['author'] else None: False},
        title="💥 Viralité : Likes vs Shares (échelle log)",
        labels={'log_likes': 'Likes (log)', 'log_shares': 'Shares (log)'},
        opacity=0.6,
        size='impact' if len(df) < 5000 else None,
    )
    
    # Ligne de tendance
    mask = df['impact'] > 0
    if mask.sum() > 10:
        z = np.polyfit(df.loc[mask, 'log_likes'], df.loc[mask, 'log_shares'], 1)
        p = np.poly1d(z)
        x_range = np.linspace(df['log_likes'].min(), df['log_likes'].max(), 100)
        fig.add_trace(go.Scatter(
            x=x_range,
            y=p(x_range),
            mode='lines',
            name='Tendance',
            line=dict(color='red', dash='dash'),
        ))
    
    fig.update_layout(height=450)
    st.plotly_chart(fig, use_container_width=True)
    
    # Métriques de viralité
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("📊 Impact total", f"{int(df['impact'].sum()):,}")
    with col2:
        st.metric("🎯 Impact moyen", f"{int(df['impact'].mean()):,}")
    with col3:
        st.metric("🏆 Top 1% impact", f">= {int(threshold):,}")
    
    # Afficher les outliers
    outliers = df[df['is_outlier']].nlargest(5, 'impact')
    if len(outliers) > 0:
        st.markdown("**🔥 Top posts viraux (outliers) :**")
        for idx, row in outliers.iterrows():
            author = row.get(mapping['author'], '?') if mapping['author'] else '?'
            text = str(row.get(mapping['text'], ''))[:150] if mapping['text'] else ''
            st.markdown(f"- **@{author}** · 👍{int(row[x_col]):,} · 🔄{int(row[y_col]):,} · {text}...")


def plot_temporal_heatmap(df: pd.DataFrame, mapping: Dict):
    """Heatmap jour/heure pour voir les patterns temporels."""
    if not mapping['date']:
        return
    
    df_temp = df[df[mapping['date']].notna()].copy()
    if len(df_temp) == 0:
        return
    
    df_temp['hour'] = df_temp[mapping['date']].dt.hour
    df_temp['weekday'] = df_temp[mapping['date']].dt.day_name()
    
    weekday_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    weekday_labels = ['Lun', 'Mar', 'Mer', 'Jeu', 'Ven', 'Sam', 'Dim']
    weekday_map = dict(zip(weekday_order, weekday_labels))
    
    heatmap_data = df_temp.groupby(['weekday', 'hour']).size().reset_index(name='count')
    heatmap_data['weekday_label'] = heatmap_data['weekday'].map(weekday_map)
    
    # Pivot pour la heatmap
    pivot = heatmap_data.pivot_table(
        index='weekday_label', columns='hour', values='count',
        aggfunc='sum', fill_value=0
    )
    # Réordonner les jours
    pivot = pivot.reindex([weekday_map[d] for d in weekday_order if d in weekday_map])
    
    fig = go.Figure(data=go.Heatmap(
        z=pivot.values,
        x=[f"{h:02d}h" for h in pivot.columns],
        y=pivot.index,
        colorscale='Viridis',
        text=np.round(pivot.values, 0).astype(int),
        texttemplate='%{text}',
        textfont={"size": 9},
        colorbar=dict(title="Posts"),
    ))
    fig.update_layout(
        title="🗓️ Heatmap d'activité : Jour × Heure",
        height=350,
        xaxis_title="Heure",
        yaxis_title="Jour",
    )
    st.plotly_chart(fig, use_container_width=True)


def plot_trend_with_rolling(df: pd.DataFrame, mapping: Dict):
    """Tendance temporelle avec moyenne mobile."""
    if not mapping['date']:
        return
    
    df_temp = df[df[mapping['date']].notna()].copy()
    if len(df_temp) < 5:
        return
    
    # Volume par jour
    df_daily = df_temp.set_index(mapping['date']).resample('D').size().reset_index(name='count')
    df_daily['rolling_7d'] = df_daily['count'].rolling(7, min_periods=3).mean()
    df_daily['rolling_30d'] = df_daily['count'].rolling(30, min_periods=7).mean()
    
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=df_daily[mapping['date']],
        y=df_daily['count'],
        name='Volume quotidien',
        opacity=0.4,
        marker_color='lightblue',
    ))
    fig.add_trace(go.Scatter(
        x=df_daily[mapping['date']],
        y=df_daily['rolling_7d'],
        name='Moy. mobile 7j',
        line=dict(color='orange', width=2),
    ))
    fig.add_trace(go.Scatter(
        x=df_daily[mapping['date']],
        y=df_daily['rolling_30d'],
        name='Moy. mobile 30j',
        line=dict(color='red', width=2),
    ))
    
    fig.update_layout(
        title="📈 Tendance temporelle avec moyennes mobiles",
        xaxis_title="Date",
        yaxis_title="Nombre de posts",
        hovermode='x unified',
        height=400,
    )
    st.plotly_chart(fig, use_container_width=True)


def plot_sunburst(df: pd.DataFrame, mapping: Dict):
    """Sunburst hiérarchique pour analyse multi-niveaux."""
    hierarchy = []
    labels = []
    
    # Niveau 1 : Sentiment
    if mapping['sentiment']:
        df['sentiment_clean'] = df[mapping['sentiment']].astype(str).str.lower()
        hierarchy.append('sentiment_clean')
        labels.append('Sentiment')
    
    # Niveau 2 : Type d'engagement
    if mapping['engagement_type']:
        hierarchy.append(mapping['engagement_type'])
        labels.append('Type')
    
    # Niveau 3 : Auteur (top 20)
    if mapping['author']:
        top_authors = df[mapping['author']].value_counts().head(20).index
        df['author_top'] = df[mapping['author']].apply(
            lambda x: x if x in top_authors else 'Autres'
        )
        hierarchy.append('author_top')
        labels.append('Auteur')
    
    if len(hierarchy) < 2:
        return
    
    # Valeur : nombre de posts
    fig = px.sunburst(
        df,
        path=hierarchy,
        title="🎯 Hiérarchie : Sentiment → Type → Auteur",
        height=500,
    )
    fig.update_traces(textinfo="label+percent entry")
    st.plotly_chart(fig, use_container_width=True)


def plot_boxplots(df: pd.DataFrame, mapping: Dict):
    """Boxplots pour distribution des métriques."""
    metrics = []
    for key, label in [
        ('likes', 'Likes'), ('shares', 'Shares'), ('comments', 'Comments'),
        ('impressions', 'Impressions'), ('followers', 'Followers')
    ]:
        if mapping[key]:
            metrics.append((mapping[key], label))
    
    if len(metrics) == 0:
        return
    
    # Créer sous-plot pour chaque métrique
    fig = make_subplots(rows=len(metrics), cols=1, subplot_titles=[m[1] for m in metrics])
    
    for i, (col, label) in enumerate(metrics, 1):
        df_clean = df[df[col] > 0][col]  # Ignorer les zéros pour lisibilité
        if len(df_clean) > 0:
            fig.add_trace(
                go.Box(y=df_clean, name=label, boxmean='sd'),
                row=i, col=1
            )
    
    fig.update_layout(
        title="📦 Distribution des métriques (échelle log)",
        height=200 * len(metrics),
        showlegend=False,
    )
    # Échelle log
    fig.update_yaxes(type="log")
    st.plotly_chart(fig, use_container_width=True)


def plot_wordcloud_from_texts(df: pd.DataFrame, mapping: Dict):
    """Nuage de mots depuis les textes."""
    if not mapping['text']:
        return
    
    texts = ' '.join(df[mapping['text']].astype(str).dropna().tolist())
    if len(texts) < 100:
        return
    
    # Nettoyage basique
    texts = texts.lower()
    texts = re.sub(r'https?://\S+', '', texts)
    texts = re.sub(r'@\w+', '', texts)
    texts = re.sub(r'#(\w+)', r'\1', texts)
    
    # Stopwords français
    stopwords_fr = set([
        'le', 'la', 'les', 'de', 'des', 'du', 'et', 'est', 'un', 'une', 'dans',
        'pour', 'sur', 'que', 'qui', 'pas', 'avec', 'aux', 'plus', 'sont', 'ont',
        'nous', 'vous', 'ils', 'elles', 'ce', 'cet', 'cette', 'ces', 'son', 'sa',
        'ses', 'leur', 'leurs', 'lui', 'elle', 'par', 'mais', 'ou', 'où', 'donc',
        'car', 'ni', 'ne', 'n\'', 'à', 'a', 'au', 'aux', 'en', 'y', 'trop',
        'fait', 'faire', 'très', 'peut', 'tout', 'tous', 'aussi', 'comme',
        'alors', 'bien', 'si', 'non', 'mon', 'ma', 'mes', 'ton', 'ta', 'tes',
        'c\'est', 's\'', 'm\'', 't\'', 'd\'', 'l\'', 'qu\'', 'n\''
    ])
    
    # WordCloud
    wc = WordCloud(
        width=800, height=400,
        background_color='white',
        max_words=100,
        stopwords=stopwords_fr,
        collocations=False,
        max_font_size=60,
    ).generate(texts)
    
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(wc, interpolation='bilinear')
    ax.axis('off')
    plt.title("☁️ Nuage de mots des tweets", fontsize=16)
    st.pyplot(fig)
    plt.close()


def plot_top_ngrams(df: pd.DataFrame, mapping: Dict, n: int = 2, top_k: int = 20):
    """Top n-grams les plus fréquents."""
    if not mapping['text']:
        return
    
    texts = df[mapping['text']].astype(str).dropna()
    if len(texts) < 5:
        return
    
    # Nettoyage
    all_words = []
    for text in texts:
        text = text.lower()
        text = re.sub(r'https?://\S+', '', text)
        words = re.findall(r'\b[a-zéèêëàâùûüôöîïç]{2,}\b', text)
        all_words.extend(words)
    
    if len(all_words) == 0:
        return
    
    # Stopwords français
    stopwords_fr = set([
        'le', 'la', 'les', 'de', 'des', 'du', 'et', 'est', 'un', 'une', 'dans',
        'pour', 'sur', 'que', 'qui', 'pas', 'avec', 'aux', 'plus', 'sont', 'ont',
        'nous', 'vous', 'ils', 'elles', 'ce', 'son', 'sa', 'ses', 'par', 'mais',
        'ou', 'où', 'donc', 'car', 'ne', 'fait', 'très', 'peut', 'tout', 'tous',
        'aussi', 'comme', 'alors', 'bien', 'non', 'cette', 'ces',
    ])
    
    if n == 1:
        # Unigrammes
        words = [w for w in all_words if w not in stopwords_fr and len(w) > 2]
        counter = Counter(words).most_common(top_k)
        title = "🏆 Top mots les plus fréquents"
    else:
        # N-grammes
        ngrams_list = []
        for text in texts:
            text = text.lower()
            text = re.sub(r'https?://\S+', '', text)
            words = re.findall(r'\b[a-zéèêëàâùûüôöîïç]{2,}\b', text)
            words = [w for w in words if w not in stopwords_fr]
            for i in range(len(words) - n + 1):
                ngrams_list.append(' '.join(words[i:i+n]))
        
        if not ngrams_list:
            return
        counter = Counter(ngrams_list).most_common(top_k)
        title = f"🏆 Top {top_k} {n}-grammes les plus fréquents"
    
    if not counter:
        return
    
    fig = px.bar(
        x=[c[1] for c in counter],
        y=[c[0] for c in counter],
        orientation='h',
        title=title,
        labels={'x': 'Fréquence', 'y': 'Mot'},
        color=[c[1] for c in counter],
        color_continuous_scale='Viridis',
    )
    fig.update_layout(height=500)
    st.plotly_chart(fig, use_container_width=True)


def plot_author_network(df: pd.DataFrame, mapping: Dict):
    """Analyse réseau basique : co-occurrence d'auteurs et mentions."""
    if not mapping['author']:
        return
    
    # Top auteurs
    top_n = 15
    author_counts = df[mapping['author']].value_counts().head(top_n)
    
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("🏆 Top 15 auteurs", "📊 Répartition de l'activité"),
        specs=[[{"type": "bar"}, {"type": "pie"}]],
    )
    
    fig.add_trace(
        go.Bar(
            x=author_counts.values,
            y=author_counts.index,
            orientation='h',
            marker_color='lightcoral',
            text=author_counts.values,
            textposition='outside',
        ),
        row=1, col=1
    )
    
    # Pie chart concentration
    top_5 = author_counts.head(5)
    others = author_counts.iloc[5:].sum()
    pie_data = pd.concat([top_5, pd.Series({'Autres': others})])
    
    fig.add_trace(
        go.Pie(
            labels=pie_data.index,
            values=pie_data.values,
            hole=0.4,
            textinfo='label+percent',
        ),
        row=1, col=2
    )
    
    fig.update_layout(
        title="👥 Analyse des auteurs",
        height=450,
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Métriques de concentration
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("👤 Auteurs uniques", f"{df[mapping['author']].nunique():,}")
    with col2:
        top1_pct = round((author_counts.iloc[0] / len(df)) * 100, 1)
        st.metric("🥇 Top 1% d'activité", f"{top1_pct}%")
    with col3:
        if 'kpis' in st.session_state and 'hhi_authors' in st.session_state.kpis:
            hhi = st.session_state.kpis['hhi_authors']
            st.metric("📊 Indice HHI", f"{hhi:.3f}")


def plot_distribution_analysis(df: pd.DataFrame, mapping: Dict):
    """Analyse des distributions avec histogrammes et stats."""
    metrics = []
    for key, label in [
        ('likes', 'Likes'), ('shares', 'Shares'), ('comments', 'Comments'),
        ('impressions', 'Impressions'), ('followers', 'Followers')
    ]:
        if mapping[key]:
            metrics.append((mapping[key], label))
    
    if len(metrics) == 0:
        return
    
    cols = st.columns(min(len(metrics), 3))
    for i, (col, label) in enumerate(metrics[:3]):
        data = df[df[col] > 0][col]
        if len(data) > 0:
            with cols[i % 3]:
                fig = px.histogram(
                    data,
                    x=col,
                    nbins=30,
                    title=f"📊 Distribution des {label}",
                    labels={col: label},
                    log_y=True,
                    marginal='box',
                )
                fig.update_layout(height=300, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)


def plot_sentiment_breakdown(df: pd.DataFrame, mapping: Dict):
    """Analyse détaillée du sentiment avec répartition par auteur."""
    if not mapping['sentiment']:
        return
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Pie chart
        sentiment_counts = df[mapping['sentiment']].value_counts()
        fig = px.pie(
            values=sentiment_counts.values,
            names=sentiment_counts.index,
            title="🎭 Répartition des sentiments",
            color_discrete_map={
                'negative': '#ff6b6b', 'négatif': '#ff6b6b',
                'positive': '#95e1d3', 'positif': '#95e1d3',
                'neutral': '#4ecdc4', 'neutre': '#4ecdc4',
            },
            hole=0.3,
        )
        fig.update_traces(textposition='inside', textinfo='percent+label')
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Bar chart sentiment par top auteurs
        if mapping['author']:
            top_authors = df[mapping['author']].value_counts().head(10).index
            df_top = df[df[mapping['author']].isin(top_authors)]
            sentiment_by_author = df_top.groupby(
                [mapping['author'], mapping['sentiment']]
            ).size().reset_index(name='count')
            
            fig = px.bar(
                sentiment_by_author,
                x=mapping['author'],
                y='count',
                color=mapping['sentiment'],
                title="🎭 Sentiment par auteur (top 10)",
                barmode='stack',
                color_discrete_map={
                    'negative': '#ff6b6b', 'négatif': '#ff6b6b',
                    'positive': '#95e1d3', 'positif': '#95e1d3',
                    'neutral': '#4ecdc4', 'neutre': '#4ecdc4',
                },
            )
            fig.update_layout(xaxis_tickangle=45)
            st.plotly_chart(fig, use_container_width=True)


def plot_engagement_over_time(df: pd.DataFrame, mapping: Dict):
    """Évolution des métriques d'engagement dans le temps."""
    if not mapping['date']:
        return
    
    metrics = []
    for key, label in [
        ('likes', 'Likes'), ('shares', 'Shares'), ('comments', 'Comments')
    ]:
        if mapping[key]:
            metrics.append((mapping[key], label))
    
    if len(metrics) == 0:
        return
    
    df_temp = df[df[mapping['date']].notna()].copy()
    if len(df_temp) < 5:
        return
    
    # Agréger par semaine
    df_weekly = df_temp.set_index(mapping['date']).resample('W')
    
    fig = go.Figure()
    colors = ['#ff6b6b', '#4ecdc4', '#ffd93d']
    
    for i, (col, label) in enumerate(metrics):
        weekly_sum = df_weekly[col].sum()
        fig.add_trace(go.Scatter(
            x=weekly_sum.index,
            y=weekly_sum.values,
            name=label,
            mode='lines+markers',
            line=dict(color=colors[i % len(colors)], width=2),
        ))
    
    fig.update_layout(
        title="📈 Évolution hebdomadaire de l'engagement",
        xaxis_title="Semaine",
        yaxis_title="Total",
        hovermode='x unified',
        height=400,
    )
    st.plotly_chart(fig, use_container_width=True)


# =====================================================================
# 🎨 AFFICHAGE DU DASHBOARD
# =====================================================================

def render_dashboard():
    """Affiche le dashboard complet avec analyses avancées."""
    st.header("📊 Dashboard d'analyse de crise informationnelle")
    
    # =================================================================
    # 📥 UPLOAD DE FICHIER
    # =================================================================
    st.markdown("### 📥 Source de données")
    
    source_choice = st.radio(
        "Choisis la source de données :",
        ["📁 Dataset CNC historique", "📤 Upload un nouveau CSV"],
        horizontal=True
    )
    
    if source_choice == "📁 Dataset CNC historique":
        try:
            df, mapping = load_and_detect(file_path='data/dataset_classifie.csv')
            st.success(f"✅ Dataset CNC chargé : {len(df)} tweets")
        except Exception as e:
            st.error(f"❌ Erreur : {e}")
            return
    else:
        uploaded_file = st.file_uploader("Choisis un fichier CSV", type=['csv'], key="csv_upload_dashboard")
        if uploaded_file is None:
            st.info("👆 Upload un CSV pour commencer l'analyse")
            return
        
        try:
            df, mapping = load_and_detect(uploaded_file=uploaded_file)
            st.success(f"✅ CSV chargé : {len(df)} lignes, {len(df.columns)} colonnes")
            
            with st.expander("🔍 Colonnes détectées automatiquement"):
                cols_found = sum(1 for v in mapping.values() if v is not None)
                st.markdown(f"**{cols_found}/{len(mapping)} colonnes détectées**")
                for key, col in mapping.items():
                    if col:
                        st.write(f"✅ **{key}** → `{col}`")
                    else:
                        st.write(f"❌ **{key}** → Non détectée")
        except Exception as e:
            st.error(f"❌ Erreur de lecture : {e}")
            return
    
    # =================================================================
    # 📋 SYNTHÈSE EXÉCUTIVE (aide à la décision)
    # =================================================================
    try:
        from services.dashboard_insights import executive_summary, render_markdown
        _summary = executive_summary(df)
        _couleurs = {"faible": "🟢", "modéré": "🟡", "élevé": "🟠", "critique": "🔴"}
        st.markdown("---")
        st.markdown(f"## {_couleurs.get(_summary['niveau'], '⚪')} Niveau de crise : **{_summary['niveau'].upper()}** — score {_summary['score']}/100")
        st.progress(min(_summary["score"] / 100, 1.0))
        with st.expander("📋 Synthèse exécutive & recommandations", expanded=True):
            st.markdown(render_markdown(_summary))
    except Exception as _e:
        st.caption(f"Synthèse exécutive indisponible : {_e}")

    # =================================================================
    # 🔍 FILTRES AVANCÉS
    # =================================================================
    st.markdown("---")
    st.markdown("### 🔍 Filtres avancés")
    
    col1, col2, col3 = st.columns(3)
    
    df_filtered = df.copy()
    
    with col1:
        if mapping['date']:
            date_range = st.date_input(
                "📅 Période",
                value=(
                    df[mapping['date']].min().date() if df[mapping['date']].notna().any() else None,
                    df[mapping['date']].max().date() if df[mapping['date']].notna().any() else None
                ),
                min_value=df[mapping['date']].min().date() if df[mapping['date']].notna().any() else None,
                max_value=df[mapping['date']].max().date() if df[mapping['date']].notna().any() else None,
            )
            if len(date_range) == 2:
                df_filtered = df_filtered[
                    (df_filtered[mapping['date']].dt.date >= date_range[0]) &
                    (df_filtered[mapping['date']].dt.date <= date_range[1])
                ]
    
    with col2:
        if mapping['sentiment']:
            sentiments = df[mapping['sentiment']].unique().tolist()
            selected_sentiments = st.multiselect(
                "🎭 Sentiments",
                options=sentiments,
                default=sentiments,
                key="sentiment_filter",
            )
            if selected_sentiments:
                df_filtered = df_filtered[df_filtered[mapping['sentiment']].isin(selected_sentiments)]
    
    with col3:
        # Filtre par auteur (top 20)
        if mapping['author']:
            top_authors = df[mapping['author']].value_counts().head(20).index.tolist()
            selected_authors = st.multiselect(
                "👤 Auteurs (top 20)",
                options=top_authors,
                default=[],
                key="author_filter",
            )
            if selected_authors:
                df_filtered = df_filtered[df_filtered[mapping['author']].isin(selected_authors)]
    
    if len(df_filtered) == 0:
        st.warning("⚠️ Aucun tweet ne correspond aux filtres")
        return
    
    # Afficher le nombre de tweets après filtres
    if len(df_filtered) < len(df):
        st.caption(f"📊 {len(df_filtered)} tweets sur {len(df)} après filtres")
    
    # =================================================================
    # 📊 KPIs PRINCIPAUX
    # =================================================================
    st.markdown("---")
    st.markdown("### 📊 Indicateurs clés (KPIs)")
    
    kpis = calculate_kpis(df_filtered, mapping)
    st.session_state.kpis = kpis  # Stocker pour autres fonctions
    
    # Ligne 1 : Volume
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("📝 Total posts", f"{kpis['total_posts']:,}")
    with col2:
        st.metric("📅 Posts/jour", f"{kpis['posts_per_day']:.0f}")
    with col3:
        st.metric("👥 Auteurs uniques", f"{kpis['unique_authors']:,}")
    with col4:
        st.metric("🏆 Top auteur", f"@{kpis['top_author']}")
    
    # Ligne 2 : Engagement
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("❤️ Total likes", f"{kpis['total_likes']:,}")
    with col2:
        st.metric("🔄 Total shares", f"{kpis['total_shares']:,}")
    with col3:
        st.metric("💬 Total comments", f"{kpis['total_comments']:,}")
    with col4:
        st.metric("📈 Engagement rate", f"{kpis['engagement_rate']}%")
    
    # Ligne 3 : Sentiment & Impact
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        delta_sent = "🔴" if kpis['negative_pct'] > 50 else "🟡" if kpis['negative_pct'] > 30 else "🟢"
        st.metric("😠 % Négatifs", f"{kpis['negative_pct']}%", delta=delta_sent)
    with col2:
        st.metric("😊 % Positifs", f"{kpis['positive_pct']}%")
    with col3:
        st.metric("🎯 Impact moyen", f"{kpis['avg_impact']:,.0f}")
    with col4:
        st.metric("🏆 Impact max", f"{kpis['max_impact']:,}")
    
    # Ligne 4 : KPIs avancés
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("📏 Longueur moy.", f"{kpis['avg_word_count']:.0f} mots")
    with col2:
        st.metric("📊 Gini impact", f"{kpis['gini_impact']:.3f}")
    with col3:
        st.metric("🔄 Ratio S/L", f"{kpis['shares_ratio']:.3f}")
    with col4:
        st.metric("📈 Top 1% likes", f">= {kpis['top1pct_likes_threshold']:,}" if kpis.get('top1pct_likes_threshold') else "N/A")
    
    # =================================================================
    # ⚠️ ALERTES AUTOMATIQUES
    # =================================================================
    st.markdown("---")
    st.markdown("### ⚠️ Alertes automatiques")
    
    alerts = []
    
    if kpis['negative_pct'] > 60:
        alerts.append(("🔴", f"**CRITIQUE** : {kpis['negative_pct']}% de tweets négatifs → Réponse d'urgence requise"))
    elif kpis['negative_pct'] > 40:
        alerts.append(("🟠", f"**ATTENTION** : {kpis['negative_pct']}% de tweets négatifs → Surveillance renforcée"))
    
    if kpis['engagement_rate'] > 5:
        alerts.append(("🔥", f"**VIRALITÉ ÉLEVÉE** : Taux d'engagement de {kpis['engagement_rate']}% → Le sujet buzze"))
    elif kpis['engagement_rate'] > 2:
        alerts.append(("📈", f"**ENGAGEMENT MODÉRÉ** : {kpis['engagement_rate']}% → Interaction significative"))
    
    if kpis['posts_per_day'] > 1000:
        alerts.append(("📊", f"**VOLUME ÉLEVÉ** : {kpis['posts_per_day']:.0f} posts/jour → Pic d'activité détecté"))
    elif kpis['posts_per_day'] > 500:
        alerts.append(("📈", f"**VOLUME MOYEN-HAUT** : {kpis['posts_per_day']:.0f} posts/jour → Tendance haussière"))
    
    if kpis['avg_word_count'] < 10:
        alerts.append(("⚡", f"**CONTENU COURT** : Moyenne de {kpis['avg_word_count']} mots → Réactions émotionnelles"))
    
    if kpis['gini_impact'] > 0.8:
        alerts.append(("🎯", f"**CONCENTRATION FORTE** (Gini={kpis['gini_impact']:.3f}) → Quelques posts génèrent tout l'impact"))
    
    if kpis['unique_authors'] < 10 and kpis['total_posts'] > 100:
        alerts.append(("🤖", "**SUSPECT** : Peu d'auteurs pour beaucoup de posts → Possible campagne coordonnée"))
    
    if kpis.get('top1pct_likes_count', 0) > 5:
        alerts.append(("💥", f"**{kpis['top1pct_likes_count']} posts** dans le top 1% des likes → Forte polarisation"))
    
    if not alerts:
        st.success("✅ Aucune alerte majeure détectée — Trafic normal")
    else:
        col1, col2 = st.columns([1, 5])
        with col1:
            st.metric("🚨 Alertes", len(alerts))
        with col2:
            for icon, message in alerts:
                st.markdown(f"{icon} {message}")
    
    # =================================================================
    # 📊 ANALYSES AVANCÉES (tabs internes)
    # =================================================================
    st.markdown("---")
    
    tab_stats, tab_time, tab_viral, tab_content, tab_network = st.tabs([
        "📊 Statistiques", "⏰ Temporel", "💥 Viralité",
        "📝 Contenu", "👥 Réseau"
    ])
    
    with tab_stats:
        st.markdown("### 📊 Analyse des distributions")
        
        col1, col2 = st.columns(2)
        with col1:
            plot_boxplots(df_filtered, mapping)
        with col2:
            plot_distribution_analysis(df_filtered, mapping)
        
        st.markdown("---")
        col1, col2 = st.columns(2)
        with col1:
            plot_heatmap_correlation(df_filtered, mapping)
        with col2:
            if mapping['likes'] and mapping['shares']:
                plot_scatter_matrix(df_filtered, mapping)
        
        st.markdown("---")
        plot_sunburst(df_filtered, mapping)
        plot_sentiment_breakdown(df_filtered, mapping)
    
    with tab_time:
        st.markdown("### ⏰ Analyse temporelle avancée")
        
        plot_trend_with_rolling(df_filtered, mapping)
        plot_temporal_heatmap(df_filtered, mapping)
        plot_engagement_over_time(df_filtered, mapping)
        
        # Stats temporelles
        if mapping['date']:
            df_temp = df_filtered[df_filtered[mapping['date']].notna()]
            if len(df_temp) > 0:
                st.markdown("#### 📅 Statistiques temporelles")
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Début", df_temp[mapping['date']].min().strftime('%d/%m/%Y'))
                with col2:
                    st.metric("Fin", df_temp[mapping['date']].max().strftime('%d/%m/%Y'))
                with col3:
                    duration = (df_temp[mapping['date']].max() - df_temp[mapping['date']].min()).days
                    st.metric("Durée", f"{duration} jours")
                with col4:
                    # Heure de pointe
                    peak_hour = df_temp[mapping['date']].dt.hour.mode().iloc[0] if len(df_temp) > 0 else 0
                    st.metric("Heure de pointe", f"{peak_hour:02d}h")
    
    with tab_viral:
        st.markdown("### 💥 Analyse de la viralité")
        
        plot_virality_scatter(df_filtered, mapping)
        
        st.markdown("---")
        st.markdown("#### 📊 Concentration de l'impact")
        col1, col2 = st.columns(2)
        with col1:
            if mapping['likes'] and mapping['shares']:
                df_temp = df_filtered.copy()
                df_temp['impact'] = df_temp[mapping['likes']].fillna(0) + df_temp[mapping['shares']].fillna(0)
                df_temp = df_temp.sort_values('impact', ascending=False)
                df_temp['cumsum'] = df_temp['impact'].cumsum()
                df_temp['cumsum_pct'] = df_temp['cumsum'] / df_temp['impact'].sum() * 100
                df_temp['rank'] = range(1, len(df_temp) + 1)
                df_temp['rank_pct'] = df_temp['rank'] / len(df_temp) * 100
                
                fig = px.line(
                    df_temp.head(1000),
                    x='rank_pct',
                    y='cumsum_pct',
                    title="📊 Courbe de concentration de Lorenz (Impact)",
                    labels={'rank_pct': '% des posts (cumulatif)', 'cumsum_pct': "% de l'impact total"},
                )
                fig.add_hline(y=80, line_dash="dash", line_color="red",
                              annotation_text="Règle 80/20")
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)
                
                # Interprétation
                top20_pct = df_temp[df_temp['rank_pct'] <= 20]['impact'].sum() / df_temp['impact'].sum() * 100
                st.info(
                    f"💡 **Règle 80/20** : Les **20% des posts** les plus viraux "
                    f"génèrent **{top20_pct:.1f}%** de l'impact total."
                )
        
        with col2:
            st.markdown("**Distribution de l'impact :**")
            if mapping['likes'] and mapping['shares']:
                impact_values = df_filtered[mapping['likes']] + df_filtered[mapping['shares']]
                percentiles = [50, 75, 90, 95, 99, 100]
                for p in percentiles:
                    val = impact_values.quantile(p / 100)
                    st.metric(
                        f"P{p}",
                        f"{int(val):,}" if p < 100 else f"{int(impact_values.max()):,}"
                    )
    
    with tab_content:
        st.markdown("### 📝 Analyse du contenu")
        
        col1, col2 = st.columns(2)
        with col1:
            plot_wordcloud_from_texts(df_filtered, mapping)
        with col2:
            plot_top_ngrams(df_filtered, mapping, n=1, top_k=20)
        
        st.markdown("---")
        col1, col2 = st.columns(2)
        with col1:
            plot_top_ngrams(df_filtered, mapping, n=2, top_k=20)
        with col2:
            plot_top_ngrams(df_filtered, mapping, n=3, top_k=15)
        
        # Stats de contenu
        if mapping['text']:
            st.markdown("#### 📊 Statistiques de contenu")
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("📝 Mots total", f"{kpis['total_words']:,}")
            with col2:
                st.metric("📏 Moy. mots/post", f"{kpis['avg_word_count']:.0f}")
            with col3:
                st.metric("🔗 Avec URL", f"{kpis['has_url_pct']}%")
            with col4:
                st.metric("#️⃣ Avec hashtag", f"{kpis['has_hashtag_pct']}%")
    
    with tab_network:
        st.markdown("### 👥 Analyse du réseau d'acteurs")
        
        plot_author_network(df_filtered, mapping)
        
        # Top hashtags
        if mapping['hashtags']:
            st.markdown("---")
            st.markdown("#### #️⃣ Top 20 hashtags")
            all_hashtags = []
            for hashtags in df_filtered[mapping['hashtags']].dropna():
                if isinstance(hashtags, str):
                    found = re.findall(r'#(\w+)', hashtags)
                    all_hashtags.extend(found)
            
            if all_hashtags:
                hashtag_counts = Counter(all_hashtags).most_common(20)
                df_hashtags = pd.DataFrame(hashtag_counts, columns=['Hashtag', 'Count'])
                
                fig = px.bar(
                    df_hashtags,
                    x='Count',
                    y='Hashtag',
                    orientation='h',
                    title="Top 20 hashtags",
                    color='Count',
                    color_continuous_scale='Viridis',
                )
                fig.update_layout(height=500)
                st.plotly_chart(fig, use_container_width=True)
        
        # Top mentions
        if mapping['mentions']:
            st.markdown("---")
            st.markdown("#### @️⃣ Top 20 comptes mentionnés")
            all_mentions = []
            for mentions in df_filtered[mapping['mentions']].dropna():
                if isinstance(mentions, str):
                    found = re.findall(r'@(\w+)', mentions)
                    all_mentions.extend(found)
            
            if all_mentions:
                mention_counts = Counter(all_mentions).most_common(20)
                df_mentions = pd.DataFrame(mention_counts, columns=['Mention', 'Count'])
                
                fig = px.bar(
                    df_mentions,
                    x='Count',
                    y='Mention',
                    orientation='h',
                    title="Top 20 comptes mentionnés",
                    color='Count',
                    color_continuous_scale='Plasma',
                )
                fig.update_layout(height=500)
                st.plotly_chart(fig, use_container_width=True)
    
    # =================================================================
    # 📊 STATISTIQUES DESCRIPTIVES AVANCÉES
    # =================================================================
    st.markdown("---")
    st.markdown("### 📊 Tableau des statistiques descriptives")
    
    numeric_cols = []
    for key, label in [
        ('likes', 'Likes'), ('shares', 'Shares'), ('comments', 'Comments'),
        ('impressions', 'Impressions'), ('followers', 'Followers')
    ]:
        if mapping[key]:
            numeric_cols.append(mapping[key])
    
    if numeric_cols:
        stats_df = df_filtered[numeric_cols].describe().T
        stats_df = stats_df[['count', 'mean', 'std', 'min', '25%', '50%', '75%', 'max']]
        stats_df.columns = ['Count', 'Mean', 'Std', 'Min', 'P25', 'Median', 'P75', 'Max']
        stats_df = stats_df.round(1)
        
        # Ajouter le skewness et kurtosis
        for col in numeric_cols:
            stats_df.loc[col, 'Skewness'] = round(df_filtered[col].skew(), 2)
            stats_df.loc[col, 'Kurtosis'] = round(df_filtered[col].kurtosis(), 2)
            stats_df.loc[col, 'Zeros%'] = round((df_filtered[col] == 0).mean() * 100, 1)
        
        st.dataframe(stats_df, use_container_width=True)
    
    # =================================================================
    # 💾 EXPORT DU RAPPORT
    # =================================================================
    st.markdown("---")
    st.markdown("### 💾 Export du rapport")
    
    col1, col2 = st.columns(2)
    
    with col1:
        kpis_json = json.dumps(
            {k: v for k, v in kpis.items() if isinstance(v, (int, float, str))},
            ensure_ascii=False, indent=2, default=str
        )
        st.download_button(
            label="📥 Télécharger KPIs (JSON)",
            data=kpis_json,
            file_name="dashboard_kpis.json",
            mime="application/json",
            use_container_width=True,
        )
    
    with col2:
        csv = df_filtered.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Télécharger dataset filtré (CSV)",
            data=csv,
            file_name="dashboard_filtered.csv",
            mime="text/csv",
            use_container_width=True,
        )