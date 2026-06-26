# Architecture — Cellule de Crise

## 1. Vue d'ensemble

Le projet suit un découpage en couches : **ingestion → prétraitement → analyse
IA → décision → restitution**, avec la conformité RGPD appliquée transversalement
(minimisation avant tout appel LLM).

```
            ┌──────────────────────────────────────────────┐
            │                  app.py (Streamlit)           │
            │   analyse unitaire · analyse de masse · UI    │
            └───────────────┬──────────────┬───────────────┘
                            │              │
              ┌─────────────▼───┐   ┌──────▼───────────────┐
              │   agents.py     │   │    dashboard.py      │
              │  orchestration  │   │  + dashboard_insights │
              │  3 agents ReAct │   │  (score de risque)    │
              └───────┬─────────┘   └──────────────────────┘
                      │
        ┌─────────────┼──────────────┬───────────────┐
        ▼             ▼              ▼               ▼
   tools.py    sentiment_model   crisis_config   data_minimization
  (5 outils)     (CamemBERT)     (configs/*.yml)   (RGPD pré-LLM)
        │
        ▼
  services/preprocessing_service.py  ◄── schema/dictionnaire_bdd_v2.yml
  (encodage, mapping, nettoyage, rapport qualité)
```

## 2. Modules

| Module | Rôle |
|---|---|
| `app.py` | Interface Streamlit. Affiche le statut réel des agents et un bouton « Relancer l'agent ». |
| `agents.py` | Définit les 3 agents (analyste, stratège, rédacteur), `safe_invoke_agent()`, `orchestrer_crise()`, `relancer_agent()` et les fallbacks anti effet-domino. |
| `tools.py` | Outils exposés aux agents (`TOOLS` défini en fin de fichier). |
| `sentiment_model.py` | Sentiment et émotions via CamemBERT, en local. |
| `dashboard.py` | Visualisations Plotly + synthèse exécutive en tête. |
| `services/dashboard_insights.py` | Métriques, `risk_score()`, interprétations automatiques, `executive_summary()`. |
| `services/preprocessing_service.py` | Détection encodage/séparateur, mapping de colonnes, nettoyage texte, normalisation labels, rapport qualité, blocage si dataset incomplet. |
| `services/data_minimization.py` | `prepare_llm_context()`, `pseudonymize_authors()`, `assert_no_personal_data()`. |
| `config.py` | Configuration pilotée par variables d'environnement, validation du dataset. |
| `crisis_config.py` | Chargement de la configuration **par crise** depuis `configs/crises/`. |
| `schema/dictionnaire_bdd_v2.yml` | Dictionnaire canonique : colonnes brutes, dérivées, types, RGPD. |

## 3. Flux de données

1. **Ingestion** : un CSV/Excel d'export Twitter/X est fourni.
2. **Prétraitement** (`preprocessing_service`) : encodage/séparateur détectés,
   colonnes mappées vers le schéma canonique, textes nettoyés, labels normalisés
   (dont correction de l'URL-encoding type `%C3%A9` → `é`), colonnes dérivées
   ajoutées, rapport qualité produit. L'analyse est **bloquée** si une colonne
   obligatoire manque.
3. **Minimisation RGPD** (`data_minimization`) : avant tout envoi au LLM, on ne
   garde qu'une allow-list de champs utiles et on pseudonymise les auteurs.
4. **Analyse IA** (`agents` + `tools` + `sentiment_model`) : les 3 agents sont
   orchestrés avec gestion d'erreur par agent et fallbacks.
5. **Décision** (`dashboard_insights`) : score de risque /100 et interprétations.
6. **Restitution** (`app`, `dashboard`, `services/pdf`) : interface, synthèse
   exécutive, export PDF — toujours sous validation humaine.

## 4. Configuration par crise

Chaque crise est décrite par un YAML dans `configs/crises/` (organisation,
secteur, narratifs, faits validés, mots interdits, ton recommandé). Les agents
consomment cette configuration au lieu de prompts codés en dur. La crise active
est choisie via `CRISE_ACTIVE` (`.env`) ou l'argument `--crise`. Un repli sûr
(`_FALLBACK`) s'applique si aucun fichier n'est trouvé.

## 5. Robustesse des agents

`safe_invoke_agent()` encapsule chaque appel, capture l'exception, journalise et
retourne un statut structuré (`success`, `output`, `error`, `duration`,
`timestamp`). Si le stratège échoue, une stratégie de secours est générée et le
rédacteur continue ; si le rédacteur échoue, un brouillon minimal est produit.
Aucune défaillance isolée n'interrompt le pipeline.

## 6. Roadmap

- **Court terme** : connecter le bouton de prétraitement directement dans l'UI
  Streamlit (aujourd'hui en ligne de commande) ; afficher le rapport qualité HTML
  dans l'interface.
- **Moyen terme** : détection de coordination / campagnes (réseau d'auteurs) ;
  alerting temps réel sur seuils de risque ; multilingue.
- **Long terme** : connecteurs de collecte (API X, autres réseaux) ;
  historisation et comparaison inter-crises ; module d'évaluation des messages.
