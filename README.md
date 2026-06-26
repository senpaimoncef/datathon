# Cellule de Crise — Analyse de crise informationnelle par agents IA

Outil d'analyse de crise informationnelle (à l'origine centré sur le CNC,
désormais **générique et multi-crises**). Il combine un modèle de sentiment
local (CamemBERT), trois agents IA (analyste, stratège, rédacteur) orchestrés
via LangGraph, un dashboard décisionnel et un pipeline de prétraitement de
datasets conforme RGPD.

## 1. Présentation du projet
Le système ingère des contenus publics (export Twitter/X), les nettoie et les
restructure selon un dictionnaire de données, calcule des métriques de crise,
produit un diagnostic, une stratégie et des messages de réponse — toujours
**soumis à validation humaine** avant publication.

## 2. Objectif
Aider une cellule de communication à : comprendre une crise, en mesurer le
risque, et préparer rapidement des réponses factuelles, dans le respect du RGPD.

## 3. Architecture
- `app.py` — interface Streamlit (analyse unitaire + analyse de masse).
- `agents.py` — agents ReAct + orchestration robuste (`safe_invoke_agent`, fallbacks).
- `tools.py` — outils exposés aux agents.
- `sentiment_model.py` — sentiment/émotions CamemBERT (local).
- `dashboard.py` — visualisations + synthèse exécutive.
- `config.py` / `crisis_config.py` — configuration globale et **par crise**.
- `services/preprocessing_service.py` — prétraitement & rapport qualité.
- `services/data_minimization.py` — minimisation RGPD avant LLM.
- `services/dashboard_insights.py` — score de risque & interprétations.
- `schema/dictionnaire_bdd_v2.yml` — dictionnaire de données canonique.
- `configs/crises/*.yml` — une configuration par crise.
- `docs/` — RGPD, guides. `tests/` — tests automatisés.

Voir `docs/architecture.md` pour le détail.

## 4. Installation locale
```bash
python -m venv venv
source venv/bin/activate        # Windows : venv\Scripts\activate
pip install -r requirements.txt
```

## 5. Configuration du .env
```bash
cp .env.example .env
# puis éditer .env et renseigner MISTRAL_API_KEY
```
Le `.env` n'est **jamais** commité (voir `.gitignore`).

## 6. Lancement Streamlit
```bash
streamlit run app.py
```

## 7. Prétraitement d'un nouveau dataset
```bash
python -m services.preprocessing_service chemin/vers/dataset.csv --crise cnc
```
Produit `data/processed/dataset_clean.csv` et un rapport qualité
(`data/quality_reports/rapport_qualite.json` et `.html`). L'analyse est
**bloquée** si les colonnes obligatoires (`Date`, `Full Text`, `Sentiment`)
sont absentes.

## 8. Utilisation des agents
Dans l'interface, coller un message puis lancer le pipeline complet. Le statut
réel de chaque agent (OK / fallback / erreur) s'affiche, avec un bouton
« Relancer l'agent ». Pour changer de crise : variable `CRISE_ACTIVE` du `.env`
ou fichier dans `configs/crises/`.

## 9. Interprétation du dashboard
Le dashboard affiche en tête une **synthèse exécutive** : niveau de crise, score
de risque /100, diagnostic, interprétations automatiques et action recommandée.

## 10. Export des rapports
Un rapport PDF de l'analyse complète est téléchargeable depuis l'interface.

## 11. Limites
- Le sentiment et les labels dépendent de la qualité du dataset d'entrée.
- Les productions des agents sont des **propositions** à valider par un humain.
- Le dictionnaire v2 a été reconstruit à partir des colonnes réelles
  (le `dictionnaire_bdd(2)` d'origine n'était pas fourni).

## 12. RGPD et sécurité
Voir `docs/charte_rgpd.md` et `docs/registre_traitement_rgpd.md`. Données
personnelles minimisées et pseudonymisées avant tout envoi au LLM.

## 13. Roadmap
Voir la fin de `docs/architecture.md`.

## Tests
```bash
pip install pytest
python -m pytest tests/ -q
```
