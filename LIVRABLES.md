# Livrables — Refactor & enrichissement « Cellule de Crise »

## 1. Fichiers modifiés
- `config.py` — piloté par variables d'environnement ; `DATASET_PATH` par défaut
  corrigé vers le dataset le plus complet (`dataset_agressivite.csv`) ;
  validation des colonnes obligatoires/optionnelles.
- `utils/cache.py` — chargement par chemin explicite, robuste aux colonnes
  absentes ; ajout de `clear_dataframe_cache()`.
- `tools.py` — `TOOLS` déplacé en fin de fichier (l'outil sentiment n'était
  jamais exposé) ; 5 outils avec docstring + gestion d'erreur ; plus de chemin
  codé en dur.
- `agents.py` — suppression de `import ollama` (inutilisé) ; `safe_invoke_agent`,
  fallbacks anti effet-domino, statuts par agent, `relancer_agent`, prompts
  enrichis et pilotés par la configuration de crise.
- `app.py` — statut réel des agents (au lieu de « 3/3 » figé) + expander de
  statut détaillé + bouton « Relancer l'agent ».
- `dashboard.py` — bloc « Synthèse exécutive » (niveau, score, interprétations)
  en tête du dashboard.
- `requirements.txt` — aligné sur les imports réels (retrait de
  `ollama`/`scipy`/`scikit-learn`, ajout de `PyYAML`, `openpyxl`, `chardet`…).
- `.gitignore` — durci (secrets, caches, données, logs, exports).

## 2. Fichiers ajoutés
- `.env.example`, `.dockerignore`
- `crisis_config.py`
- `configs/crises/cnc.yml`, `configs/crises/exemple_crise.yml`
- `schema/dictionnaire_bdd_v2.yml`
- `services/preprocessing_service.py`
- `services/data_minimization.py`
- `services/dashboard_insights.py`
- `docs/charte_rgpd.md`, `docs/registre_traitement_rgpd.md`
- `docs/architecture.md`, `docs/guide_utilisateur.md`, `docs/guide_deploiement.md`
- `tests/` : `test_config.py`, `test_preprocessing.py`, `test_rgpd_minimization.py`,
  `test_dashboard_metrics.py`, `test_agents.py`
- `README.md` réécrit, ce fichier `LIVRABLES.md`

## 3. Bugs corrigés
- **Clé API Mistral exposée** dans `.env` → supprimée, remplacée par
  `.env.example`. **À RÉVOQUER d'urgence.**
- Outil `analyser_sentiment_score` jamais exposé (ordre de `TOOLS`).
- Aucune gestion d'erreur dans l'orchestration → un agent en échec plantait tout.
- `DATASET_PATH` pointant vers un dataset incomplet (colonnes manquantes).
- Statut d'agents figé « 3/3 » dans l'interface.
- Chemins de fichiers codés en dur (`tools.py`, `dashboard.py`).
- Label `crise` corrompu par URL-encoding (`%C3%A9` → `é`).
- Import `ollama` inutile ; dépendances fantômes dans `requirements.txt`.

## 4. Nouvelles fonctionnalités
- Configuration **multi-crises** (plus seulement le CNC).
- Sous-agent de **prétraitement** + rapport qualité (JSON/HTML) + blocage si
  dataset trop incomplet.
- **Minimisation RGPD** des données avant envoi au LLM (pseudonymisation,
  allow-list).
- **Score de risque /100** + interprétations automatiques + synthèse exécutive.
- **Robustesse des agents** : statut par agent, fallbacks, relance unitaire.
- Dictionnaire de données **v2** enrichi (colonnes brutes, dérivées, RGPD).
- Suite de **tests** automatisés.

## 5. Limites restantes
- Le pipeline LLM réel (langchain/torch) n'a pas pu être exécuté dans
  l'environnement de travail ; validé par compilation, AST et tests unitaires
  hors-LLM. À tester en environnement complet.
- Le prétraitement se lance en ligne de commande (intégration UI = roadmap).
- Le dictionnaire v2 a été **reconstruit** (l'original `dictionnaire_bdd(2)`
  n'était pas fourni dans le ZIP).
- Qualité d'analyse dépendante de la qualité du dataset d'entrée.

## 6. Lancer le projet
```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # renseigner MISTRAL_API_KEY
streamlit run app.py
```

## 7. Lancer les tests
```bash
pip install pytest
python -m pytest tests/ -q
```

## 8. Checklist de déploiement propre
- [ ] `.env` créé depuis `.env.example`, non versionné
- [ ] Clé API d'origine **révoquée**, nouvelle clé en place
- [ ] venv neuf + `requirements.txt`
- [ ] Dataset prétraité, rapport qualité `blocked: false`
- [ ] Pas de `__pycache__`/log/export dans le livrable
- [ ] HTTPS + contrôle d'accès devant Streamlit
- [ ] `pytest` au vert

## 9. Checklist RGPD
- [ ] Finalité documentée (charte + registre)
- [ ] Données personnelles minimisées avant LLM (pseudonymisation active)
- [ ] Pas de profilage individuel ni de ciblage politique
- [ ] Validation humaine obligatoire avant publication
- [ ] Durées de conservation définies selon le contexte
- [ ] Exports anonymisés/pseudonymisés
- [ ] Aucune clé API dans le code source
- [ ] AIPD évaluée si traitement à grande échelle

## 10. Roadmap courte
- Intégrer le prétraitement et le rapport qualité dans l'UI.
- Détection de coordination / campagnes ; alerting sur seuils de risque.
- Connecteurs de collecte + historisation et comparaison inter-crises.
