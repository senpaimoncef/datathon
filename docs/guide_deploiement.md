# Guide de déploiement — Cellule de Crise

Ce guide décrit une mise en production **propre et sécurisée**.

## 1. Prérequis

- Python 3.10+ (testé sur 3.10–3.12).
- Une clé API Mistral **valide** (et **non** celle qui a fuité dans le ZIP
  d'origine — voir §6 Sécurité).
- ~2–3 Go d'espace disque (modèle CamemBERT téléchargé au premier lancement).

## 2. Installation propre

```bash
git clone <votre_dépôt>            # ou décompressez le livrable
cd datathon

python -m venv venv
source venv/bin/activate           # Windows : venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

Aucune dépendance inutile (`ollama`, `scipy`, `scikit-learn` ont été retirées :
elles n'étaient pas importées).

## 3. Configuration

```bash
cp .env.example .env
```

Éditez `.env` :

```
MISTRAL_API_KEY=...          # votre clé, jamais commitée
MISTRAL_MODEL=mistral-large-latest
DATASET_PATH=data/dataset_agressivite.csv
CRISE_ACTIVE=cnc
LOG_LEVEL=INFO
```

Le `.env` est exclu par `.gitignore` et `.dockerignore` : il ne doit **jamais**
être versionné ni inclus dans une image.

## 4. Préparation des données

Placez votre dataset dans `data/` puis prétraitez-le :

```bash
python -m services.preprocessing_service data/votre_dataset.csv --crise cnc
```

Vérifiez `data/quality_reports/rapport_qualite.html`. Si le rapport indique
`blocked: true`, corrigez les colonnes obligatoires manquantes avant d'aller
plus loin.

## 5. Lancement

```bash
streamlit run app.py
# Production : streamlit run app.py --server.port 8501 --server.address 0.0.0.0
```

Placez de préférence l'application derrière un reverse proxy (HTTPS,
authentification) ; ne l'exposez pas directement sur Internet sans contrôle
d'accès.

## 6. Sécurité (à faire impérativement)

- 🔴 **Révoquer/roter la clé Mistral exposée** dans le ZIP d'origine
  (`X8pk…esUt`) : elle doit être considérée comme compromise.
- Vérifier qu'aucun `.env`, cache `__pycache__`, log ou export ne part en
  production ni dans le dépôt (déjà couvert par `.gitignore`/`.dockerignore`).
- Restreindre l'accès réseau et journaliser les accès.

## 7. Tests de non-régression

```bash
pip install pytest
python -m pytest tests/ -q
```

`test_agents.py` est ignoré si `langchain`/`torch` ne sont pas installés ; il
s'exécute en environnement complet.

## 8. Checklist de déploiement propre

- [ ] `.env` créé à partir de `.env.example`, **non** versionné.
- [ ] Clé API d'origine **révoquée**, nouvelle clé en place.
- [ ] Dépendances installées depuis `requirements.txt` dans un venv neuf.
- [ ] Dataset prétraité, rapport qualité vérifié (`blocked: false`).
- [ ] Aucun `__pycache__`, log ou export dans le livrable.
- [ ] Application derrière HTTPS + contrôle d'accès.
- [ ] Tests `pytest` au vert.
- [ ] Documentation RGPD (`docs/charte_rgpd.md`, `registre_traitement_rgpd.md`)
      relue et adaptée au contexte réel (durées de conservation, AIPD).

## 9. Conteneurisation (optionnel)

Un `.dockerignore` est fourni. Exemple minimal de `Dockerfile` :

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.address", "0.0.0.0"]
```

La clé API est passée au runtime (`-e MISTRAL_API_KEY=...` ou secret), jamais
copiée dans l'image.
