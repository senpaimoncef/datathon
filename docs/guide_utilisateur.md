# Guide utilisateur — Cellule de Crise

Ce guide s'adresse aux personnes qui **utilisent** l'outil (cellule de crise,
communication), pas à celles qui le déploient (voir `guide_deploiement.md`).

## 1. Démarrer

Une fois l'application lancée (`streamlit run app.py`), ouvrez l'URL affichée
dans le terminal (par défaut http://localhost:8501).

## 2. Choisir la crise analysée

L'outil est **multi-crises**. La crise active détermine les narratifs connus,
les faits validés et le ton recommandé utilisés par les agents.

- Pour la changer durablement : renseignez `CRISE_ACTIVE` dans le fichier `.env`
  (ex. `CRISE_ACTIVE=cnc`).
- Les crises disponibles correspondent aux fichiers de `configs/crises/`
  (ex. `cnc.yml`, `exemple_crise.yml`). Pour ajouter une crise, dupliquez
  `exemple_crise.yml`, renommez-le et adaptez son contenu.

## 3. Analyser un message unique

1. Collez le texte d'un tweet/message dans le champ prévu.
2. Lancez l'analyse.
3. Les trois agents s'exécutent :
   - **Analyste** : résumé, narratifs, signaux, publics, niveau de risque.
   - **Stratège** : diagnostic, urgence, recommandations à l'instant / 24h / 72h.
   - **Rédacteur** : communiqué, message court, Q/R, éléments de langage.
4. Le **statut de chaque agent** s'affiche (✅ OK, ⚠️ fallback, ❌ erreur) avec
   le temps de réponse et l'horodatage. En cas de souci sur un agent, utilisez
   le bouton **« Relancer l'agent »** : seul cet agent est relancé.

> ⚠️ Toutes les productions des agents sont des **propositions**. Elles doivent
> être relues et validées par un humain avant toute publication.

## 4. Lire le dashboard

Le dashboard s'ouvre sur une **synthèse exécutive** :

- **Niveau de crise** : faible / modéré / élevé / critique.
- **Score de risque /100** : combinaison pondérée du sentiment négatif (30 %),
  du volume (25 %), de la viralité (20 %), de la concentration des auteurs
  (15 %) et de l'agressivité (10 %).
- **Diagnostic, interprétations automatiques et action recommandée**.

Chaque métrique importante est accompagnée d'une phrase d'interprétation
(ex. « La perception est fortement défavorable, une réponse publique est
recommandée »). En bas figurent une conclusion opérationnelle, une priorité et
une prochaine action.

## 5. Importer un nouveau dataset

Si vous disposez d'un nouvel export de crise :

```bash
python -m services.preprocessing_service chemin/vers/votre_dataset.csv --crise cnc
```

Le prétraitement détecte l'encodage et le séparateur, mappe vos colonnes vers
le schéma de référence, nettoie les textes, normalise les labels et produit un
**rapport qualité** (`data/quality_reports/rapport_qualite.html`). Si des
colonnes obligatoires (`Date`, `Full Text`, `Sentiment`) manquent, l'analyse est
**bloquée** et le rapport indique ce qu'il faut corriger.

## 6. Exporter un rapport

Depuis l'interface, vous pouvez télécharger un **rapport PDF** synthétisant
l'analyse, la stratégie et les messages proposés.

## 7. Bonnes pratiques

- Vérifiez toujours les **faits validés** de la crise avant de diffuser un
  message rédigé par l'IA.
- Ne publiez jamais un message sans relecture humaine.
- Privilégiez un ton factuel, calme et pédagogique (cf. configuration de crise).
- Les données personnelles ne sont pas nécessaires à l'analyse : ne les
  réintroduisez pas manuellement.
