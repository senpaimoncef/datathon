# Charte RGPD — Outil d'analyse de crise informationnelle

## Finalité du traitement
Analyser de manière **agrégée** des contenus **publics** liés à une crise
informationnelle, afin d'aider une cellule de communication à comprendre la
situation et à préparer des réponses validées par un humain.

## Types de données collectées
Texte de publications publiques, pseudonyme/auteur, URL, date, métriques
d'engagement (likes, partages, commentaires), langue, localisation déclarative,
et labels analytiques dérivés (sentiment, narratif, agressivité, crise).

## Bases légales possibles
- Intérêt légitime (analyse de réputation/crise sur contenus publics) ;
- Mission d'intérêt public (selon l'organisme) ;
- À documenter au cas par cas avec le DPO.

## Données personnelles traitées
Pseudonymes, identifiants de compte, mentions, éventuelle localisation. Ces
champs sont **pseudonymisés** avant analyse approfondie et **exclus** des envois
au LLM (voir `services/data_minimization.py`).

## Données sensibles potentielles
Le champ « genre supposé » et la localisation peuvent révéler des informations
sensibles. **Ils ne doivent jamais servir à profiler ni cibler des individus**
et sont retirés des exports.

## Minimisation
Seuls les champs utiles à l'analyse agrégée sont conservés et transmis au LLM :
`date, texte_nettoye, sentiment, engagement, crise, narratif, agressivite`.

## Durées de conservation (proposées)
- Données brutes : 30 à 90 jours.
- Données pseudonymisées : 6 à 12 mois.
- Rapports agrégés : durée plus longue possible.

## Droits des personnes
Information, accès, rectification, effacement, opposition. Une procédure de
demande doit être prévue par l'organisation responsable du traitement.

## Mesures de sécurité
Pseudonymisation, contrôle d'accès, suppression des secrets du code, logs
minimisés, exports sécurisés, clés API hors du dépôt (`.env`).

## Usage des agents IA
Les agents produisent des **propositions** (analyse, stratégie, messages). Toute
production destinée à publication **doit être validée par un humain**. Aucune
décision automatisée individuelle n'est prise.

## Pseudonymisation / anonymisation
Les auteurs sont remplacés par `Auteur_001`, `Auteur_002`, … La table de
correspondance n'est **jamais** transmise au LLM ni exportée.

## Gestion des exports et des logs
Exports anonymisés/pseudonymisés ; logs sans données personnelles inutiles ;
les deux sont exclus du dépôt via `.gitignore`.

## Limites d'usage (interdits)
- Le système ne doit pas profiler individuellement des personnes.
- Il ne doit pas servir à cibler politiquement des individus.
- Il ne produit aucune décision automatisée sans validation humaine.
- Les clés API ne doivent jamais être stockées dans le code source.
