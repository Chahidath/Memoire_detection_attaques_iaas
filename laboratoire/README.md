# Campagne de collecte pour agrandir le laboratoire

Tout se lance depuis le **poste légitime** (jamais depuis la machine attaquante).
Pendant la collecte, aucun autre trafic ne doit partir de ce poste.

## Fichiers
- `config_labo.sh` : adresse du portail, comptes, pages. **À adapter en premier** (BASE_URL, pages, champs du formulaire).
- `activite_normale_v3.sh` : activité normale des 3 comptes (alice rapide, bob moyen, carol lente).
- `abus_compte_v3.sh MODE COMPTE` : abus de compte, mode `rapide` (rafale), `moyen` ou `lent` (discret).
- `campagne_labo.sh NB_TOURS [DEPART]` : enchaîne normal, abus, normal.
- `capture_serveur.sh` : à lancer sur le serveur web, pour garder les `.pcap`.
- `journaliser_v2.sh` : vérité terrain horodatée en UTC (déjà utilisé).

## Ordre
1. Sur le serveur web : `sudo ./capture_serveur.sh` (laisser tourner, un .pcap par heure).
2. Sur le poste légitime, dans ce dossier : `chmod +x *.sh`, puis les mots de passe sont demandés par `campagne_labo.sh`.
   Pour l'activité normale seule, exporter avant : `export MDP_alice=... MDP_bob=... MDP_carol=...`
3. **Normal seul** (donne de quoi entraîner) : `./activite_normale_v3.sh 120`, deux fois, sur deux moments différents.
4. **Campagne** : `./campagne_labo.sh 9 0` (9 tours = 3 modes x 3 comptes, environ 3 h 30 avec `DUREE_NORMAL_MIN=5`).
   Version en trois fois : `./campagne_labo.sh 3 0`, puis `3 3`, puis `3 6`.
   Exemple court : `DUREE_NORMAL_MIN=5 ./campagne_labo.sh 9 0`
5. Arrêter la capture (Ctrl+C) et récupérer : `journal-applicatif.csv`, `journal-attaques.csv`, les `.pcap`.

## À m'envoyer / à téléverser dans Colab
`journal-applicatif.csv` (obligatoire pour le notebook `abus_par_compte_multiechelle.ipynb`), `journal-attaques.csv` et les `.pcap` (pour la variante réseau).
