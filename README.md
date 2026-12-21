# Détection d'anomalies par apprentissage profond pour l'investigation forensique en cloud IaaS

Code du mémoire de fin de formation de BATOKO Chahidath Laye
(EPAC/UAC, Génie Informatique et Télécommunications, option Réseaux Informatiques et Internet, 2025-2026).

Le dépôt a trois parties.

## 1. `notebooks/` : détection (Google Colab ou Kaggle)

Un fichier par expérience, cellules dans l'ordre d'exécution.

| Fichier | Expérience | Partie du mémoire |
|---|---|---|
| `01_cic_ids2017.py` | CIC-IDS2017 : auto-encodeurs dense, LSTM et Transformer, forêt d'isolation, règles, Random Forest supervisé, cinq graines, coût de calcul, types d'attaques | chapitres 2 et 3 |
| `02_unsw_nb15.py` | Généralisation sur UNSW-NB15 | chapitre 3 |
| `03_hdfs.py` | Journaux HDFS : LSTM et auto-encodeur sur comptages d'événements | chapitre 3 |
| `04_cert_r42.py` | Initiés simulés CERT r4.2 | chapitre 3 |
| `05_trafic_laboratoire.py` | Trafic réel du laboratoire (captures réseau) | chapitre 3 |
| `06_campagne_abus_compte.py` | Campagne d'abus de compte jouée depuis le poste 1 | chapitre 3 |

```bash
pip install -r requirements.txt
```

Certaines cellules utilisent `google.colab`, des commandes `!pip` / `!kaggle` ou des chemins `/content/...` : hors de Colab ou Kaggle, il faut adapter ces chemins.

## 2. `laboratoire/` : génération du trafic dans le laboratoire NovaTech

Scripts de la campagne d'abus de compte (activité normale d'alice, bob et carol, abus de compte
à trois rythmes, capture sur le serveur web, vérité terrain). Voir `laboratoire/README.md`.
Les mots de passe ne sont jamais écrits dans les fichiers : ils sont lus dans des variables
d'environnement (`MDP_alice`, `MDP_bob`, `MDP_carol`) ou demandés au lancement.

## 3. `forensique/` : chaîne d'investigation (machine collectrice)

| Fichier | Rôle |
|---|---|
| `journaliser.sh` | enregistre la vérité terrain horodatée des attaques, côté attaquant |
| `reconstruction_pcap.py` | reconstruit la chronologie à partir des captures réseau, sans consulter la vérité terrain |
| `rapport.py` | construit la chronologie et l'attribution à partir des preuves collectées |
| `mesure_forensique.py` | mesure le taux de récupération des preuves et le temps d'analyse |
| `injecter_elastic.py` | envoie les preuves dans Elasticsearch pour la visualisation dans Kibana |

## Jeux de données

Les jeux publics ne sont pas redistribués : CIC-IDS2017, UNSW-NB15, HDFS
(`hdfs_train`, `hdfs_test_normal`, `hdfs_test_abnormal`) et CERT r4.2 se téléchargent auprès de leurs auteurs.
`01_cic_ids2017.py` télécharge CIC-IDS2017 depuis Kaggle avec un jeton personnel
(`KGAT_xxxxxxxxxxxxxxxx` est un exemple à remplacer). Les captures réseau et les journaux du
laboratoire ne sont pas inclus (voir `.gitignore`).

## Reproductibilité

Les auto-encodeurs sont entraînés avec les graines 0 à 4. Les seuils de décision sont calculés sur
les seules données d'apprentissage (95e centile de l'erreur de reconstruction du trafic normal).
