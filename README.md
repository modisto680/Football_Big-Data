# ⚽ Analyse et prédiction de la performance des joueurs des 5 grands championnats européens

Projet Big Data dans le cloud (M2 Data & IA). Pipeline complet en **Python sur Google Colab** :
extraction d'open data (FBref + API Understat) → stockage dans **MongoDB Atlas** et **Neo4j Aura** →
nettoyage (pandas, PySpark) → visualisation → machine learning (clustering + régression), jusqu'à la **prévision de la saison en cours 2026-27**.

![Schéma du workflow](docs/workflow.png)

---

## 1. Problématique

À partir des statistiques individuelles de tous les joueurs de **Premier League, La Liga, Serie A, Bundesliga et Ligue 1**,
on cherche à répondre à trois questions :

1. **Décrire** : comment évoluent les championnats (buts par match, part de joueurs étrangers, flux de joueurs entre ligues), et où en est la saison en cours ?
2. **Segmenter** : quels grands **profils de jeu** existent, et quels joueurs sont statistiquement hors norme ? → *K-means, DBSCAN*
3. **Prédire** : combien de **buts + passes décisives par 90 minutes** chaque joueur produira-t-il en **2026-27** ? → *Régression linéaire, forêt aléatoire*

## 2. Données

| Source | Accès | Saisons | Contenu |
|---|---|---|---|
| **FBref « Big 5 »**, publié par le projet open source [worldfootballR_data](https://github.com/JaseZiv/worldfootballR_data) | Fichiers en téléchargement HTTP, sans clé | 2017-18 → 2024-25 | Statistiques détaillées par joueur × club × saison : buts, xG, passes, défense, possession, nationalité, âge (5 tables) |
| **[Understat](https://understat.com)** | API JSON publique `getLeagueData`, sans clé | 2017-18 → **2026-27 (en cours)** | Par joueur × saison : minutes, buts, passes décisives, xG, xA, tirs, passes clés, xGChain, xGBuildup ; tous les matchs (score, xG) |

**Pourquoi deux sources ?** L'archive FBref s'arrête en 2024-25 : en janvier 2026, FBref a perdu le droit de publier ses statistiques
avancées et le jeu de données n'est plus mis à jour. Understat couvre toutes les saisons jusqu'à la saison en cours ; il sert à la
prévision 2026-27. L'âge et la nationalité, absents d'Understat, sont repris de FBref en rapprochant les joueurs par leur nom.

## 3. Architecture et outils

| Étape | Notebook Colab | Outils | Lit | Écrit |
|---|---|---|---|---|
| 1 · Extraction (batch) | [`01_extraction.ipynb`](notebooks/01_extraction.ipynb) [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/modisto680/Football_Big-Data/blob/main/notebooks/01_extraction.ipynb) | requests, pyreadr, pandas, pymongo | FBref (fichiers), Understat (JSON) | MongoDB `raw_*` |
| 2 · Traitement | [`02_traitement.ipynb`](notebooks/02_traitement.ipynb) [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/modisto680/Football_Big-Data/blob/main/notebooks/02_traitement.ipynb) | pandas, **PySpark**, pymongo, neo4j | MongoDB `raw_*` | MongoDB (données propres) + **graphe Neo4j** |
| 3 · Visualisation | [`03_visualisation.ipynb`](notebooks/03_visualisation.ipynb) [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/modisto680/Football_Big-Data/blob/main/notebooks/03_visualisation.ipynb) | matplotlib, plotly, agrégations MongoDB, Cypher | MongoDB + Neo4j | `figures/` |
| 4 · Machine learning | [`04_machine_learning.ipynb`](notebooks/04_machine_learning.ipynb) [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/modisto680/Football_Big-Data/blob/main/notebooks/04_machine_learning.ipynb) | scikit-learn | MongoDB | MongoDB + Neo4j (profils, prévisions) |

Le pipeline fonctionne en **batch** : relancer les notebooks récupère les dernières journées de la saison en cours. Chaque collection
est vidée puis rechargée et le graphe est reconstruit : une relance **remplace** les données, elle ne les duplique pas.

### Infrastructure cloud et nombre de nœuds

| Service | Offre | Nœuds |
|---|---|---|
| **MongoDB Atlas** | Cluster M0 (gratuit) | **3 nœuds** (replica set : 1 primaire + 2 secondaires), affichés à la fin du notebook 1 |
| **Neo4j Aura** | AuraDB Free | **1 serveur** |
| **Google Colab** | Gratuit | 1 machine virtuelle (Spark en mode `local[*]`) |

Contenu du **graphe Neo4j** (construit à partir de FBref 2017-18 → 2024-25) :

| Nœuds | Nombre | Relations | Nombre |
|---|---:|---|---:|
| `Player` | 7 199 | `PLAYED_FOR` (avec saison, minutes, buts, passes, xG) | 22 415 |
| `Club` | 150 | `HAS_NATIONALITY` | 7 199 |
| `Country` | 136 | `PLAYS_IN` (avec saison) | 780 |
| `League` | 5 | | |
| **Total** | **7 490 nœuds** | **Total** | **30 394 relations** |

## 4. Modèle de données

### MongoDB Atlas (base `football`)

| Collection | Grain | Créée par |
|---|---|---|
| `raw_standard`, `raw_shooting`, `raw_passing`, `raw_defense`, `raw_possession` | Données brutes FBref, 1 document = 1 ligne source + métadonnées (`_source`, `_extracted_at`) | Notebook 1 |
| `raw_understat_players`, `raw_understat_matches` | Données brutes Understat (joueurs, matchs) | Notebook 1 |
| `players_season` | Joueur × club × saison FBref, nettoyé et enrichi (stats par 90 min, ratios) | Notebook 2 |
| `players` | 1 document par joueur avec ses saisons **imbriquées** (modèle document) | Notebook 2 |
| `clubs_season` | Club × saison (FBref) | Notebook 2 |
| `league_season` | Championnat × saison (calculé avec **Spark SQL**) | Notebook 2 |
| `understat_season` | Joueur × saison Understat 2017-18 → 2026-27, stats par 90 min, âge repris de FBref | Notebook 2 |
| `standings` | Classement des clubs par saison, calculé à partir des matchs (dont la saison en cours) | Notebook 2 |
| `ml_clusters` | Centroïdes et noms des profils K-means | Notebook 4 |
| `predictions_2026_27` | Prévisions G+A/90 pour la saison 2026-27 | Notebook 4 |
| `ml_results`, `etl_runs` | Métriques des modèles, journal d'exécution | Notebooks 1, 2, 4 |

### Neo4j Aura

```
(:Player {id, name, born, position, profile, atypical, predicted_ga_p90_2026_27})
    -[:PLAYED_FOR {season, matches, minutes, goals, assists, xg}]->(:Club {name})
(:Club)-[:PLAYS_IN {season}]->(:League {name, country})
(:Player)-[:HAS_NATIONALITY]->(:Country {code})
```

Le graphe sert aux requêtes de **parcours** : flux de joueurs entre championnats, clubs qui « exportent » le plus, coéquipiers les plus fréquents d'un joueur.

## 5. Traitements (notebook 2)

- Fusion des 5 tables FBref sur la clé *saison + identifiant FBref + club* ; suppression des doublons.
- Identifiant joueur stable extrait de l'URL FBref ; âge au format `24-260` converti en années ; poste principal (`FW,MF` → Attaquant).
- Valeurs manquantes : compteurs manquants à 0 pour les tables complètes ; défense et possession (absentes pour ~3 % des lignes) laissées à `null`.
- Indicateurs **par 90 minutes**, réussite des passes et des dribbles, buts − xG, indicateur de joueur régulier (≥ 900 min).
- Agrégats championnat × saison en **PySpark** (Spark SQL).
- Understat : typage, poste principal, agrégation par joueur et saison, stats par 90 min, âge repris de FBref, classement des clubs à partir des matchs.

## 6. Visualisations (notebook 3)

| | |
|---|---|
| ![](docs/figures/01_buts_par_match.png) | ![](docs/figures/02_part_etrangers.png) |
| ![](docs/figures/03_top_buteurs_2025.png) | ![](docs/figures/07_flux_championnats.png) |
| ![](docs/figures/08_clubs_exportateurs.png) | ![](docs/figures/06_correlations.png) |

Le notebook ajoute les **meilleurs buteurs 2025-26** et ceux de la **saison en cours 2026-27** (buts vs xG), ainsi que le classement provisoire
de chaque championnat. Graphique interactif plotly (buts vs xG) : [`docs/figures/04_buts_vs_xg.html`](docs/figures/04_buts_vs_xg.html).

## 7. Machine learning (notebook 4)

### Clustering : profils de joueurs (K-means + DBSCAN)

- 1 349 joueurs de champ ayant joué ≥ 900 min en 2024-25 (dernière saison des données FBref détaillées), 18 indicateurs par 90 min standardisés.
- **K-means** : k choisi par la méthode du coude et le score de silhouette (k = 4). Profils obtenus : *créateurs* (passes clés, xAG), *finisseurs* (xG, buts, tirs), *défenseurs centraux* (dégagements, interceptions), *relanceurs* (réussite et volume de passes).
- **DBSCAN** sur les 5 premières composantes de l'ACP (eps choisi par la courbe des k-distances) : 23 joueurs **atypiques** (Salah, Mbappé, Yamal, Raphinha, Olise, Dembélé…).

| | |
|---|---|
| ![](docs/figures/21_profils_kmeans.png) | ![](docs/figures/22_clusters_acp.png) |

### Régression : prévoir G+A/90 en 2026-27

Données `understat_season`. Paires (saison N → N+1) de joueurs de champ ayant joué ≥ 900 min les deux saisons.
Variables : statistiques par 90 min de la saison N (buts, passes, xG, xA, tirs, passes clés, xGChain, xGBuildup), temps de jeu, âge, poste, championnat.

| Jeu | Saisons prédites | Rôle |
|---|---|---|
| **Entraînement** | 2018-19 → 2022-23 (à partir de 2017-18 → 2021-22) | apprendre |
| **Test** | 2023-24, 2024-25, 2025-26 | mesurer l'erreur sur des saisons jamais vues |
| **Prévision** | **2026-27** (saison en cours) | à partir des statistiques 2025-26 |

- Modèles comparés à une référence naïve (« le joueur refera la même saison ») : **régression linéaire** et **forêt aléatoire** (MAE, RMSE, R², et MAE par saison testée).
- Le modèle final, entraîné sur toutes les paires, prédit 2026-27 ; les prévisions sont stockées dans `predictions_2026_27` et sur les nœuds `Player`.
- **Suivi en cours de saison** : les prévisions sont comparées aux performances réelles depuis le début de 2026-27 (joueurs ≥ 450 min). Ce point d'étape se précise à chaque relance.

Les métriques exactes sont affichées dans le notebook 4 et enregistrées dans la collection `ml_results`.

## 8. Reproduire le projet

1. **MongoDB Atlas** : créer un cluster **M0** gratuit, un utilisateur de base de données, et autoriser l'accès réseau depuis `0.0.0.0/0` (les IP de Colab changent). Copier la chaîne de connexion `mongodb+srv://...`.
2. **Neo4j Aura** : créer une instance **AuraDB Free**, télécharger le fichier d'identifiants (URI `neo4j+s://...`, utilisateur, mot de passe).
3. **Colab** : ouvrir chaque notebook avec son badge « Open in Colab » (tableau de la section 3), puis dans **Secrets** (🔑) ajouter, avec « Accès au notebook » coché :

   | Nom | Valeur |
   |---|---|
   | `MONGO_URI` | `mongodb+srv://<user>:<mot_de_passe>@<cluster>.mongodb.net/` |
   | `NEO4J_URI` | `neo4j+s://<id>.databases.neo4j.io` |
   | `NEO4J_USERNAME` | `neo4j` (ou l'utilisateur fourni) |
   | `NEO4J_PASSWORD` | mot de passe Aura |

4. Exécuter les notebooks **dans l'ordre** 01 → 04 (*Exécution → Tout exécuter*). Durée totale : environ 10 minutes.

Aucun identifiant n'est écrit dans le code : tout passe par les Secrets Colab.

## 9. Captures d'écran

| Capture | Fichier |
|---|---|
| Collections dans MongoDB Atlas (Data Explorer) | `docs/captures/atlas_collections.png` |
| Topologie du cluster Atlas (3 nœuds) | `docs/captures/atlas_noeuds.png` |
| Graphe dans Neo4j Aura (Explore / Query) | `docs/captures/neo4j_graphe.png` |
| Exécution des notebooks dans Colab | `docs/captures/colab_*.png` |

## 10. Limites et pistes

- L'archive FBref s'arrête en 2024-25 : le clustering détaillé (défense, possession) porte sur cette saison, la prévision 2026-27 sur Understat.
- L'âge des joueurs arrivés dans le Big 5 après 2024-25 est inconnu (remplacé par la médiane dans le modèle, avec un indicateur).
- Pas de données de blessures, de valeur marchande ni de qualité d'effectif : une partie de la variance de la performance reste inexpliquée.
- Le pipeline est en batch ; une *speed layer* (ingestion des matchs en direct) n'était pas nécessaire pour ce projet.

## Structure du dépôt

```
├── notebooks/
│   ├── 01_extraction.ipynb
│   ├── 02_traitement.ipynb
│   ├── 03_visualisation.ipynb
│   └── 04_machine_learning.ipynb
├── docs/
│   ├── workflow.png          # schéma du workflow
│   ├── figures/              # graphiques produits par les notebooks 3 et 4
│   └── captures/             # captures d'écran Atlas, Aura, Colab
├── requirements.txt
└── README.md
```

*Sources des données : FBref via worldfootballR_data, et Understat (usage pédagogique).*
