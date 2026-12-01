# ⚽ Analyse et prédiction de la performance des joueurs des 5 grands championnats européens

Projet Big Data dans le cloud (M2 Data & IA). Pipeline complet en **Python sur Google Colab** :
extraction d'open data → stockage dans **MongoDB Atlas** et **Neo4j Aura** → nettoyage (pandas, PySpark) →
visualisation → machine learning (clustering + régression).

![Schéma du workflow](docs/workflow.png)

---

## 1. Problématique

À partir des statistiques individuelles de tous les joueurs de **Premier League, La Liga, Serie A, Bundesliga et Ligue 1**
sur 8 saisons (2017-18 à 2024-25), on cherche à répondre à trois questions :

1. **Décrire** : comment évoluent les championnats (buts par match, part de joueurs étrangers, flux de joueurs entre ligues) ?
2. **Segmenter** : quels grands **profils de jeu** existent, et quels joueurs sont statistiquement hors norme ? → *K-means, DBSCAN*
3. **Prédire** : peut-on prédire les **buts + passes décisives par 90 minutes** d'un joueur la saison suivante ? → *Régression linéaire, forêt aléatoire*

## 2. Données

| | |
|---|---|
| **Source** | Statistiques joueurs [FBref](https://fbref.com) « Big 5 », publiées en open data par le projet [worldfootballR_data](https://github.com/JaseZiv/worldfootballR_data) (releases GitHub, aucune clé API) |
| **Tables utilisées** | `standard`, `shooting`, `passing`, `defense`, `possession` |
| **Périmètre** | 5 championnats × 8 saisons complètes (2017-18 → 2024-25) ; la source, archivée à l'été 2025, ne contient pas les saisons 2025-26 (sauf ses premières journées) et 2026-27 |
| **Volume brut** | ~110 000 documents (≈ 22 400 lignes joueur × club × saison par table, 26 à 38 colonnes) |
| **Volume traité** | 22 415 lignes joueur-club-saison, 7 199 joueurs, 150 clubs, 136 nationalités |

## 3. Architecture et outils

| Étape | Notebook Colab | Outils | Lit | Écrit |
|---|---|---|---|---|
| 1 · Extraction (batch) | [`01_extraction.ipynb`](notebooks/01_extraction.ipynb) [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/modisto680/Football_Big-Data/blob/main/notebooks/01_extraction.ipynb) | requests, pyreadr, pandas, pymongo | Open data (HTTP) | MongoDB `raw_*` |
| 2 · Traitement | [`02_traitement.ipynb`](notebooks/02_traitement.ipynb) [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/modisto680/Football_Big-Data/blob/main/notebooks/02_traitement.ipynb) | pandas, **PySpark**, pymongo, neo4j | MongoDB `raw_*` | MongoDB (données propres) + **graphe Neo4j** |
| 3 · Visualisation | [`03_visualisation.ipynb`](notebooks/03_visualisation.ipynb) [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/modisto680/Football_Big-Data/blob/main/notebooks/03_visualisation.ipynb) | matplotlib, plotly, agrégations MongoDB, Cypher | MongoDB + Neo4j | `figures/` |
| 4 · Machine learning | [`04_machine_learning.ipynb`](notebooks/04_machine_learning.ipynb) [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/modisto680/Football_Big-Data/blob/main/notebooks/04_machine_learning.ipynb) | scikit-learn | MongoDB | MongoDB + Neo4j (profils, prévisions) |

### Infrastructure cloud et nombre de nœuds

| Service | Offre | Nœuds |
|---|---|---|
| **MongoDB Atlas** | Cluster M0 (gratuit) | **3 nœuds** (replica set : 1 primaire + 2 secondaires), affichés à la fin du notebook 1 |
| **Neo4j Aura** | AuraDB Free | **1 serveur** |
| **Google Colab** | Gratuit | 1 machine virtuelle (Spark en mode `local[*]`) |

Contenu du **graphe Neo4j** après chargement :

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
| `raw_standard`, `raw_shooting`, `raw_passing`, `raw_defense`, `raw_possession` | Données brutes, 1 document = 1 ligne source + métadonnées (`_source`, `_extracted_at`) | Notebook 1 |
| `players_season` | Joueur × club × saison, nettoyé et enrichi (stats par 90 min, ratios) | Notebook 2 |
| `players` | 1 document par joueur avec ses saisons **imbriquées** (modèle document) | Notebook 2 |
| `clubs_season` | Club × saison | Notebook 2 |
| `league_season` | Championnat × saison (calculé avec **Spark SQL**) | Notebook 2 |
| `ml_clusters` | Centroïdes et noms des profils K-means | Notebook 4 |
| `predictions_2026` | Prévision « d'avant-saison » G+A/90 pour 2025-26 (simulation, voir section 7) | Notebook 4 |
| `ml_results`, `etl_runs` | Métriques des modèles, journal d'exécution | Notebooks 1, 2, 4 |

### Neo4j Aura

```
(:Player {id, name, born, position, profile, atypical, predicted_ga_p90_2026})
    -[:PLAYED_FOR {season, matches, minutes, goals, assists, xg}]->(:Club {name})
(:Club)-[:PLAYS_IN {season}]->(:League {name, country})
(:Player)-[:HAS_NATIONALITY]->(:Country {code})
```

Le graphe sert aux requêtes de **parcours** : flux de joueurs entre championnats, clubs qui « exportent » le plus, coéquipiers les plus fréquents d'un joueur.

## 5. Traitements (notebook 2)

- Fusion des 5 tables sur la clé *saison + identifiant FBref + club* ; suppression des doublons.
- Identifiant joueur stable extrait de l'URL FBref ; âge au format `24-260` converti en années ; poste principal (`FW,MF` → Attaquant).
- Valeurs manquantes : compteurs manquants à 0 pour les tables complètes ; défense et possession (absentes pour ~3 % des lignes) laissées à `null`.
- Indicateurs **par 90 minutes**, réussite des passes et des dribbles, buts − xG, indicateur de joueur régulier (≥ 900 min).
- Agrégats championnat × saison en **PySpark** (Spark SQL).

## 6. Visualisations (notebook 3)

| | |
|---|---|
| ![](docs/figures/01_buts_par_match.png) | ![](docs/figures/02_part_etrangers.png) |
| ![](docs/figures/03_top_buteurs_2025.png) | ![](docs/figures/07_flux_championnats.png) |
| ![](docs/figures/08_clubs_exportateurs.png) | ![](docs/figures/06_correlations.png) |

Graphique interactif plotly (buts vs xG) : [`docs/figures/04_buts_vs_xg.html`](docs/figures/04_buts_vs_xg.html).

## 7. Machine learning (notebook 4)

### Clustering : profils de joueurs (K-means + DBSCAN)

- 1 349 joueurs de champ ayant joué ≥ 900 min en 2024-25, 18 indicateurs par 90 min standardisés.
- **K-means** : k choisi par la méthode du coude et le score de silhouette (k = 4). Profils obtenus : *créateurs* (passes clés, xAG), *finisseurs* (xG, buts, tirs), *défenseurs centraux* (dégagements, interceptions), *relanceurs* (réussite et volume de passes).
- **DBSCAN** sur les 5 premières composantes de l'ACP (eps choisi par la courbe des k-distances) : 23 joueurs **atypiques** (Salah, Mbappé, Yamal, Raphinha, Olise, Dembélé…).

| | |
|---|---|
| ![](docs/figures/11_profils_kmeans.png) | ![](docs/figures/12_clusters_acp.png) |

### Régression : prédire G+A/90 la saison suivante

- 7 016 paires (saison N → N+1) de joueurs de champ ayant joué ≥ 900 min les deux saisons.
- Découpage **temporel** : apprentissage sur 2017-18 → 2021-22, test sur 2022-23 et 2023-24 (cibles 2023-24 et 2024-25).

| Modèle | MAE | RMSE | R² |
|---|---:|---:|---:|
| Référence naïve (même valeur que la saison N) | 0,119 | 0,164 | 0,53 |
| Régression linéaire | 0,098 | 0,139 | 0,66 |
| Forêt aléatoire | 0,098 | 0,141 | 0,66 |

Les deux modèles réduisent l'erreur d'environ 17 % par rapport à la référence. Les variables les plus utiles sont le **xG/90** et les **tirs cadrés/90** : la qualité des occasions prédit mieux l'avenir que les buts eux-mêmes.

**Prévision 2025-26 : une simulation.** Le jeu de données open data a été archivé à l'été 2025 : il s'arrête à la saison 2024-25 (la saison 2025-26 n'y contient que ses 3 à 5 premières journées). Le notebook 4 se place donc comme en août 2025 et produit une prévision « d'avant-saison » 2025-26. C'est un **backtest** : la qualité du modèle se mesure sur les saisons de test ci-dessus, dont le résultat est connu. Comparer ces prévisions au réel demanderait les statistiques complètes de 2025-26, absentes de la source.

| | |
|---|---|
| ![](docs/figures/15_regression_reel_vs_predit.png) | ![](docs/figures/16_importance_variables.png) |

## 8. Reproduire le projet

1. **MongoDB Atlas** : créer un cluster **M0** gratuit, un utilisateur de base de données, et autoriser l'accès réseau depuis `0.0.0.0/0` (les IP de Colab changent). Copier la chaîne de connexion `mongodb+srv://...`.
2. **Neo4j Aura** : créer une instance **AuraDB Free**, télécharger le fichier d'identifiants (URI `neo4j+s://...`, utilisateur, mot de passe).
3. **Colab** : ouvrir chaque notebook avec son badge « Open in Colab » (tableau de la section 3), puis dans **Secrets** (🔑) ajouter :

   | Nom | Valeur |
   |---|---|
   | `MONGO_URI` | `mongodb+srv://<user>:<mot_de_passe>@<cluster>.mongodb.net/` |
   | `NEO4J_URI` | `neo4j+s://<id>.databases.neo4j.io` |
   | `NEO4J_USERNAME` | `neo4j` (ou l'utilisateur fourni) |
   | `NEO4J_PASSWORD` | mot de passe Aura |

4. Exécuter les notebooks **dans l'ordre** 01 → 04 (*Exécution → Tout exécuter*). Durée totale : environ 10 minutes.

Aucun identifiant n'est écrit dans le code : tout passe par les Secrets Colab.

## 9. Captures d'écran

Captures prises lors de l'exécution des notebooks dans Google Colab.

### Notebook 01 : extraction et chargement

**Cluster MongoDB Atlas : replica set de 3 nœuds**

![Replica set Atlas (3 nœuds)](docs/captures/01_atlas_replica.png)

**Collections MongoDB après chargement (13 collections)**

![Collections MongoDB](docs/captures/01_collections_mongodb.png)

**Interface MongoDB Atlas (Data Explorer) : base `Football` et ses collections**

![Collections dans Atlas](docs/captures/01_atlas_collections.png)

**Interface MongoDB Atlas (Monitoring) : les 3 nœuds du cluster**

![Nœuds Atlas](docs/captures/01_atlas_noeuds_monitoring.png)

### Notebook 02 : Neo4j Aura, graphe chargé

**Connexion à Neo4j Aura**

![Connexion Neo4j](docs/captures/02_neo4j_connexion.png)

**Nœuds et relations du graphe (7 490 nœuds, 30 394 relations)**

![Nœuds et relations Neo4j](docs/captures/02_neo4j_noeuds_relations.png)

**Interface Neo4j Aura : graphe joueurs → club → ligue**

![Graphe Neo4j](docs/captures/02_neo4j_graphe.png)

**Interface Neo4j Aura : clubs reliés à leur ligue (PLAYS_IN)**

![Clubs et ligues Neo4j](docs/captures/02_neo4j_clubs_ligues.png)

**Interface Neo4j Aura : nombre total de nœuds (7 490)**

![Nombre de nœuds Neo4j](docs/captures/02_neo4j_nb_noeuds.png)

### Notebook 03 : visualisation

**Top 15 buteurs 2024-25 (buts et xG)**

![Top buteurs 2024-25](docs/captures/03_top_buteurs.png)

**Buts par match, par championnat et par saison**

![Buts par match](docs/captures/03_buts_par_match.png)

### Notebook 04 : machine learning

**Profil moyen des 4 clusters K-means**

![Profils K-means](docs/captures/04_profils_kmeans.png)

**Régression : prédit vs réel (R² = 0,66)**

![Régression R²](docs/captures/04_regression_r2.png)

## 10. Limites et pistes

- Pas de données de blessures, de valeur marchande ni de qualité d'effectif : une partie de la variance de la performance reste inexpliquée.
- Les données s'arrêtent en 2024-25 : brancher une source à jour (API football-data.org, par exemple) permettrait de confronter les prévisions 2025-26 au réel et de prédire la saison 2026-27 en cours.
- Le pipeline est en batch ; une *speed layer* pourrait ingérer les matchs en cours via une API temps réel.
- Les profils K-means dépendent du choix des variables ; une ACP plus poussée ou des modèles de mélange (GMM) pourraient affiner la segmentation.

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

*Source des données : FBref via worldfootballR_data (usage pédagogique).*
