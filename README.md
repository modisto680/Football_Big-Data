# ⚽ Analyse et prédiction de la performance des joueurs des 5 grands championnats européens

Projet Big Data dans le cloud (M2 Data & IA). Pipeline complet en **Python sur Google Colab** :
extraction d'open data (scraping FBref + API Understat) → stockage dans **MongoDB Atlas** et **Neo4j Aura** →
nettoyage (pandas, PySpark) → visualisation → machine learning (clustering + régression).

Période couverte : **2017-18 → 2026-27** (saison en cours, mise à jour à chaque exécution).

![Schéma du workflow](docs/workflow.png)

---

## 1. Problématique

À partir des statistiques individuelles de tous les joueurs de **Premier League, La Liga, Serie A, Bundesliga et Ligue 1**,
on cherche à répondre à trois questions :

1. **Décrire** : comment évoluent les championnats (buts par match, part de joueurs étrangers, flux de joueurs entre ligues), et où en est la saison en cours ?
2. **Segmenter** : quels grands **profils de jeu** existent en 2025-26, et quels joueurs sont statistiquement hors norme ? → *K-means, DBSCAN*
3. **Prédire** : quelles seront les **buts + passes décisives par 90 minutes** de chaque joueur en **2026-27** ? → *Régression linéaire, forêt aléatoire*

## 2. Données

| Source | Accès | Contenu | Période |
|---|---|---|---|
| **[FBref](https://fbref.com)** (principale) | Scraping des pages HTML « Big 5 » (`curl_cffi`, `cloudscraper`, BeautifulSoup), 1 requête toutes les 6 à 9 s | Par joueur × club × saison : matchs, titularisations, minutes, buts, passes décisives, penaltys, tirs, tirs cadrés, cartons, fautes, centres, interceptions, tacles gagnés, temps de jeu ; nationalité, poste, âge | 2017-18 → 2026-27 |
| **[Understat](https://understat.com)** (complément) | API JSON publique `getLeagueData`, sans clé | Par joueur × saison : **xG, npxG, xA, passes clés, xGChain, xGBuildup** ; tous les matchs avec score et xG | 2017-18 → 2026-27 |

**Pourquoi deux sources ?** Le 20 janvier 2026, le fournisseur de données de FBref a résilié son contrat : FBref ne publie plus
les statistiques avancées (xG, passes progressives, actions défensives, possession). Il garde les statistiques de base, qui restent
la source principale du projet. Understat fournit les xG.

**Rapprochement des deux sources :** sans identifiant commun, les joueurs sont appariés par **nom normalisé + saison**, en écartant
les homonymes et en vérifiant que minutes et buts concordent, puis par nom de famille pour les cas restants. Le taux d'appariement
est affiché dans le notebook 2 (environ 95 % des joueurs lors de nos tests).

## 3. Architecture et outils

| Étape | Notebook Colab | Outils | Lit | Écrit |
|---|---|---|---|---|
| 1 · Extraction (batch) | [`01_extraction.ipynb`](notebooks/01_extraction.ipynb) [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/modisto680/Football_Big-Data/blob/main/notebooks/01_extraction.ipynb) | curl_cffi, cloudscraper, BeautifulSoup, requests, pandas, pymongo | FBref (HTML), Understat (JSON) | MongoDB `raw_*` |
| 2 · Traitement | [`02_traitement.ipynb`](notebooks/02_traitement.ipynb) [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/modisto680/Football_Big-Data/blob/main/notebooks/02_traitement.ipynb) | pandas, **PySpark**, pymongo, neo4j | MongoDB `raw_*` | MongoDB (données propres) + **graphe Neo4j** |
| 3 · Visualisation | [`03_visualisation.ipynb`](notebooks/03_visualisation.ipynb) [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/modisto680/Football_Big-Data/blob/main/notebooks/03_visualisation.ipynb) | matplotlib, plotly, agrégations MongoDB, Cypher | MongoDB + Neo4j | `figures/` |
| 4 · Machine learning | [`04_machine_learning.ipynb`](notebooks/04_machine_learning.ipynb) [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/modisto680/Football_Big-Data/blob/main/notebooks/04_machine_learning.ipynb) | scikit-learn | MongoDB | MongoDB + Neo4j (profils, prévisions) |

Le pipeline fonctionne en **batch** : relancer les notebooks récupère les dernières journées de la saison en cours et met à jour
les analyses, les profils et le suivi des prévisions.

### Infrastructure cloud et nombre de nœuds

| Service | Offre | Nœuds |
|---|---|---|
| **MongoDB Atlas** | Cluster M0 (gratuit) | **3 nœuds** (replica set : 1 primaire + 2 secondaires), affichés à la fin du notebook 1 |
| **Neo4j Aura** | AuraDB Free | **1 serveur** |
| **Google Colab** | Gratuit | 1 machine virtuelle (Spark en mode `local[*]`) |

Contenu du **graphe Neo4j** (ordre de grandeur ; le détail exact est affiché à la fin du notebook 2) :

| Nœuds | Nombre | Relations | Nombre |
|---|---:|---|---:|
| `Player` | ≈ 7 200 | `PLAYED_FOR` (saison, matchs, minutes, buts, passes) | ≈ 28 000 |
| `Club` | ≈ 150 | `HAS_NATIONALITY` | ≈ 7 200 |
| `Country` | ≈ 135 | `PLAYS_IN` (saison) | ≈ 1 000 |
| `League` | 5 | | |
| **Total** | **≈ 7 500 nœuds** | **Total** | **≈ 36 000 relations** |

## 4. Modèle de données

### MongoDB Atlas (base `football`)

| Collection | Grain | Créée par |
|---|---|---|
| `raw_fbref_standard`, `raw_fbref_shooting`, `raw_fbref_playing_time`, `raw_fbref_misc` | Données brutes FBref (valeurs texte d'origine) + métadonnées (`_source`, `_extracted_at`) | Notebook 1 |
| `raw_understat_players`, `raw_understat_matches` | Données brutes Understat (joueurs, matchs) | Notebook 1 |
| `players_club_season` | Joueur × club × saison (FBref nettoyé) | Notebook 2 |
| `players_season` | Joueur × saison : FBref + xG Understat + statistiques par 90 min | Notebook 2 |
| `players` | 1 document par joueur avec ses saisons **imbriquées** (modèle document) | Notebook 2 |
| `clubs_season` | Club × saison : points, rang, buts et xG pour/contre (depuis les matchs) | Notebook 2 |
| `league_season` | Championnat × saison (calculé avec **Spark SQL**) | Notebook 2 |
| `ml_clusters` | Centroïdes et noms des profils K-means | Notebook 4 |
| `predictions_2026_27` | Prévisions G+A/90 pour la saison 2026-27 | Notebook 4 |
| `ml_results`, `etl_runs` | Métriques des modèles, journal d'exécution | Notebooks 1, 2, 4 |

### Neo4j Aura

```
(:Player {id, name, born, position, profile, atypical, predicted_ga_p90_2026_27})
    -[:PLAYED_FOR {season, status, matches, minutes, goals, assists}]->(:Club {name})
(:Club)-[:PLAYS_IN {season}]->(:League {name, country})
(:Player)-[:HAS_NATIONALITY]->(:Country {code})
```

Le graphe sert aux requêtes de **parcours** : flux de joueurs entre championnats, clubs qui « exportent » le plus, coéquipiers les plus fréquents d'un joueur.

## 5. Traitements (notebook 2)

- Fusion des 4 tables FBref sur *saison + identifiant FBref + club* ; colonnes lues par leur attribut HTML `data-stat`.
- Typage (séparateurs de milliers), identifiant joueur stable, âge `24-260` → 24 ans, poste principal (`FW,MF` → Attaquant), nationalité.
- Agrégation par joueur et par saison (joueurs transférés en cours de saison).
- Rapprochement FBref ↔ Understat pour ajouter les xG.
- Indicateurs **par 90 minutes**, précision des tirs, xG par tir, buts − xG, indicateur de joueur régulier (≥ 900 min).
- Classement et xG des clubs à partir des matchs ; agrégats championnat × saison en **PySpark** (Spark SQL).

## 6. Visualisations (notebook 3)

Graphiques produits (dossier `docs/figures/`) : buts par match par championnat, part de joueurs étrangers, meilleurs buteurs 2025-26
et **saison en cours 2026-27** (buts vs xG), efficacité devant le but (plotly interactif), points vs différence de xG des clubs,
âge par poste, corrélations entre indicateurs, et, depuis Neo4j : flux de joueurs entre championnats, clubs exportateurs,
nationalités, coéquipiers d'un joueur.

## 7. Machine learning (notebook 4)

### Clustering : profils de joueurs (K-means + DBSCAN)

- Joueurs de champ ayant joué ≥ 900 min en **2025-26**, décrits par 16 indicateurs par 90 min (FBref + Understat) standardisés.
- **K-means** : k choisi par la méthode du coude et le score de silhouette. On obtient des profils comme les *finisseurs* (xG, buts, tirs),
  les *créateurs* (passes clés, xA), les *récupérateurs* (tacles, interceptions, fautes) et les *joueurs de construction* (xGBuildup).
- **DBSCAN** sur les 5 premières composantes de l'ACP (eps choisi par la courbe des k-distances) : il isole les joueurs au profil **atypique**.

### Régression : prévoir G+A/90 en 2026-27

- Paires (saison N → N+1) de 2017-18 → 2018-19 à 2024-25 → 2025-26, joueurs de champ ayant joué ≥ 900 min les deux saisons.
- Découpage **temporel** : apprentissage sur les paires jusqu'à 2022-23 → 2023-24, test sur les deux dernières saisons complètes (2024-25 et 2025-26).
- Modèles comparés à une référence naïve (« le joueur refera la même saison ») : **régression linéaire** et **forêt aléatoire** (MAE, RMSE, R²).
- Le modèle final, entraîné sur toutes les paires, prédit la saison **2026-27** à partir de 2025-26.
- **Suivi en cours de saison** : les prévisions sont comparées aux performances réelles depuis le début de 2026-27 (joueurs ≥ 450 min).
  Ce point d'étape se met à jour à chaque relance du pipeline.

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

4. Exécuter les notebooks **dans l'ordre** 01 → 04 (*Exécution → Tout exécuter*). Le notebook 01 prend environ 6 minutes (pauses obligatoires entre les requêtes FBref), les autres quelques minutes chacun.

Aucun identifiant n'est écrit dans le code : tout passe par les Secrets Colab.

### Plan B : si FBref bloque Colab (erreur HTTP 403)

Les adresses IP de Google Colab sont souvent bloquées par la protection anti-robots de FBref. Dans ce cas, on télécharge les pages FBref
**une fois depuis son propre ordinateur** avec le script [`scripts/fbref_local.py`](scripts/fbref_local.py), qui les écrit dans MongoDB.
Le notebook 01 détecte ensuite le blocage et réutilise automatiquement ces données (Understat reste téléchargé depuis Colab).

Sous Windows :

1. Installer Python depuis [python.org/downloads](https://www.python.org/downloads/) en cochant **« Add python.exe to PATH »**.
2. Télécharger le script : ouvrir [fbref_local.py](https://raw.githubusercontent.com/modisto680/Football_Big-Data/main/scripts/fbref_local.py), puis *clic droit → Enregistrer sous* dans le dossier `Téléchargements`.
3. Ouvrir **PowerShell** et lancer :

   ```powershell
   cd $HOME\Downloads
   py -m pip install pymongo curl_cffi beautifulsoup4 lxml pandas playwright
   py -m playwright install chromium
   py fbref_local.py
   ```

4. Coller l'URI MongoDB (la même que le secret `MONGO_URI`) quand le script la demande. Le script prend environ 6 minutes ; si FBref affiche
   une vérification anti-robots, une fenêtre Chrome s'ouvre et se ferme toute seule.
5. Relancer le notebook 01 dans Colab, puis les notebooks 02 à 04.

Pour mettre à jour la saison en cours plus tard, relancer `py fbref_local.py` (supprimer d'abord le dossier `fbref_cache` créé à côté du script), puis les notebooks.

## 9. Captures d'écran

| Capture | Fichier |
|---|---|
| Collections dans MongoDB Atlas (Data Explorer) | `docs/captures/atlas_collections.png` |
| Topologie du cluster Atlas (3 nœuds) | `docs/captures/atlas_noeuds.png` |
| Graphe dans Neo4j Aura (Explore / Query) | `docs/captures/neo4j_graphe.png` |
| Exécution des notebooks dans Colab | `docs/captures/colab_*.png` |

## 10. Limites et pistes

- Les xG viennent d'Understat ; les joueurs non appariés automatiquement (environ 5 %) n'en ont pas.
- FBref ne publie plus d'actions défensives détaillées depuis janvier 2026 : les profils défensifs reposent sur les tacles gagnés, interceptions et fautes.
- Pas de données de blessures, de valeur marchande ni de qualité d'effectif : une partie de la variance de la performance reste inexpliquée.
- Le pipeline est en batch ; une *speed layer* (ingestion des matchs en direct) n'était pas nécessaire pour ce projet.

## Structure du dépôt

```
├── notebooks/
│   ├── 01_extraction.ipynb
│   ├── 02_traitement.ipynb
│   ├── 03_visualisation.ipynb
│   └── 04_machine_learning.ipynb
├── scripts/
│   └── fbref_local.py        # plan B : extraction FBref depuis son ordinateur
├── docs/
│   ├── workflow.png          # schéma du workflow
│   ├── figures/              # graphiques produits par les notebooks 3 et 4
│   └── captures/             # captures d'écran Atlas, Aura, Colab
├── requirements.txt
└── README.md
```

*Sources des données : FBref (Sports Reference) et Understat, usage pédagogique.*
