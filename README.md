# TP4 Fouille de données : interface de comparaison

Interface Streamlit qui compare 7 algorithmes sur 11 jeux de données :
K-Means, K-Medoids, AGNES, DIANA, DBSCAN (clustering) et KNN, GaussianNB (classification).

## Lancer l'application (Mac)

Dans le Terminal, la première fois :

```
cd ~/Documents/"4ème année"/"DATA MINING"/TP4_INTERFACE
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Les fois suivantes :

```
cd ~/Documents/"4ème année"/"DATA MINING"/TP4_INTERFACE
source .venv/bin/activate
streamlit run app.py
```

L'application s'ouvre dans le navigateur (http://localhost:8501). `Ctrl + C` dans le Terminal pour l'arrêter.

## Contenu du dossier

| Fichier | Rôle |
|---|---|
| `app.py` | L'interface (barre de réglages à gauche, 3 onglets). |
| `.streamlit/config.toml` | Le thème : couleurs sobres, mode clair. |
| `algorithmes.py` | Les 7 algorithmes. K-Medoids et DIANA sont codés à la main. |
| `metriques.py` | Les métriques et leurs définitions. |
| `pretraitement.py` | Nettoie les fichiers de `donnees_brutes/` et écrit `data/`. Déjà lancé : à relancer seulement si on change un choix. |
| `NOTES.md` | Les choix de prétraitement, jeu par jeu, à défendre à l'oral. |
| `verifier.py` | Lance les 7 algorithmes sur les 11 jeux sans interface (`python verifier.py`). |
| `data/` | Les 11 CSV prétraités, utilisés par l'interface. |
| `donnees_brutes/` | Les 11 fichiers d'origine. |

## L'interface

- **Barre de gauche** : le jeu de données, l'algorithme à explorer et son réglage principal (k, eps…). Les autres réglages sont repliés dans « Réglages avancés ». « Affichage des nuages » règle 2D/3D, ACP ou colonnes, le filtre par classe. « Comparaison et options » choisit les algorithmes comparés et la graine.
- **Explorer** : un algorithme à la fois. Les métriques en cartes, le nuage de points, puis le graphique propre à l'algorithme : courbe d'elbow (K-Means, K-Medoids), dendrogramme (AGNES, DIANA), courbe des k-distances (DBSCAN), matrice de confusion et validation croisée (KNN, GaussianNB).
- **Comparer** : tous les algorithmes côte à côte. Tableaux des métriques (meilleure valeur en gras sur fond vert), barres par métrique, temps d'exécution, nuages de points de chaque algorithme.
- **Données** : taille du jeu, histogramme d'une colonne, répartition des classes.

Les temps sont mesurés sur un seul cœur du processeur, pour que la comparaison soit équitable.
Le premier affichage du jeu `hypothyroid` (3 709 lignes) prend une dizaine de secondes ; ensuite les résultats sont gardés en mémoire.
Le thème (couleurs) est dans `.streamlit/config.toml` : il est lu au lancement, il faut relancer l'application après l'avoir modifié.
