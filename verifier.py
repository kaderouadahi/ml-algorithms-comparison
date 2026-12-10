"""
Vérification : lance les 7 algorithmes sur les 11 jeux prétraités,
sans interface, et affiche le temps et une métrique pour chacun.
    python verifier.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

import algorithmes as A
import metriques as M

DATA = Path(__file__).parent / "data"

for chemin in sorted(DATA.glob("*.csv")):
    df = pd.read_csv(chemin)
    X = df.drop(columns="classe").to_numpy(dtype=float)
    y = df["classe"].astype(str).to_numpy(dtype=str)
    k = len(np.unique(y))
    lignes = []
    for nom, r in [("K-Means", A.lancer_kmeans(X, k)), ("K-Medoids", A.lancer_kmedoids(X, k)),
                   ("AGNES", A.lancer_agnes(X, k)), ("DIANA", A.lancer_diana(X, k)),
                   ("DBSCAN", A.lancer_dbscan(X, A.eps_suggere(X, 5), 5))]:
        m = M.metriques_clustering(X, r["labels"], y, r["centres"])
        lignes.append(f"{nom} {r['temps'] * 1000:.0f} ms ARI={m['ARI']:.2f}")
    idx_app, idx_test = A.decouper(y, 0.3)
    for nom, r in [("KNN", A.lancer_knn(X, y, idx_app, idx_test)),
                   ("GaussianNB", A.lancer_gaussiannb(X, y, idx_app, idx_test))]:
        m = M.metriques_supervise(y[idx_test], r["y_pred"], r["cv_scores"])
        lignes.append(f"{nom} {r['temps'] * 1000:.0f} ms acc={m['Accuracy']:.2f}")
    print(f"{chemin.stem:20s} OK  " + " | ".join(lignes))
print("\nLes 7 algorithmes ont tourné sur les", len(list(DATA.glob('*.csv'))), "jeux.")
