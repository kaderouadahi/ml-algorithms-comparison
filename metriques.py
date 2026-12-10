"""
Calcul des métriques d'évaluation.

Clustering (non supervisé) :
  - internes (n'utilisent que les données) : silhouette, Davies-Bouldin,
    Calinski-Harabasz, inertie, somme des distances ;
  - externe (compare aux vraies classes) : ARI.
Classification (supervisé) :
  - accuracy, precision, recall, F1, matrice de confusion, validation croisée.
Toutes les distances des métriques sont euclidiennes, pour comparer les
algorithmes sur la même base.
"""

import numpy as np
from sklearn.metrics import (accuracy_score, adjusted_rand_score, calinski_harabasz_score,
                             confusion_matrix, davies_bouldin_score, f1_score,
                             precision_score, recall_score, silhouette_score)

# Explications courtes, affichées dans l'interface.
# « sens » : ↑ = plus grand est meilleur, ↓ = plus petit est meilleur.
DEFINITIONS = {
    "Silhouette": ("↑", "Entre -1 et 1. Proche de 1 : chaque point est bien dans son cluster "
                        "et loin des autres clusters."),
    "Davies-Bouldin": ("↓", "Ressemblance moyenne entre chaque cluster et son voisin le plus proche. "
                            "Plus c'est petit, mieux les clusters sont séparés."),
    "Calinski-Harabasz": ("↑", "Rapport entre la dispersion entre clusters et la dispersion "
                               "à l'intérieur des clusters."),
    "ARI": ("↑", "Adjusted Rand Index : accord entre les clusters et les vraies classes. "
                 "1 = identique, 0 = comme le hasard."),
    "Inertie": ("↓", "Somme des distances au carré entre chaque point et le centre de son cluster "
                     "(centroïde, médoïde, ou moyenne du cluster)."),
    "Somme des distances": ("↓", "Somme des distances (non élevées au carré) entre chaque point "
                                 "et le centre de son cluster. C'est ce que K-Medoids minimise."),
    "Accuracy": ("↑", "Part des exemples de test bien classés."),
    "Precision": ("↑", "Parmi les exemples prédits dans une classe, part qui y est vraiment "
                       "(moyenne sur les classes)."),
    "Recall": ("↑", "Parmi les exemples d'une classe, part retrouvée par le modèle "
                    "(moyenne sur les classes)."),
    "F1": ("↑", "Moyenne harmonique de la precision et du recall."),
    "Validation croisée": ("↑", "Accuracy moyenne sur k plis : on apprend sur k-1 plis, on teste "
                                "sur le dernier, k fois. Plus fiable qu'un seul découpage."),
    "Temps (ms)": ("↓", "Temps d'exécution de l'algorithme, en millisecondes."),
}


def centres_et_distances(X, labels, centres=None):
    """Distance euclidienne de chaque point (hors bruit) au centre de son cluster.
    Sans centre fourni, le centre d'un cluster est sa moyenne."""
    masque = labels != -1
    ids = np.unique(labels[masque])
    if centres is None:
        centres = np.array([X[labels == c].mean(axis=0) for c in ids])
        position = {c: i for i, c in enumerate(ids)}
    else:
        position = {c: c for c in ids}
    idx = np.array([position[c] for c in labels[masque]])
    distances = np.linalg.norm(X[masque] - centres[idx], axis=1)
    return distances, centres


def metriques_clustering(X, labels, y=None, centres=None, somme_distances=False):
    """Renvoie un dictionnaire de métriques.
    Pour DBSCAN, les points de bruit (label -1) sont exclus des métriques
    internes ; l'ARI est calculé sur tous les points (le bruit compte comme
    un groupe à part)."""
    labels = np.asarray(labels)
    masque = labels != -1
    n_clusters = len(np.unique(labels[masque]))
    res = {"Clusters": n_clusters, "Bruit": int((~masque).sum())}

    X_ok, l_ok = X[masque], labels[masque]
    calculable = 2 <= n_clusters < len(X_ok)
    res["Silhouette"] = silhouette_score(X_ok, l_ok) if calculable else np.nan
    res["Davies-Bouldin"] = davies_bouldin_score(X_ok, l_ok) if calculable else np.nan
    res["Calinski-Harabasz"] = calinski_harabasz_score(X_ok, l_ok) if calculable else np.nan
    res["ARI"] = adjusted_rand_score(y, labels) if y is not None else np.nan

    if n_clusters >= 1:
        d, _ = centres_et_distances(X, labels, centres)
        res["Inertie"] = float((d ** 2).sum())
        res["Somme des distances"] = float(d.sum()) if somme_distances else np.nan
    else:
        res["Inertie"] = res["Somme des distances"] = np.nan
    return res


def metriques_supervise(y_test, y_pred, cv_scores, moyenne="macro"):
    return {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, average=moyenne, zero_division=0),
        "Recall": recall_score(y_test, y_pred, average=moyenne, zero_division=0),
        "F1": f1_score(y_test, y_pred, average=moyenne, zero_division=0),
        "Validation croisée": float(np.mean(cv_scores)),
        "Écart-type VC": float(np.std(cv_scores)),
    }


def matrice_confusion(y_test, y_pred, classes):
    return confusion_matrix(y_test, y_pred, labels=classes)
