"""
Les sept algorithmes du TP4.

Non supervisés (ils n'utilisent PAS la colonne classe) :
    K-Means, K-Medoids, AGNES, DIANA, DBSCAN
Supervisés (ils apprennent à partir de la colonne classe) :
    KNN (k plus proches voisins), GaussianNB (Bayes naïf gaussien)

K-Medoids et DIANA n'existent pas dans scikit-learn : ils sont codés ici.
Chaque fonction mesure son propre temps d'exécution (apprentissage seul,
sans le calcul des métriques).
"""

import heapq
import time

import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import DBSCAN, KMeans
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

NON_SUPERVISES = ["K-Means", "K-Medoids", "AGNES", "DIANA", "DBSCAN"]
SUPERVISES = ["KNN", "GaussianNB"]
TOUS = NON_SUPERVISES + SUPERVISES


def matrice_distances(X, metrique="euclidean"):
    """Matrice n x n des distances entre tous les points."""
    return squareform(pdist(X, metric=metrique))


# ---------------------------------------------------------------------------
# K-Means
# ---------------------------------------------------------------------------

def lancer_kmeans(X, k, init="k-means++", n_init=10, max_iter=300, graine=0):
    debut = time.perf_counter()
    modele = KMeans(n_clusters=k, init=init, n_init=n_init, max_iter=max_iter,
                    random_state=graine).fit(X)
    temps = time.perf_counter() - debut
    return {"labels": modele.labels_, "centres": modele.cluster_centers_,
            "nom_centres": "centroïdes", "temps": temps,
            "iterations": int(modele.n_iter_)}


# ---------------------------------------------------------------------------
# K-Medoids (méthode « alternée », proche de PAM)
# ---------------------------------------------------------------------------

def _init_kmedoids_pp(D, k, rng):
    """Initialisation k-medoids++ : chaque nouveau médoïde est tiré au hasard,
    avec plus de chances pour les points éloignés des médoïdes déjà choisis."""
    n = len(D)
    medoides = [int(rng.integers(n))]
    for _ in range(1, k):
        d_min = D[:, medoides].min(axis=1) ** 2
        if d_min.sum() == 0:
            candidats = np.setdiff1d(np.arange(n), medoides)
            medoides.append(int(rng.choice(candidats)))
        else:
            medoides.append(int(rng.choice(n, p=d_min / d_min.sum())))
    return np.array(medoides)


def kmedoids(D, k, init="k-medoids++", max_iter=300, n_init=5, graine=0):
    """K-Medoids sur une matrice de distances D.
    1. on choisit k médoïdes (de vrais points du jeu) ;
    2. chaque point rejoint le médoïde le plus proche ;
    3. dans chaque cluster, le nouveau médoïde est le point qui minimise
       la somme des distances aux autres points du cluster ;
    4. on recommence jusqu'à ce que les médoïdes ne bougent plus.
    On fait n_init essais et on garde le meilleur (plus petit coût)."""
    rng = np.random.default_rng(graine)
    n = len(D)
    meilleur = None
    for _ in range(n_init):
        if init == "k-medoids++":
            med = _init_kmedoids_pp(D, k, rng)
        else:
            med = rng.choice(n, size=k, replace=False)
        iterations = 0
        for iterations in range(1, max_iter + 1):
            labels = np.argmin(D[:, med], axis=1)
            nouveaux = med.copy()
            for c in range(k):
                membres = np.where(labels == c)[0]
                if len(membres) == 0:
                    continue
                couts = D[np.ix_(membres, membres)].sum(axis=1)
                nouveaux[c] = membres[np.argmin(couts)]
            if np.array_equal(np.sort(nouveaux), np.sort(med)):
                med = nouveaux
                break
            med = nouveaux
        labels = np.argmin(D[:, med], axis=1)
        cout = D[np.arange(n), med[labels]].sum()
        if meilleur is None or cout < meilleur[0]:
            meilleur = (cout, med.copy(), labels.copy(), iterations)
    return meilleur  # (coût, indices des médoïdes, labels, itérations)


def lancer_kmedoids(X, k, init="k-medoids++", metrique="euclidean", max_iter=300,
                    n_init=5, graine=0):
    debut = time.perf_counter()
    D = matrice_distances(X, metrique)
    cout, med, labels, iterations = kmedoids(D, k, init, max_iter, n_init, graine)
    temps = time.perf_counter() - debut
    return {"labels": labels, "centres": X[med], "indices_medoides": med,
            "nom_centres": "médoïdes", "temps": temps, "iterations": int(iterations)}


# ---------------------------------------------------------------------------
# AGNES (hiérarchique ascendante)
# ---------------------------------------------------------------------------

def lancer_agnes(X, k, liaison="ward"):
    """On part de n clusters d'un point et on fusionne à chaque étape
    les deux clusters les plus proches, selon le type de liaison :
    simple (single), complète (complete), moyenne (average) ou Ward."""
    debut = time.perf_counter()
    Z = linkage(X, method=liaison, metric="euclidean")
    labels = cut_tree(Z, n_clusters=k).ravel()
    temps = time.perf_counter() - debut
    return {"labels": labels, "centres": None, "nom_centres": None, "temps": temps, "Z": Z}


# ---------------------------------------------------------------------------
# DIANA (hiérarchique descendante)
# ---------------------------------------------------------------------------

def _scinder(M):
    """Coupe un cluster en deux (méthode de Kaufman et Rousseeuw).
    M : distances entre les points du cluster.
    - Le point le plus « isolé » (distance moyenne aux autres la plus grande)
      lance un groupe dissident.
    - Tant qu'un point est, en moyenne, plus proche du groupe dissident que
      du reste, on le fait passer dans le groupe dissident.
    Renvoie un masque : True = groupe dissident."""
    m = len(M)
    dissident = np.zeros(m, dtype=bool)
    depart = int(np.argmax(M.sum(axis=1)))
    dissident[depart] = True
    somme_d = M[:, depart].copy()           # somme des distances au groupe dissident
    somme_r = M.sum(axis=1) - M[:, depart]  # somme des distances au reste
    while True:
        n_d = dissident.sum()
        n_r = m - n_d
        if n_r <= 1:
            break
        ecart = somme_r / (n_r - 1) - somme_d / n_d
        ecart[dissident] = -np.inf
        j = int(np.argmax(ecart))
        if ecart[j] <= 0:
            break
        dissident[j] = True
        somme_d += M[:, j]
        somme_r -= M[:, j]
    return dissident


def diana_hierarchie(D):
    """Construit toute la hiérarchie DIANA.
    À chaque étape, on coupe le cluster de plus grand diamètre
    (plus grande distance entre deux de ses points).
    Renvoie la liste des coupes, dans l'ordre, et la matrice de liaison Z
    (même format que scipy) pour dessiner le dendrogramme."""
    n = len(D)
    compteur = 0
    tas = [(-D.max(), compteur, np.arange(n), 0)]  # (-diamètre, id, points, profondeur)
    coupes = []
    while tas:
        moins_diam, id_noeud, points, prof = heapq.heappop(tas)
        M = D[np.ix_(points, points)]
        masque = _scinder(M)
        enfants = []
        for groupe in (points[~masque], points[masque]):
            if len(groupe) == 1:
                enfants.append(("feuille", int(groupe[0])))
            else:
                compteur += 1
                diam = D[np.ix_(groupe, groupe)].max()
                heapq.heappush(tas, (-diam, compteur, groupe, prof + 1))
                enfants.append(("noeud", compteur))
        coupes.append({"id": id_noeud, "hauteur": -moins_diam, "profondeur": prof,
                       "dissident": points[masque], "enfants": enfants, "taille": len(points)})

    # Matrice de liaison : les fusions vont du bas vers le haut,
    # donc on trie les coupes par hauteur croissante (les plus profondes d'abord).
    ordre = sorted(coupes, key=lambda c: (c["hauteur"], -c["profondeur"]))
    numero = {}
    Z = np.zeros((n - 1, 4))
    for i, c in enumerate(ordre):
        ids = [e[1] if e[0] == "feuille" else numero[e[1]] for e in c["enfants"]]
        Z[i] = [ids[0], ids[1], c["hauteur"], c["taille"]]
        numero[c["id"]] = n + i
    return coupes, Z


def diana_labels(coupes, n, k):
    """Applique les k-1 premières coupes : on obtient k clusters."""
    labels = np.zeros(n, dtype=int)
    for i, c in enumerate(coupes[: k - 1]):
        labels[c["dissident"]] = i + 1
    return labels


def lancer_diana(X, k, metrique="euclidean"):
    debut = time.perf_counter()
    D = matrice_distances(X, metrique)
    coupes, Z = diana_hierarchie(D)
    labels = diana_labels(coupes, len(X), k)
    temps = time.perf_counter() - debut
    return {"labels": labels, "centres": None, "nom_centres": None, "temps": temps, "Z": Z}


# ---------------------------------------------------------------------------
# DBSCAN
# ---------------------------------------------------------------------------

def lancer_dbscan(X, eps=0.5, min_samples=5, metrique="euclidean"):
    """Un point est « cœur » s'il a au moins min_samples voisins à moins de eps.
    Les clusters sont les zones denses reliées entre elles ; les points isolés
    sont du bruit (label -1)."""
    debut = time.perf_counter()
    labels = DBSCAN(eps=eps, min_samples=min_samples, metric=metrique).fit_predict(X)
    temps = time.perf_counter() - debut
    return {"labels": labels, "centres": None, "nom_centres": None, "temps": temps}


def k_distances(X, min_samples):
    """Distance de chaque point à son min_samples-ième voisin, triée.
    Le « coude » de cette courbe donne une bonne valeur de eps."""
    nn = NearestNeighbors(n_neighbors=min(min_samples, len(X))).fit(X)
    dist, _ = nn.kneighbors(X)
    return np.sort(dist[:, -1])


def eps_suggere(X, min_samples):
    """Repère le « coude » de la courbe des k-distances : le point le plus
    éloigné de la droite qui relie le début et la fin de la courbe."""
    kd = k_distances(X, min_samples)
    if kd[-1] == kd[0]:
        return float(kd[0]) or 0.1
    x = np.linspace(0, 1, len(kd))
    y = (kd - kd[0]) / (kd[-1] - kd[0])
    return float(kd[int(np.argmax(x - y))])


# ---------------------------------------------------------------------------
# Courbe d'elbow
# ---------------------------------------------------------------------------

def courbe_elbow(X, k_max=10, graine=0, algos=("K-Means", "K-Medoids")):
    """Pour k = 1..k_max : inertie de K-Means et/ou coût de K-Medoids."""
    D = matrice_distances(X) if "K-Medoids" in algos else None
    lignes = []
    for k in range(1, min(k_max, len(X) - 1) + 1):
        ligne = {"k": k}
        if "K-Means" in algos:
            ligne["K-Means"] = KMeans(n_clusters=k, n_init=10, random_state=graine).fit(X).inertia_
        if "K-Medoids" in algos:
            ligne["K-Medoids"] = kmedoids(D, k, n_init=3, graine=graine)[0]
        lignes.append(ligne)
    return lignes


# ---------------------------------------------------------------------------
# Supervisés : KNN et GaussianNB
# ---------------------------------------------------------------------------

def decouper(y, part_test=0.3, graine=0):
    """Découpage apprentissage / test, stratifié (mêmes proportions de classes)."""
    idx = np.arange(len(y))
    try:
        return train_test_split(idx, test_size=part_test, random_state=graine, stratify=y)
    except ValueError:
        # Trop peu d'exemples dans une classe pour stratifier.
        return train_test_split(idx, test_size=part_test, random_state=graine)


def plis_possibles(y, n_plis):
    """On ne peut pas faire plus de plis que d'exemples dans la plus petite classe."""
    _, effectifs = np.unique(y, return_counts=True)
    return max(2, min(n_plis, int(effectifs.min())))


def lancer_supervise(modele, X, y, idx_app, idx_test, n_plis=5, graine=0):
    debut = time.perf_counter()
    modele.fit(X[idx_app], y[idx_app])
    y_pred = modele.predict(X[idx_test])
    temps = time.perf_counter() - debut

    plis = plis_possibles(y, n_plis)
    debut = time.perf_counter()
    cv = StratifiedKFold(n_splits=plis, shuffle=True, random_state=graine)
    scores = cross_val_score(modele, X, y, cv=cv, scoring="accuracy")
    temps_cv = time.perf_counter() - debut
    return {"y_pred": y_pred, "idx_app": idx_app, "idx_test": idx_test, "temps": temps,
            "cv_scores": scores, "cv_plis": plis, "temps_cv": temps_cv}


def lancer_knn(X, y, idx_app, idx_test, k=5, metrique="euclidean", poids="uniform",
               n_plis=5, graine=0):
    # k ne peut pas dépasser le nombre d'exemples d'apprentissage d'un pli.
    k_max = int(len(y) * (1 - 1 / plis_possibles(y, n_plis)))
    k = max(1, min(k, len(idx_app), k_max))
    modele = KNeighborsClassifier(n_neighbors=k, metric=metrique, weights=poids)
    res = lancer_supervise(modele, X, y, idx_app, idx_test, n_plis, graine)
    res["k_utilise"] = k
    return res


def lancer_gaussiannb(X, y, idx_app, idx_test, var_smoothing=1e-9, n_plis=5, graine=0):
    modele = GaussianNB(var_smoothing=var_smoothing)
    return lancer_supervise(modele, X, y, idx_app, idx_test, n_plis, graine)
