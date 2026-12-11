"""
TP4 Fouille de données : interface de comparaison d'algorithmes.

Lancement :
    streamlit run app.py

Barre de gauche : jeu de données, algorithme exploré et ses réglages.
Trois onglets :
  - Explorer : un algorithme à la fois, avec ses graphiques détaillés ;
  - Comparer : tous les algorithmes côte à côte (tableaux, barres, nuages) ;
  - Données : le jeu choisi (taille, histogramme, répartition des classes).
Chaque changement relance le calcul (les calculs déjà faits sont gardés en mémoire).
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from scipy.cluster.hierarchy import dendrogram
from threadpoolctl import threadpool_limits

import algorithmes as A
import metriques as M
from pretraitement import lire_arff

DOSSIER = Path(__file__).parent
DOSSIER_DATA = DOSSIER / "data"
IMPORT = "Importer un dataset…"

# ---------------------------------------------------------------------------
# Apparence : une palette sobre, la même dans tous les graphiques
# ---------------------------------------------------------------------------

PALETTE = ["#4E79A7", "#F28E2B", "#E15759", "#76B7B2", "#59A14F", "#EDC948", "#B07AA1",
           "#FF9DA7", "#9C755F", "#86BCB6", "#D37295", "#B6992D", "#499894", "#8CD17D", "#79706E"]
GRIS = "#C3C8CF"
BLEU = "#2F5D8A"
TEXTE = "#1F2933"
TEXTE_DOUX = "#52606D"
BORDURE = "#E3E8EF"

st.set_page_config(page_title="Interface", layout="wide",
                   initial_sidebar_state="expanded")

pio.templates["tp4"] = go.layout.Template(layout=dict(
    font=dict(family="-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif",
              color=TEXTE, size=13),
    paper_bgcolor="white", plot_bgcolor="white", colorway=PALETTE, separators=", ",
    xaxis=dict(gridcolor="#EEF1F5", zerolinecolor="#E3E8EF", linecolor="#D9DEE5"),
    yaxis=dict(gridcolor="#EEF1F5", zerolinecolor="#E3E8EF", linecolor="#D9DEE5"),
    margin=dict(l=10, r=10, t=10, b=10), hoverlabel=dict(bgcolor="white", font_color=TEXTE),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=12)),
))
pio.templates.default = "plotly_white+tp4"

st.markdown(f"""
<style>
.block-container {{padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1450px;}}
header[data-testid="stHeader"] {{background: transparent;}}
[data-testid="stSidebar"] {{border-right: 1px solid {BORDURE};}}
[data-testid="stSidebar"] .block-container {{padding-top: 1.5rem;}}
.groupe {{font-size: .72rem; font-weight: 700; color: {TEXTE_DOUX}; text-transform: uppercase;
          letter-spacing: .06em; margin: 1.1rem 0 .3rem;}}
.entete-titre {{font-size: 1.7rem; font-weight: 700; color: {TEXTE}; letter-spacing: -.01em;}}
.entete-sous {{font-size: .95rem; color: {TEXTE_DOUX}; margin: .15rem 0 .8rem;}}
.stTabs [data-baseweb="tab-list"] {{gap: .5rem; border-bottom: 1px solid {BORDURE};}}
.stTabs [data-baseweb="tab"] {{padding: .5rem 1rem;}}
.stTabs [data-baseweb="tab"] p {{font-size: 1rem; font-weight: 600;}}
.algo-titre {{font-size: 1.3rem; font-weight: 700; color: {TEXTE}; margin-top: .6rem;}}
.algo-desc {{font-size: .92rem; color: {TEXTE_DOUX}; margin-bottom: .8rem; max-width: 60rem;}}
.cartes {{display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 12px;
          margin: .3rem 0 1.4rem;}}
.carte {{background: #FFFFFF; border: 1px solid {BORDURE}; border-radius: 10px; padding: 12px 14px;}}
.carte .nom {{font-size: .74rem; font-weight: 600; color: {TEXTE_DOUX}; text-transform: uppercase;
              letter-spacing: .05em;}}
.carte .valeur {{font-size: 1.55rem; font-weight: 650; color: {TEXTE}; margin-top: 2px;}}
.carte .note {{font-size: .75rem; color: #7B8794;}}
.section {{font-size: 1.02rem; font-weight: 650; color: {TEXTE}; margin: .4rem 0 0;}}
.section-sous {{font-size: .82rem; color: {TEXTE_DOUX}; margin-bottom: .3rem;}}
.tableau-zone {{overflow-x: auto; margin-bottom: .4rem;}}
table.tableau {{border-collapse: collapse; width: 100%; font-size: .88rem; color: {TEXTE};
                background: #FFFFFF;}}
table.tableau th {{text-align: right; font-weight: 600; color: {TEXTE_DOUX}; background: #F5F7FA;
                   padding: 8px 10px; border-bottom: 1px solid {BORDURE}; white-space: nowrap;}}
table.tableau td {{text-align: right; padding: 8px 10px; border-bottom: 1px solid #EEF1F5;
                   color: {TEXTE}; white-space: nowrap;}}
table.tableau th:first-child, table.tableau td:first-child {{text-align: left; font-weight: 600;}}
table.tableau td .params {{font-weight: 400; color: #7B8794; font-size: .74rem; white-space: normal;
                          max-width: 230px; line-height: 1.25; margin-top: 2px;}}
table.tableau td.params {{text-align: left; font-size: .82rem; white-space: normal;}}
table.tableau th.params {{text-align: left;}}
table.tableau td.meilleur {{background: #E3F1E6; color: #14532D; font-weight: 700;}}
.legende {{font-size: .8rem; color: {TEXTE_DOUX}; margin: .2rem 0 1.2rem;}}
</style>
""", unsafe_allow_html=True)

DESCRIPTIONS = {
    "K-Means": "Place k centres (centroïdes), affecte chaque point au centre le plus proche, puis "
               "recalcule chaque centre comme la moyenne de son cluster, jusqu'à stabilité.",
    "K-Medoids": "Comme K-Means, mais chaque centre est un vrai point du jeu (médoïde). Plus robuste "
                 "aux valeurs extrêmes. Codé à la main.",
    "AGNES": "Hiérarchique ascendante : chaque point part seul, on fusionne pas à pas les deux "
             "clusters les plus proches. La liaison dit comment mesurer cette proximité.",
    "DIANA": "Hiérarchique descendante : tout le jeu part en un cluster, on coupe pas à pas le "
             "cluster le plus large (plus grand diamètre). Codé à la main.",
    "DBSCAN": "Regroupe les zones denses : un point avec au moins min_samples voisins à moins de eps "
              "est un point cœur. Pas besoin de donner k ; les points isolés sont du bruit.",
    "KNN": "Supervisé : une nouvelle ligne prend la classe majoritaire de ses k plus proches voisins "
           "dans le jeu d'apprentissage.",
    "GaussianNB": "Supervisé (Bayes naïf) : suppose chaque attribut gaussien et indépendant des autres "
                  "dans chaque classe, puis choisit la classe la plus probable.",
}
LIAISONS = {"ward": "Ward", "complete": "complète", "average": "moyenne", "single": "simple"}


# ---------------------------------------------------------------------------
# Petits outils
# ---------------------------------------------------------------------------

def tri_naturel(valeurs):
    """Trie des étiquettes dans l'ordre naturel : 2 avant 10, « Cluster 2 » avant « Cluster 10 »."""
    def cle(v):
        return [(0, float(m), "") if m[0].isdigit() else (1, 0, m)
                for m in re.findall(r"\d+(?:\.\d+)?|\D+", str(v))]
    return sorted(valeurs, key=cle)


def nombre(v, decimales=3):
    """Nombre à la française : virgule décimale, espace pour les milliers, « — » si absent."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    texte = f"{v:,.{decimales}f}"
    return texte.replace(",", " ").replace(".", ",")


def html(contenu):
    st.markdown(contenu, unsafe_allow_html=True)


def section(titre, sous_titre=""):
    html(f"<div class='section'>{titre}</div>"
         + (f"<div class='section-sous'>{sous_titre}</div>" if sous_titre else ""))


def cartes(elements):
    """Cartes chiffrées. elements : liste de (nom, valeur, note, aide au survol)."""
    blocs = "".join(
        f"<div class='carte' title=\"{aide_}\"><div class='nom'>{nom}</div>"
        f"<div class='valeur'>{valeur}</div><div class='note'>{note}</div></div>"
        for nom, valeur, note, aide_ in elements)
    html(f"<div class='cartes'>{blocs}</div>")


def sens(metrique):
    return "plus grand = mieux" if M.DEFINITIONS[metrique][0] == "↑" else "plus petit = mieux"


def aide(metrique):
    return M.DEFINITIONS[metrique][1].replace('"', "'")


def graphique(fig, cle, hauteur=380):
    fig.update_layout(height=hauteur)
    st.plotly_chart(fig, theme=None, key=cle, config={"displaylogo": False})


def tableau_html(table, decimales, plus_grand, plus_petit):
    """Tableau HTML lisible : texte foncé, meilleure valeur en gras sur fond vert pâle."""
    entetes = "".join(
        f"<th>{'Algorithme et réglages' if c == 'Algorithme' else c}"
        + (" ↑" if c in plus_grand else " ↓" if c in plus_petit else "") + "</th>"
        for c in ["Algorithme"] + [c for c in table.columns if c != "Paramètres"])
    meilleurs = {}
    for c in plus_grand + plus_petit:
        if c in table and table[c].notna().sum() > 1:
            meilleurs[c] = table[c].max() if c in plus_grand else table[c].min()
    lignes = ""
    for algo_, ligne in table.iterrows():
        cellules = f"<td>{algo_}<div class='params'>{ligne.get('Paramètres', '')}</div></td>"
        for c in table.columns:
            v = ligne[c]
            if c == "Paramètres":
                continue
            else:
                classe = "meilleur" if c in meilleurs and v == meilleurs[c] else ""
                cellules += f"<td class='{classe}'>{nombre(v, decimales.get(c, 3))}</td>"
        lignes += f"<tr>{cellules}</tr>"
    html(f"<div class='tableau-zone'><table class='tableau'><thead><tr>{entetes}</tr></thead>"
         f"<tbody>{lignes}</tbody></table></div>")


# ---------------------------------------------------------------------------
# Calculs (mis en cache : un calcul déjà fait n'est pas refait)
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def acp(X, n):
    """Analyse en composantes principales : projette les données sur n axes."""
    moyenne = X.mean(axis=0)
    Xc = X - moyenne
    _, s, vt = np.linalg.svd(Xc, full_matrices=False)
    variance = (s ** 2) / (s ** 2).sum()
    return Xc @ vt[:n].T, variance[:n], vt[:n], moyenne


@st.cache_resource(show_spinner=False)
def prechauffer():
    """Lance une fois chaque algorithme sur un mini-jeu, hors chronomètre. Sinon le temps
    de chargement de la bibliothèque serait compté dans le premier algorithme lancé."""
    Xp = np.random.default_rng(0).random((60, 3))
    yp = np.array(["a", "b", "c"] * 20)
    A.lancer_kmeans(Xp, 2)
    A.lancer_kmedoids(Xp, 2)
    A.lancer_agnes(Xp, 2)
    A.lancer_diana(Xp, 2)
    A.lancer_dbscan(Xp, 0.3, 3)
    ia, it = A.decouper(yp, 0.3)
    A.lancer_knn(Xp, yp, ia, it, 3)
    A.lancer_gaussiannb(Xp, yp, ia, it)
    M.metriques_clustering(Xp, np.arange(60) % 2, yp)
    return True


prechauffer()


@st.cache_data(show_spinner=False)
def calculer(algo, X, y, params, graine):
    """Lance un algorithme et calcule ses métriques.
    Tous les algorithmes tournent sur un seul cœur du processeur : les temps
    d'exécution sont ainsi comparables (et ne dépendent pas de ce que fait le
    navigateur au même moment)."""
    with threadpool_limits(limits=1):
        return _calculer(algo, X, y, params, graine)


def _calculer(algo, X, y, params, graine):
    p = params
    if algo == "K-Means":
        r = A.lancer_kmeans(X, p["k"], p["init"], p["n_init"], p["max_iter"], graine)
    elif algo == "K-Medoids":
        r = A.lancer_kmedoids(X, p["k"], p["init"], p["distance"], p["max_iter"], p["n_init"], graine)
    elif algo == "AGNES":
        r = A.lancer_agnes(X, p["k"], p["liaison"])
    elif algo == "DIANA":
        r = A.lancer_diana(X, p["k"], p["distance"])
    elif algo == "DBSCAN":
        r = A.lancer_dbscan(X, p["eps"], p["min_samples"], p["distance"])
    else:
        idx_app, idx_test = A.decouper(y, p["part_test"], graine)
        if algo == "KNN":
            r = A.lancer_knn(X, y, idx_app, idx_test, p["k"], p["distance"], p["poids"],
                             p["plis"], graine)
        else:
            r = A.lancer_gaussiannb(X, y, idx_app, idx_test, 10.0 ** p["log_var_smoothing"],
                                    p["plis"], graine)
        r["metriques"] = M.metriques_supervise(y[idx_test], r["y_pred"], r["cv_scores"],
                                               p["moyenne"])
        r["confusion"] = M.matrice_confusion(y[idx_test], r["y_pred"], tri_naturel(np.unique(y)))
        return r
    r["metriques"] = M.metriques_clustering(X, r["labels"], y, r["centres"],
                                            somme_distances=algo in ("K-Means", "K-Medoids"))
    return r


@st.cache_data(show_spinner=False)
def elbow(X, algo, graine):
    return pd.DataFrame(A.courbe_elbow(X, 10, graine, algos=(algo,)))


@st.cache_data(show_spinner=False)
def k_dist(X, min_samples):
    return A.k_distances(X, min_samples), A.eps_suggere(X, min_samples)


def texte_params(algo, p):
    """Résumé lisible des réglages, pour le tableau comparatif."""
    if algo == "K-Means":
        return f"k={p['k']}, init={p['init']}, n_init={p['n_init']}, max_iter={p['max_iter']}"
    if algo == "K-Medoids":
        return f"k={p['k']}, init={p['init']}, distance={p['distance']}, n_init={p['n_init']}"
    if algo == "AGNES":
        return f"k={p['k']}, liaison={LIAISONS[p['liaison']]}"
    if algo == "DIANA":
        return f"k={p['k']}, distance={p['distance']}"
    if algo == "DBSCAN":
        return f"eps={nombre(p['eps'], 2)}, min_samples={p['min_samples']}, distance={p['distance']}"
    if algo == "KNN":
        return f"k={p['k']}, distance={p['distance']}, poids={p['poids']}"
    return f"var_smoothing=1e{p['log_var_smoothing']}"


# ---------------------------------------------------------------------------
# Données
# ---------------------------------------------------------------------------

ss = st.session_state
jeux = sorted(p.stem for p in DOSSIER_DATA.glob("*.csv"))
if "jeu" not in ss:
    ss["jeu"] = "iris" if "iris" in jeux else jeux[0]

with st.sidebar:
    choix_jeu = st.selectbox("Jeu de données", jeux + [IMPORT], key="jeu")
    col_classe = "classe"
    if choix_jeu == IMPORT:
        fichier = st.file_uploader("Fichier CSV, TXT ou ARFF déjà prétraité", type=["csv", "txt", "arff"])
        if fichier is None:
            html("<div class='entete-titre'>Interface</div>")
            st.info("Importe un fichier CSV, TXT ou ARFF dans la barre de gauche. Il doit être déjà prétraité : "
                    "colonnes numériques, sans valeurs manquantes.")
            st.stop()
        nom_jeu = Path(fichier.name).stem
        if fichier.name.lower().endswith(".arff"):
            df = lire_arff(fichier)
        else:
            df = pd.read_csv(fichier, sep=None, engine="python")
        options = ["(aucune)"] + list(df.columns)
        defaut = options.index("classe") if "classe" in df.columns else len(options) - 1
        col_classe = st.selectbox("Colonne de classe", options, index=defaut)
        if col_classe == "(aucune)":
            col_classe = None
    else:
        nom_jeu = choix_jeu
        df = pd.read_csv(DOSSIER_DATA / f"{nom_jeu}.csv")

attributs = [c for c in df.columns if c != col_classe]
non_numeriques = [c for c in attributs if not pd.api.types.is_numeric_dtype(df[c])]
if non_numeriques:
    st.sidebar.warning("Colonnes non numériques ignorées : " + ", ".join(non_numeriques))
    attributs = [c for c in attributs if c not in non_numeriques]
lignes_ok = df[attributs].notna().all(axis=1)
if not lignes_ok.all():
    st.sidebar.warning(f"{(~lignes_ok).sum()} ligne(s) avec des valeurs manquantes ignorées.")
    df = df[lignes_ok].reset_index(drop=True)

X = df[attributs].to_numpy(dtype=float)
y = df[col_classe].astype(str).to_numpy(dtype=str) if col_classe else None
classes = tri_naturel(np.unique(y)) if y is not None else []
n_classes = len(classes)
k_defaut = int(np.clip(n_classes if n_classes >= 2 else 3, 2, 10))
k_max = int(min(15, len(X) - 1))
disponibles = A.TOUS if y is not None else A.NON_SUPERVISES
COULEUR_CLASSE = {c: PALETTE[i % len(PALETTE)] for i, c in enumerate(classes)}

# ---------------------------------------------------------------------------
# Réglages : valeurs par défaut, gardées en mémoire même quand leur curseur
# n'est pas affiché (seuls les réglages de l'algorithme exploré sont visibles)
# ---------------------------------------------------------------------------

signature = (nom_jeu, X.shape, col_classe)
if ss.get("_signature") != signature:
    # Nouveau jeu : les réglages qui dépendent du jeu reviennent à leur valeur par défaut.
    for cle in ["km_k", "kmed_k", "ag_k", "di_k", "db_eps", "filtre", "axes", "histo"]:
        ss.pop(cle, None)
    ss["_signature"] = signature

DEFAUTS = {
    "algo": disponibles[0], "graine": 0,
    **{f"cmp_{a}": True for a in A.TOUS},  # cases « algorithmes comparés », toutes cochées
    "km_k": k_defaut, "km_init": "k-means++", "km_ninit": 10, "km_iter": 300,
    "kmed_k": k_defaut, "kmed_init": "k-medoids++", "kmed_dist": "euclidean", "kmed_ninit": 5,
    "kmed_iter": 300,
    "ag_k": k_defaut, "ag_liaison": "ward",
    "di_k": k_defaut, "di_dist": "euclidean",
    "db_min": 5, "db_dist": "euclidean",
    "sup_test": 0.2, "sup_plis": 5, "sup_moy": "macro",
    "knn_k": 5, "knn_dist": "euclidean", "knn_poids": "uniform", "nb_vs": -9,
    "dim": "2D", "proj": "ACP", "centres": True, "filtre": list(classes),
}
for cle, valeur in DEFAUTS.items():
    if cle not in ss:
        ss[cle] = valeur
if "db_eps" not in ss:
    ss["db_eps"] = round(float(k_dist(X, ss["db_min"])[1]), 2)
for cle in list(DEFAUTS) + ["db_eps"]:
    ss[cle] = ss[cle]  # empêche Streamlit d'oublier un réglage dont le curseur est masqué


def curseur(label, cle, mini, maxi, pas=None, aide_=None):
    ss[cle] = min(max(ss[cle], mini), maxi)
    return st.slider(label, mini, maxi, step=pas, key=cle, help=aide_)


def liste(label, cle, options, fmt=None, aide_=None):
    if ss[cle] not in options:
        ss[cle] = options[0]
    return st.selectbox(label, options, key=cle, format_func=fmt or str, help=aide_)


def boutons(label, cle, options, fmt=None, aide_=None):
    if ss[cle] not in options:
        ss[cle] = options[0]
    return st.radio(label, options, key=cle, horizontal=True, format_func=fmt or str, help=aide_)


def utiliser_eps(valeur):
    ss["db_eps"] = valeur


with st.sidebar:
    html("<div class='groupe'>Algorithme</div>")
    if ss["algo"] not in disponibles:
        ss["algo"] = disponibles[0]
    algo = st.radio("Algorithme à explorer", list(disponibles), key="algo",
                    format_func=lambda a: f"{a}  ·  {'classification' if a in A.SUPERVISES else 'clustering'}")

    # Réglages principaux, toujours visibles
    if algo == "K-Means":
        curseur("Nombre de clusters k", "km_k", 1, k_max)
    elif algo == "K-Medoids":
        curseur("Nombre de clusters k", "kmed_k", 1, k_max)
    elif algo == "AGNES":
        curseur("Nombre de clusters", "ag_k", 1, k_max)
        liste("Liaison", "ag_liaison", list(LIAISONS), fmt=LIAISONS.get)
    elif algo == "DIANA":
        curseur("Nombre de clusters", "di_k", 1, k_max)
    elif algo == "DBSCAN":
        _, eps_conseil = k_dist(X, ss["db_min"])
        eps_max = float(np.ceil(max(np.sqrt(X.shape[1]), 3 * eps_conseil) * 100) / 100)
        curseur("eps (rayon du voisinage)", "db_eps", 0.01, eps_max, pas=0.01)
        curseur("min_samples", "db_min", 2, 30)
        st.button(f"Utiliser l'eps conseillé ({nombre(eps_conseil, 2)})", on_click=utiliser_eps,
                  args=(round(float(eps_conseil), 2),),
                  help="Valeur au coude de la courbe des k-distances.")
    elif algo == "KNN":
        curseur("Nombre de voisins k", "knn_k", 1, 30)

    # Réglages avancés, repliés
    with st.expander("Réglages avancés"):
        if algo == "K-Means":
            liste("Initialisation", "km_init", ["k-means++", "random"])
            curseur("Nombre d'essais (n_init)", "km_ninit", 1, 20)
            curseur("Itérations max", "km_iter", 10, 500, pas=10)
        elif algo == "K-Medoids":
            liste("Initialisation", "kmed_init", ["k-medoids++", "aléatoire"])
            liste("Distance", "kmed_dist", ["euclidean", "manhattan"])
            curseur("Nombre d'essais (n_init)", "kmed_ninit", 1, 10)
            curseur("Itérations max", "kmed_iter", 10, 500, pas=10)
        elif algo == "AGNES":
            st.caption("Distance euclidienne (imposée par la liaison de Ward).")
        elif algo == "DIANA":
            liste("Distance", "di_dist", ["euclidean", "manhattan"])
        elif algo == "DBSCAN":
            liste("Distance", "db_dist", ["euclidean", "manhattan"])
        else:
            if algo == "KNN":
                liste("Distance", "knn_dist", ["euclidean", "manhattan", "chebyshev"])
                liste("Poids des voisins", "knn_poids", ["uniform", "distance"])
            else:
                curseur("Lissage var_smoothing (puissance de 10)", "nb_vs", -12, 0,
                        aide_="Ajoute une petite variance à chaque attribut. "
                              "Utile quand un attribut est constant dans une classe.")
            st.caption("Évaluation commune à KNN et GaussianNB (même découpage) :")
            curseur("Part de test", "sup_test", 0.1, 0.5, pas=0.05)
            curseur("Plis de validation croisée", "sup_plis", 2, 10)
            boutons("Moyenne des classes", "sup_moy", ["macro", "weighted"],
                    aide_="macro : chaque classe compte pareil. weighted : pondérée par sa taille.")

    html("<div class='groupe'>Affichage et options</div>")
    with st.expander("Affichage des nuages"):
        boutons("Dimension", "dim", ["2D", "3D"] if X.shape[1] >= 3 else ["2D"])
        boutons("Axes", "proj", ["ACP", "Colonnes au choix"],
                aide_="ACP : les axes qui résument le mieux toutes les colonnes.")
        n_dim = 3 if ss["dim"] == "3D" else 2
        if ss["proj"] == "Colonnes au choix":
            if "axes" not in ss or len(ss["axes"]) != n_dim or not set(ss["axes"]) <= set(attributs):
                ss["axes"] = attributs[:n_dim]
            st.multiselect(f"Choisis {n_dim} colonnes", attributs, key="axes", max_selections=n_dim)
            if len(ss["axes"]) < 2:
                st.warning("Choisis au moins 2 colonnes.")
        st.checkbox("Afficher centroïdes et médoïdes", key="centres")
        if y is not None:
            ss["filtre"] = [c for c in ss["filtre"] if c in classes]
            st.multiselect("Filtrer : classes réelles affichées", classes, key="filtre")
    with st.expander("Comparaison et options"):
        st.caption("Algorithmes comparés")
        for a in disponibles:
            st.checkbox(a, key=f"cmp_{a}")
        st.number_input("Graine aléatoire", 0, 9999, key="graine",
                        help="Même graine = mêmes résultats à chaque lancement.")

graine = int(ss["graine"])
commun = {"part_test": ss["sup_test"], "plis": ss["sup_plis"], "moyenne": ss["sup_moy"]}
params = {
    "K-Means": {"k": ss["km_k"], "init": ss["km_init"], "n_init": ss["km_ninit"], "max_iter": ss["km_iter"]},
    "K-Medoids": {"k": ss["kmed_k"], "init": ss["kmed_init"], "distance": ss["kmed_dist"],
                  "n_init": ss["kmed_ninit"], "max_iter": ss["kmed_iter"]},
    "AGNES": {"k": ss["ag_k"], "liaison": ss["ag_liaison"]},
    "DIANA": {"k": ss["di_k"], "distance": ss["di_dist"]},
    "DBSCAN": {"eps": float(ss["db_eps"]), "min_samples": ss["db_min"], "distance": ss["db_dist"]},
    "KNN": {**commun, "k": ss["knn_k"], "distance": ss["knn_dist"], "poids": ss["knn_poids"]},
    "GaussianNB": {**commun, "log_var_smoothing": ss["nb_vs"]},
}

# ---------------------------------------------------------------------------
# Projection pour les nuages de points
# ---------------------------------------------------------------------------

n_dim = 3 if ss["dim"] == "3D" else 2
if ss["proj"] == "ACP":
    coords, variance, composantes, moyenne = acp(X, n_dim)
    noms_axes = [f"CP{i + 1} ({nombre(v * 100, 0)} %)" for i, v in enumerate(variance)]

    def projeter(points):
        return (points - moyenne) @ composantes.T
else:
    axes = ss["axes"] if len(ss["axes"]) >= 2 else attributs[:n_dim]
    idx_axes = [attributs.index(a) for a in axes]
    n_dim = len(idx_axes)
    coords = X[:, idx_axes]
    noms_axes = list(axes)

    def projeter(points):
        return points[:, idx_axes]

masque_filtre = np.isin(y, ss["filtre"]) if y is not None else np.ones(len(X), bool)


def etiquettes_clusters(labels):
    return np.array(["Bruit" if l == -1 else f"Cluster {l + 1}" for l in labels])


def couleurs_clusters(etiquettes):
    """Cluster 1 a toujours la même couleur, quel que soit l'algorithme."""
    noms = tri_naturel(set(etiquettes) - {"Bruit"})
    carte = {n: PALETTE[(int(n.split()[-1]) - 1) % len(PALETTE)] for n in noms}
    carte["Bruit"] = GRIS
    return carte


def nuage(groupes, carte_couleurs, centres=None, nom_centres="centres", symboles=None,
          masque=None, legende=True):
    """Nuage de points 2D ou 3D, coloré par groupe (cluster ou classe)."""
    m = masque_filtre if masque is None else masque_filtre & masque
    d = pd.DataFrame(coords[m], columns=noms_axes)
    d["groupe"] = np.asarray(groupes)[m]
    ordre = tri_naturel(pd.unique(d["groupe"]))
    if "Bruit" in ordre:
        ordre = [o for o in ordre if o != "Bruit"] + ["Bruit"]
    options = dict(color="groupe", category_orders={"groupe": ordre},
                   color_discrete_map=carte_couleurs, opacity=0.85)
    if symboles is not None:
        d["résultat"] = np.asarray(symboles)[m]
        options.update(symbol="résultat", symbol_map={"bien classé": "circle", "erreur": "x"})
    if n_dim == 3:
        fig = px.scatter_3d(d, x=noms_axes[0], y=noms_axes[1], z=noms_axes[2], **options)
        fig.update_traces(marker=dict(size=3.5, line=dict(width=0)))
    else:
        fig = px.scatter(d, x=noms_axes[0], y=noms_axes[1], **options)
        fig.update_traces(marker=dict(size=7, line=dict(width=0.5, color="white")))
    if centres is not None and ss["centres"]:
        c = projeter(centres)
        if n_dim == 3:
            fig.add_trace(go.Scatter3d(x=c[:, 0], y=c[:, 1], z=c[:, 2], mode="markers", name=nom_centres,
                                       marker=dict(symbol="diamond", size=7, color=TEXTE)))
        else:
            fig.add_trace(go.Scatter(x=c[:, 0], y=c[:, 1], mode="markers", name=nom_centres,
                                     marker=dict(symbol="x-thin", size=15, color=TEXTE,
                                                 line=dict(width=3, color=TEXTE))))
    fig.update_layout(legend_title_text="", showlegend=legende,
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0))
    return fig


# ---------------------------------------------------------------------------
# En-tête et onglets
# ---------------------------------------------------------------------------

html(f"<div class='entete-titre'>Interface</div>"
     f"<div class='entete-sous'>Jeu <b>{nom_jeu}</b> · {len(X)} lignes · {X.shape[1]} attributs · "
     + (f"{n_classes} classes" if y is not None else "pas de colonne classe") + "</div>")

onglet_explorer, onglet_comparer, onglet_donnees = st.tabs(["Explorer", "Comparer", "Données"])

# --- Explorer : un algorithme à la fois -----------------------------------
with onglet_explorer:
    with st.spinner("Calcul en cours..."):
        r = calculer(algo, X, y, params[algo], graine)
    m = r["metriques"]
    html(f"<div class='algo-titre'>{algo}</div><div class='algo-desc'>{DESCRIPTIONS[algo]}</div>")

    if algo in A.NON_SUPERVISES:
        note_clusters = f"dont {m['Bruit']} points de bruit" if algo == "DBSCAN" else "trouvés"
        elements = [("Clusters", m["Clusters"], note_clusters, "Nombre de clusters obtenus."),
                    ("Silhouette", nombre(m["Silhouette"]), sens("Silhouette"), aide("Silhouette")),
                    ("Davies-Bouldin", nombre(m["Davies-Bouldin"]), sens("Davies-Bouldin"),
                     aide("Davies-Bouldin")),
                    ("Calinski-Harabasz", nombre(m["Calinski-Harabasz"], 1), sens("Calinski-Harabasz"),
                     aide("Calinski-Harabasz")),
                    ("ARI", nombre(m["ARI"]), "accord avec les vraies classes", aide("ARI")),
                    ("Inertie", nombre(m["Inertie"], 1), sens("Inertie"), aide("Inertie"))]
        if algo in ("K-Means", "K-Medoids"):
            elements.append(("Somme des distances", nombre(m["Somme des distances"], 1),
                             sens("Somme des distances"), aide("Somme des distances")))
        elements.append(("Temps", f"{nombre(r['temps'] * 1000, 1)} ms", "exécution", aide("Temps (ms)")))
        cartes(elements)
        if algo == "DBSCAN" and m["Bruit"]:
            html("<div class='legende'>Silhouette, Davies-Bouldin, Calinski-Harabasz et inertie sont "
                 "calculés sans les points de bruit.</div>")

        etiquettes = etiquettes_clusters(r["labels"])
        carte_c = couleurs_clusters(etiquettes)
        gauche, droite = st.columns(2, gap="large")
        with gauche:
            section("Clusters trouvés", "Projection ACP" if ss["proj"] == "ACP" else "Colonnes choisies")
            graphique(nuage(etiquettes, carte_c, r["centres"], r["nom_centres"] or "centres"),
                      "exp_nuage", 430)
        with droite:
            if algo in ("K-Means", "K-Medoids"):
                k_choisi = params[algo]["k"]
                section("Courbe d'elbow", "Le bon k est au coude : au-delà, ajouter un cluster "
                                          "ne fait presque plus baisser le coût.")
                courbe = elbow(X, algo, graine)
                fig = go.Figure(go.Scatter(x=courbe["k"], y=courbe[algo], mode="lines+markers",
                                           line=dict(color=BLEU, width=2), marker=dict(size=7),
                                           name="coût"))
                choisi = courbe[courbe["k"] == k_choisi]
                fig.add_trace(go.Scatter(x=choisi["k"], y=choisi[algo], mode="markers",
                                         marker=dict(size=14, color=PALETTE[1]),
                                         name=f"k choisi = {k_choisi}"))
                fig.update_layout(xaxis=dict(title="k", dtick=1),
                                  yaxis_title="Inertie" if algo == "K-Means" else "Somme des distances",
                                  legend=dict(orientation="h", y=1.02, x=0))
                graphique(fig, "exp_elbow", 430)
            elif algo in ("AGNES", "DIANA"):
                Z, k = r["Z"], params[algo]["k"]
                section("Dendrogramme", "La ligne pointillée coupe l'arbre en k clusters. "
                                        "Entre parenthèses : nombre de points d'une branche regroupée.")
                hauteurs = np.sort(Z[:, 2])
                seuil = (hauteurs[-k] + hauteurs[-k + 1]) / 2 if 2 <= k <= len(hauteurs) else None
                # Chaque branche prend la couleur de son cluster (la même que dans le nuage) ;
                # une branche qui mélange plusieurs clusters reste grise.
                n_pts = len(r["labels"])
                groupe = list(r["labels"]) + [None] * (n_pts - 1)
                for i, (g1, g2, _, _) in enumerate(Z):
                    g1, g2 = groupe[int(g1)], groupe[int(g2)]
                    groupe[n_pts + i] = g1 if g1 == g2 else -1
                d = dendrogram(Z, truncate_mode="lastp", p=30, no_plot=True,
                               link_color_func=lambda noeud: GRIS if groupe[noeud] in (None, -1)
                               else PALETTE[groupe[noeud] % len(PALETTE)])
                fig = go.Figure()
                for xs, ys, c in zip(d["icoord"], d["dcoord"], d["color_list"]):
                    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", hoverinfo="y", showlegend=False,
                                             line=dict(color=c, width=1.6)))
                if seuil is not None:
                    fig.add_hline(y=seuil, line_dash="dot", line_color=TEXTE_DOUX,
                                  annotation_text=f"coupe : {k} clusters",
                                  annotation_font_color=TEXTE_DOUX)
                fig.update_layout(xaxis=dict(tickvals=[5 + 10 * i for i in range(len(d["ivl"]))],
                                             ticktext=d["ivl"], tickangle=-90, showgrid=False),
                                  yaxis_title="Distance de fusion" if algo == "AGNES"
                                  else "Diamètre du cluster coupé")
                graphique(fig, "exp_dendro", 430)
            else:  # DBSCAN
                section("Courbe des k-distances", "Distance de chaque point à son min_samples-ième "
                                                  "voisin. Le coude donne un bon eps.")
                kd, conseil = k_dist(X, params["DBSCAN"]["min_samples"])
                fig = go.Figure(go.Scatter(y=kd, mode="lines", line=dict(color=BLEU, width=2),
                                           name="k-distance"))
                fig.add_hline(y=params["DBSCAN"]["eps"], line_dash="dash", line_color=PALETTE[1],
                              annotation_text=f"eps choisi = {nombre(params['DBSCAN']['eps'], 2)}",
                              annotation_position="top left")
                fig.add_hline(y=conseil, line_dash="dot", line_color=TEXTE_DOUX,
                              annotation_text=f"coude = {nombre(conseil, 2)}",
                              annotation_position="bottom right")
                fig.update_layout(xaxis_title="Points triés", showlegend=False,
                                  yaxis_title=f"Distance au {params['DBSCAN']['min_samples']}e voisin")
                graphique(fig, "exp_kdist", 430)

        gauche, droite = st.columns(2, gap="large")
        with gauche:
            section("Taille des clusters", "Nombre de points dans chaque cluster.")
            noms, effectifs = np.unique(etiquettes, return_counts=True)
            d = pd.DataFrame({"Cluster": noms, "Points": effectifs})
            d = d.set_index("Cluster").loc[tri_naturel(noms)].reset_index()
            fig = px.bar(d, x="Cluster", y="Points", color="Cluster", color_discrete_map=carte_c,
                         text_auto=True)
            fig.update_layout(showlegend=False, xaxis_title="")
            graphique(fig, "exp_tailles", 340)
        with droite:
            if y is not None:
                section("Vraies classes", "Pour comparer à l'œil avec les clusters trouvés.")
                graphique(nuage(y, COULEUR_CLASSE), "exp_vraies", 340)

    else:  # KNN ou GaussianNB
        moy = params[algo]["moyenne"]
        cartes([("Accuracy", nombre(m["Accuracy"]), "sur le jeu de test", aide("Accuracy")),
                ("Precision", nombre(m["Precision"]), f"moyenne {moy}", aide("Precision")),
                ("Recall", nombre(m["Recall"]), f"moyenne {moy}", aide("Recall")),
                ("F1", nombre(m["F1"]), f"moyenne {moy}", aide("F1")),
                ("Validation croisée", nombre(m["Validation croisée"]),
                 f"± {nombre(m['Écart-type VC'])} sur {r['cv_plis']} plis", aide("Validation croisée")),
                ("Temps", f"{nombre(r['temps'] * 1000, 1)} ms",
                 f"+ {nombre(r['temps_cv'] * 1000, 1)} ms de validation croisée", aide("Temps (ms)"))])
        if algo == "KNN" and r["k_utilise"] != params["KNN"]["k"]:
            html(f"<div class='legende'>k ramené à {r['k_utilise']} : pas assez d'exemples.</div>")

        gauche, droite = st.columns(2, gap="large")
        with gauche:
            section("Prédictions sur le jeu de test",
                    f"{len(r['idx_test'])} lignes de test, {len(r['idx_app'])} d'apprentissage. "
                    "Croix = erreur.")
            pred = np.full(len(X), "", dtype=object)
            pred[r["idx_test"]] = r["y_pred"]
            correct = np.full(len(X), "bien classé", dtype=object)
            correct[r["idx_test"]] = np.where(r["y_pred"] == y[r["idx_test"]], "bien classé", "erreur")
            sur_test = np.zeros(len(X), bool)
            sur_test[r["idx_test"]] = True
            graphique(nuage(pred, COULEUR_CLASSE, symboles=correct, masque=sur_test), "exp_pred", 430)
        with droite:
            section("Matrice de confusion", "Lignes : classe réelle. Colonnes : classe prédite.")
            fig = px.imshow(r["confusion"], x=classes, y=classes, text_auto=True,
                            color_continuous_scale=[[0, "#F5F7FA"], [1, BLEU]],
                            labels=dict(x="Classe prédite", y="Classe réelle", color="Lignes"))
            fig.update_xaxes(type="category", side="bottom")
            fig.update_yaxes(type="category")
            fig.update_layout(coloraxis_showscale=False)
            graphique(fig, "exp_conf", 430)

        gauche, droite = st.columns(2, gap="large")
        with gauche:
            scores = r["cv_scores"]
            section("Validation croisée", f"Accuracy de chaque pli ; moyenne {nombre(scores.mean())}.")
            fig = go.Figure(go.Bar(x=[f"Pli {i + 1}" for i in range(len(scores))], y=scores,
                                   marker_color=BLEU, text=[nombre(s) for s in scores],
                                   textposition="outside"))
            fig.add_hline(y=scores.mean(), line_dash="dot", line_color=TEXTE_DOUX)
            fig.update_layout(yaxis=dict(range=[0, 1.1], title="Accuracy"))
            graphique(fig, "exp_cv", 340)
        with droite:
            section("Vraies classes", "Toutes les lignes du jeu.")
            graphique(nuage(y, COULEUR_CLASSE), "exp_vraies_sup", 340)

# --- Comparer : tous les algorithmes côte à côte ---------------------------
with onglet_comparer:
    compares = [a for a in disponibles if ss[f"cmp_{a}"]]
    if not compares:
        st.info("Choisis les algorithmes à comparer dans « Comparaison et options », à gauche.")
    else:
        with st.spinner("Calcul en cours..."):
            resultats = {a: calculer(a, X, y, params[a], graine) for a in compares}
        non_sup = [a for a in compares if a in A.NON_SUPERVISES]
        sup = [a for a in compares if a in A.SUPERVISES]
        html("<div style='height:.6rem'></div>")

        if non_sup:
            section("Clustering", "Chaque algorithme avec ses réglages actuels. "
                                  "En gras sur fond vert : meilleure valeur de la colonne.")
            t = pd.DataFrame([{
                "Clusters": resultats[a]["metriques"]["Clusters"],
                "Bruit": resultats[a]["metriques"]["Bruit"] if a == "DBSCAN" else np.nan,
                **{c: resultats[a]["metriques"][c] for c in
                   ["Silhouette", "Davies-Bouldin", "Calinski-Harabasz", "ARI", "Inertie",
                    "Somme des distances"]},
                "Temps (ms)": resultats[a]["temps"] * 1000,
                "Paramètres": texte_params(a, params[a])} for a in non_sup], index=non_sup)
            tableau_html(t, {"Clusters": 0, "Bruit": 0, "Calinski-Harabasz": 1, "Inertie": 1,
                             "Somme des distances": 1, "Temps (ms)": 1},
                         ["Silhouette", "Calinski-Harabasz", "ARI"],
                         ["Davies-Bouldin", "Inertie", "Somme des distances", "Temps (ms)"])
            html("<div class='legende'>↑ plus grand = mieux · ↓ plus petit = mieux. L'inertie dépend "
                 "du nombre de clusters : à comparer à k égal. DBSCAN : métriques internes sans le bruit."
                 "</div>")

        if sup:
            r0 = resultats[sup[0]]
            section("Classification", f"Même découpage pour les deux : {len(r0['idx_test'])} lignes "
                                      f"de test, validation croisée sur {r0['cv_plis']} plis.")
            t = pd.DataFrame([{
                **{c: resultats[a]["metriques"][c] for c in
                   ["Accuracy", "Precision", "Recall", "F1", "Validation croisée", "Écart-type VC"]},
                "Temps (ms)": resultats[a]["temps"] * 1000,
                "Temps VC (ms)": resultats[a]["temps_cv"] * 1000,
                "Paramètres": texte_params(a, params[a])} for a in sup], index=sup)
            tableau_html(t, {"Temps (ms)": 1, "Temps VC (ms)": 1},
                         ["Accuracy", "Precision", "Recall", "F1", "Validation croisée"],
                         ["Temps (ms)", "Temps VC (ms)"])
            html(f"<div class='legende'>Precision, recall et F1 : moyenne « {ss['sup_moy']} » "
                 "sur les classes.</div>")

        gauche, droite = st.columns(2, gap="large")
        with gauche:
            choix = (["Silhouette", "Davies-Bouldin", "Calinski-Harabasz", "ARI", "Inertie"]
                     if non_sup else []) \
                + (["Accuracy", "Precision", "Recall", "F1", "Validation croisée"] if sup else [])
            if ss.get("cmp_metrique") not in choix:
                ss["cmp_metrique"] = choix[0]
            metrique = st.selectbox("Métrique à comparer", choix, key="cmp_metrique")
            algos_m = non_sup if metrique in ["Silhouette", "Davies-Bouldin", "Calinski-Harabasz",
                                              "ARI", "Inertie"] else sup
            valeurs = [resultats[a]["metriques"][metrique] for a in algos_m]
            fig = go.Figure(go.Bar(x=algos_m, y=valeurs, marker_color=BLEU,
                                   text=[nombre(v, 1 if metrique in ("Inertie", "Calinski-Harabasz") else 3)
                                         for v in valeurs], textposition="outside"))
            fig.update_layout(yaxis_title=f"{metrique} ({sens(metrique)})")
            graphique(fig, "cmp_barres", 340)
        with droite:
            echelle_log = st.toggle("Temps en échelle logarithmique", key="cmp_log")
            temps = [resultats[a]["temps"] * 1000 for a in compares]
            fig = go.Figure(go.Bar(x=compares, y=temps, marker_color=PALETTE[3],
                                   text=[f"{nombre(t_, 1)} ms" for t_ in temps], textposition="outside"))
            fig.update_layout(yaxis=dict(title="Temps d'exécution (ms)",
                                         type="log" if echelle_log else "linear"))
            graphique(fig, "cmp_temps", 340)

        section("Nuages de points", "Même projection pour tous. Une couleur = un cluster (ou une classe).")
        figures = ([("Vraies classes", nuage(y, COULEUR_CLASSE, legende=False))] if y is not None else [])
        for a in non_sup:
            ra = resultats[a]
            e = etiquettes_clusters(ra["labels"])
            titre = f"{a} · {ra['metriques']['Clusters']} clusters"
            if a == "DBSCAN":
                titre += f" · {ra['metriques']['Bruit']} bruit"
            figures.append((titre, nuage(e, couleurs_clusters(e), ra["centres"],
                                         ra["nom_centres"] or "centres", legende=False)))
        for a in sup:
            ra = resultats[a]
            pred = np.full(len(X), "", dtype=object)
            pred[ra["idx_test"]] = ra["y_pred"]
            sur_test = np.zeros(len(X), bool)
            sur_test[ra["idx_test"]] = True
            figures.append((f"{a} · prédictions sur le test",
                            nuage(pred, COULEUR_CLASSE, masque=sur_test, legende=False)))
        for i in range(0, len(figures), 3):
            colonnes = st.columns(3, gap="medium")
            for j, (titre, fig) in enumerate(figures[i:i + 3]):
                with colonnes[j]:
                    html(f"<div class='section-sous' style='font-weight:600;color:{TEXTE}'>{titre}</div>")
                    graphique(fig, f"cmp_nuage_{i + j}", 300)

        with st.expander("Comment lire les métriques"):
            lignes = "".join(f"<tr><td>{k}</td><td style='text-align:left'>{sens(k)}</td>"
                             f"<td class='params' style='white-space:normal;color:{TEXTE}'>{v[1]}</td></tr>"
                             for k, v in M.DEFINITIONS.items())
            html("<div class='tableau-zone'><table class='tableau'><thead><tr><th>Métrique</th>"
                 "<th style='text-align:left'>Sens</th><th class='params'>Définition</th></tr></thead>"
                 f"<tbody>{lignes}</tbody></table></div>")

# --- Données ---------------------------------------------------------------
with onglet_donnees:
    html("<div style='height:.6rem'></div>")
    cartes([("Lignes", len(X), "après prétraitement", ""),
            ("Attributs", X.shape[1], "colonnes numériques", ""),
            ("Classes", n_classes if y is not None else "—", "dans la colonne classe", "")])
    gauche, droite = st.columns(2, gap="large")
    with gauche:
        if "histo" not in ss or ss["histo"] not in attributs:
            ss["histo"] = attributs[0]
        col_h = st.selectbox("Histogramme de la colonne", attributs, key="histo")
        d_h = pd.DataFrame({col_h: df[col_h]})
        if y is not None:
            d_h["classe"] = y
        d_h = d_h[masque_filtre]
        fig = px.histogram(d_h, x=col_h, color="classe" if y is not None else None, barmode="stack",
                           color_discrete_map=COULEUR_CLASSE, category_orders={"classe": classes})
        fig.update_layout(yaxis_title="Nombre de lignes", legend=dict(orientation="h", y=1.02, x=0),
                          legend_title_text="", bargap=0.05)
        graphique(fig, "don_histo", 360)
    with droite:
        if y is not None:
            html("<div style='height:.4rem'></div>")
            section("Répartition des classes", "Nombre de lignes par classe.")
            effectifs = pd.Series(y).value_counts().reindex(classes)
            fig = go.Figure(go.Bar(x=[str(c) for c in classes], y=effectifs.values,
                                   marker_color=[COULEUR_CLASSE[c] for c in classes],
                                   text=effectifs.values, textposition="outside"))
            fig.update_layout(xaxis=dict(title="Classe", type="category"), yaxis_title="Nombre de lignes")
            graphique(fig, "don_classes", 360)
    with st.expander("Aperçu des données (50 premières lignes)"):
        st.dataframe(df.head(50))
