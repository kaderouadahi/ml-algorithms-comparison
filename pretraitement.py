"""
Prétraitement des 11 jeux de données du TP4.

Ce script est lancé UNE FOIS, en dehors de l'interface :
    python pretraitement.py

Il lit les fichiers d'origine dans donnees_brutes/ et écrit des CSV propres
dans data/. Chaque CSV contient :
  - les attributs, tous numériques et normalisés entre 0 et 1 ;
  - une dernière colonne « classe » (la vraie classe).
Les sept algorithmes de l'interface utilisent exactement ces fichiers.
Les choix faits pour chaque jeu sont expliqués dans NOTES.md.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DOSSIER = Path(__file__).parent
BRUTES = DOSSIER / "donnees_brutes"
SORTIE = DOSSIER / "data"

# Une classe avec moins d'exemples que ce seuil est retirée :
# impossible de l'apprendre ni de la tester correctement.
MIN_EXEMPLES_PAR_CLASSE = 3


# ---------------------------------------------------------------------------
# Outils communs
# ---------------------------------------------------------------------------

def lire_arff(chemin):
    """Lit un fichier ARFF simple (Weka) et renvoie un DataFrame.
    `chemin` est un chemin ou un fichier téléversé (ex. UploadedFile Streamlit).
    Les « ? » deviennent des valeurs manquantes (NaN)."""
    if hasattr(chemin, "read"):
        chemin.seek(0)
        contenu = chemin.read()
        if isinstance(contenu, bytes):
            contenu = contenu.decode("latin-1")
        texte = contenu.splitlines()
    else:
        with open(chemin, encoding="latin-1") as f:
            texte = f.read().splitlines()
    noms, lignes, dans_data = [], [], False
    for ligne in texte:
        s = ligne.strip()
        if not s or s.startswith("%"):
            continue
        if s.lower().startswith("@attribute"):
            reste = s[len("@attribute"):].strip()
            if reste.startswith("'"):
                nom = reste[1:].split("'")[0]
            else:
                nom = reste.split()[0]
            noms.append(nom)
        elif s.lower().startswith("@data"):
            dans_data = True
        elif dans_data:
            lignes.append([v.strip().strip("'") for v in s.split(",")])
    df = pd.DataFrame(lignes, columns=noms)
    df = df.replace("?", np.nan)
    # Convertit en nombres les colonnes qui le sont.
    for c in df.columns:
        conv = pd.to_numeric(df[c], errors="coerce")
        if conv.notna().sum() == df[c].notna().sum():
            df[c] = conv
    return df


def imputer_mediane(df, colonnes):
    """Remplace les trous d'une colonne numérique par sa médiane."""
    for c in colonnes:
        df[c] = df[c].fillna(df[c].median())
    return df


def imputer_mode(df, colonnes):
    """Remplace les trous d'une colonne catégorielle par sa valeur la plus fréquente."""
    for c in colonnes:
        if df[c].isna().any():
            df[c] = df[c].fillna(df[c].mode().iloc[0])
    return df


def finaliser(nom, X, y, journal):
    """Étapes communes à tous les jeux :
    1. retirer les classes trop rares ;
    2. retirer les colonnes constantes (elles n'apportent rien) ;
    3. normaliser chaque colonne entre 0 et 1 (Min-Max) ;
    4. écrire le CSV avec la classe en dernière colonne."""
    X = X.reset_index(drop=True)
    y = pd.Series(y).reset_index(drop=True)

    effectifs = y.value_counts()
    rares = effectifs[effectifs < MIN_EXEMPLES_PAR_CLASSE]
    if len(rares):
        garder = ~y.isin(rares.index)
        journal.append(f"classes retirées (moins de {MIN_EXEMPLES_PAR_CLASSE} exemples) : "
                       + ", ".join(f"{k} ({v})" for k, v in rares.items()))
        X, y = X[garder].reset_index(drop=True), y[garder].reset_index(drop=True)

    constantes = [c for c in X.columns if X[c].nunique() <= 1]
    if constantes:
        journal.append("colonnes constantes retirées : " + ", ".join(constantes))
        X = X.drop(columns=constantes)

    assert not X.isna().any().any(), f"{nom} : il reste des valeurs manquantes"
    X = X.astype(float)
    X = (X - X.min()) / (X.max() - X.min())  # Min-Max : chaque colonne entre 0 et 1

    sortie = X.round(6)
    sortie["classe"] = y.values
    sortie.to_csv(SORTIE / f"{nom}.csv", index=False)
    journal.append(f"résultat : {len(sortie)} lignes, {X.shape[1]} attributs, "
                   f"classes {({k: int(v) for k, v in y.value_counts().items()})}")
    return sortie


def retirer_doublons(df, journal):
    n = df.duplicated().sum()
    if n:
        journal.append(f"{n} ligne(s) en double retirée(s)")
    return df.drop_duplicates().reset_index(drop=True)


# ---------------------------------------------------------------------------
# Un traitement par jeu
# ---------------------------------------------------------------------------

def iris(j):
    df = pd.read_csv(BRUTES / "iris.csv")
    df = retirer_doublons(df, j)
    return finaliser("iris", df.drop(columns="species"), df["species"], j)


def breast(j):
    df = pd.read_csv(BRUTES / "breast.csv")
    df = retirer_doublons(df, j)
    return finaliser("breast", df.drop(columns="diagnosis"), df["diagnosis"], j)


def ecoli(j):
    # Le fichier n'a pas d'en-tête : on remet les noms de l'UCI.
    noms = ["mcg", "gvh", "lip", "chg", "aac", "alm1", "alm2", "classe"]
    df = pd.read_csv(BRUTES / "ecoli.csv", header=None, names=noms)
    j.append("en-tête ajouté : " + ", ".join(noms[:-1]))
    df = retirer_doublons(df, j)
    return finaliser("ecoli", df.drop(columns="classe"), df["classe"], j)


def heart(j):
    df = pd.read_csv(BRUTES / "heart.csv")
    df = retirer_doublons(df, j)
    # Dans ce jeu, caa = 4 et thall = 0 sont des codes « valeur manquante ».
    n_caa, n_thall = (df["caa"] == 4).sum(), (df["thall"] == 0).sum()
    df.loc[df["caa"] == 4, "caa"] = np.nan
    df.loc[df["thall"] == 0, "thall"] = np.nan
    df = imputer_mode(df, ["caa", "thall"])
    df[["caa", "thall"]] = df[["caa", "thall"]].astype(int)
    j.append(f"codes manquants remplacés par la valeur la plus fréquente : caa=4 ({n_caa}), thall=0 ({n_thall})")
    # cp, restecg et thall sont des catégories sans ordre : une colonne 0/1 par valeur.
    df = pd.get_dummies(df, columns=["cp", "restecg", "thall"], dtype=int)
    j.append("cp, restecg, thall découpées en colonnes 0/1 (one-hot)")
    return finaliser("heart", df.drop(columns="output"), df["output"], j)


def hepatitis(j):
    df = pd.read_csv(BRUTES / "hepatitis.csv")
    df = retirer_doublons(df, j)
    n0 = (df["protime"] == 0).sum()
    if n0:
        df.loc[df["protime"] == 0, "protime"] = np.nan
        df = imputer_mediane(df, ["protime"])
        j.append(f"protime = 0 (impossible) remplacé par la médiane : {n0} ligne(s)")
    return finaliser("hepatitis", df.drop(columns="class"), df["class"], j)


def hepatitisequilibre(j):
    df = lire_arff(BRUTES / "hepatitisequilibre.arff")
    df = retirer_doublons(df, j)
    j.append(f"{int(df.isna().sum().sum())} valeurs manquantes (« ? »)")
    num = ["AGE", "BILIRUBIN", "ALK_PHOSPHATE", "SGOT", "ALBUMIN", "PROTIME"]
    cat = [c for c in df.columns if c not in num + ["Class"]]
    df = imputer_mediane(df, num)
    df = imputer_mode(df, cat)
    j.append("trous numériques remplacés par la médiane, trous oui/non par la valeur la plus fréquente")
    df["SEX"] = df["SEX"].map({"male": 0, "female": 1})
    for c in cat:
        if c != "SEX":
            df[c] = df[c].map({"no": 0, "yes": 1})
    j.append("no/yes codés 0/1, SEX : male = 0, female = 1")
    return finaliser("hepatitisequilibre", df.drop(columns="Class"), df["Class"], j)


def diabetes(j):
    df = lire_arff(BRUTES / "diabetes.arff")
    df = retirer_doublons(df, j)
    # Un glucose, une tension, un pli cutané, une insuline ou un IMC à 0 est impossible :
    # ce sont des valeurs manquantes déguisées.
    zeros = ["plas", "pres", "skin", "insu", "mass"]
    comptes = {c: int((df[c] == 0).sum()) for c in zeros}
    df[zeros] = df[zeros].replace(0, np.nan)
    df = imputer_mediane(df, zeros)
    j.append("zéros impossibles remplacés par la médiane : " + str(comptes))
    return finaliser("diabetes", df.drop(columns="class"), df["class"], j)


def lymph(j):
    df = lire_arff(BRUTES / "lymph.arff")
    df = retirer_doublons(df, j)
    binaires = ["block_of_affere", "bl_of_lymph_c", "bl_of_lymph_s", "by_pass", "extravasates",
                "regeneration_of", "early_uptake_in", "dislocation_of", "exclusion_of_no"]
    for c in binaires:
        df[c] = df[c].map({"no": 0, "yes": 1})
    nominales = ["lymphatics", "changes_in_lym", "defect_in_node", "changes_in_node",
                 "changes_in_stru", "special_forms"]
    df = pd.get_dummies(df, columns=nominales, dtype=int)
    j.append("no/yes codés 0/1 ; 6 attributs texte sans ordre découpés en colonnes 0/1 (one-hot)")
    return finaliser("lymph", df.drop(columns="class"), df["class"], j)


def contact_lenses(j):
    df = lire_arff(BRUTES / "contact-lenses.arff")
    df = retirer_doublons(df, j)
    df["age"] = df["age"].map({"young": 0, "pre-presbyopic": 1, "presbyopic": 2})
    df["spectacle-prescrip"] = df["spectacle-prescrip"].map({"myope": 0, "hypermetrope": 1})
    df["astigmatism"] = df["astigmatism"].map({"no": 0, "yes": 1})
    df["tear-prod-rate"] = df["tear-prod-rate"].map({"reduced": 0, "normal": 1})
    j.append("age codé dans l'ordre (young 0, pre-presbyopic 1, presbyopic 2) ; autres attributs codés 0/1")
    return finaliser("contact-lenses", df.drop(columns="contact-lenses"), df["contact-lenses"], j)


def horse_colic(j):
    df = pd.read_csv(BRUTES / "horse-colic.csv", na_values="?")
    df = retirer_doublons(df, j)
    # Classe choisie : « surgical lesion » (la lésion était-elle chirurgicale ?).
    y = df["surgical lesion"].map({1: "oui", 2: "non"})
    # Colonnes retirées : identifiant, informations connues après coup, codes illisibles.
    a_retirer = ["Hospital Number", "outcome", "type of lesion 1", "type of lesion 2",
                 "type of lesion 3", "cp_data", "surgical lesion"]
    X = df.drop(columns=a_retirer)
    j.append("colonnes retirées : " + ", ".join(a_retirer[:-1]))
    trous = X.isna().mean()
    trop = list(trous[trous > 0.5].index)
    X = X.drop(columns=trop)
    j.append("colonnes à plus de 50 % de trous retirées : "
             + ", ".join(f"{c} ({trous[c]:.0%})" for c in trop))
    # Protéines totales : certaines valeurs sont en g/L au lieu de g/dL (x10).
    n = (X["total protein"] > 15).sum()
    X.loc[X["total protein"] > 15, "total protein"] /= 10
    j.append(f"total protein : {n} valeurs en g/L ramenées en g/dL (divisées par 10)")
    X["surgery"] = X["surgery"].map({1: 1, 2: 0})
    X["Age"] = X["Age"].map({1: 1, 9: 0})
    j.append("surgery : oui = 1, non = 0 ; Age : adulte = 1, jeune = 0")
    continues = ["rectal temperature", "pulse", "respiratory rate", "packed cell volume", "total protein"]
    codes = [c for c in X.columns if c not in continues]
    j.append(f"{int(X.isna().sum().sum())} trous restants : médiane pour les mesures, "
             "valeur la plus fréquente pour les codes")
    X = imputer_mediane(X, continues)
    X = imputer_mode(X, codes)
    return finaliser("horse-colic", X, y, j)


def hypothyroid(j):
    df = lire_arff(BRUTES / "hypothyroid.arff")
    df = retirer_doublons(df, j)
    df = df.drop(columns=["TBG measured", "TBG"])
    j.append("TBG et TBG measured retirées (TBG jamais mesuré)")
    n = (df["age"] > 120).sum()
    df.loc[df["age"] > 120, "age"] = np.nan
    j.append(f"âge impossible (455 ans) traité comme manquant : {n} ligne(s)")
    numeriques = ["age", "TSH", "T3", "TT4", "T4U", "FTI"]
    j.append(f"{int(df.isna().sum().sum())} trous : médiane pour les mesures, "
             "valeur la plus fréquente pour sex")
    df = imputer_mediane(df, numeriques)
    df = imputer_mode(df, ["sex"])
    df["sex"] = df["sex"].map({"F": 0, "M": 1})
    binaires = [c for c in df.columns if c not in numeriques + ["sex", "referral source", "Class"]]
    for c in binaires:
        df[c] = df[c].map({"f": 0, "t": 1})
    df = pd.get_dummies(df, columns=["referral source"], dtype=int)
    j.append("f/t codés 0/1, sex : F = 0, M = 1 ; referral source découpée en colonnes 0/1")
    return finaliser("hypothyroid", df.drop(columns="Class"), df["Class"], j)


TRAITEMENTS = {
    "iris": iris, "breast": breast, "ecoli": ecoli, "heart": heart,
    "hepatitis": hepatitis, "hepatitisequilibre": hepatitisequilibre,
    "diabetes": diabetes, "lymph": lymph, "contact-lenses": contact_lenses,
    "horse-colic": horse_colic, "hypothyroid": hypothyroid,
}


if __name__ == "__main__":
    SORTIE.mkdir(exist_ok=True)
    for nom, fonction in TRAITEMENTS.items():
        journal = []
        fonction(journal)
        print(f"\n=== {nom}")
        for ligne in journal:
            print("  -", ligne)
