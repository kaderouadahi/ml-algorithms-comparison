# Prétraitement des 11 jeux de données

Le prétraitement est fait **une seule fois, avant l'interface**, par le script `pretraitement.py`.
Il lit les fichiers d'origine (`donnees_brutes/`) et écrit des CSV propres (`data/`).
Les sept algorithmes utilisent **exactement le même fichier** pour un jeu donné.

## Règles communes à tous les jeux

- **Doublons** : une ligne identique à une autre (classe comprise) est retirée. Elle n'apporte aucune information et compterait deux fois.
- **Valeurs manquantes** : une mesure (âge, taux, pression…) est remplacée par la **médiane** de sa colonne. La médiane résiste mieux aux valeurs extrêmes que la moyenne. Une catégorie (oui/non, code) est remplacée par la **valeur la plus fréquente**.
- **Texte → nombres** : oui/non devient 1/0. Une catégorie avec un ordre naturel (ex. jeune < adulte < âgé) devient 0, 1, 2. Une catégorie **sans ordre** est découpée en une colonne 0/1 par valeur (*one-hot*), pour ne pas inventer un ordre qui n'existe pas.
- **Classes trop rares** : une classe avec moins de 3 exemples est retirée. On ne peut ni l'apprendre ni la tester.
- **Colonnes constantes** : retirées, elles n'aident pas à séparer les points.
- **Normalisation Min-Max** : chaque colonne est ramenée entre 0 et 1. Sans ça, une colonne en centaines (ex. cholestérol) écraserait une colonne en unités (ex. sexe) dans le calcul des distances. Toutes les colonnes pèsent donc pareil.
- **Classe** : gardée en dernière colonne, nommée `classe`. Les algorithmes de clustering ne la voient pas : elle sert seulement à calculer l'ARI. KNN et GaussianNB l'utilisent pour apprendre.
- Limite assumée : la normalisation est faite sur tout le jeu, avant le découpage apprentissage/test des supervisés. C'est le prix du « même fichier pour tous les algorithmes » ; l'effet est très faible ici.

## iris

- Fichier d'origine : 150 fleurs, 4 mesures, 3 espèces (classes 1, 2, 3), aucun trou.
- 3 lignes en double retirées → **147 lignes**.
- Normalisation Min-Max des 4 mesures.
- Résultat : 147 lignes, 4 attributs, classes 1 (48), 2 (50), 3 (49).

## breast

- Fichier d'origine : 500 tumeurs, 18 mesures, classe `diagnosis` (0 / 1). Aucun trou, aucun doublon.
- Seule étape : normalisation Min-Max (les mesures vont de 0,001 à plus de 1 000, d'où son importance ici).
- Résultat : 500 lignes, 18 attributs, classes 0 (305), 1 (195).

## ecoli

- Le fichier n'avait **pas d'en-tête** : on a remis les noms de l'UCI (mcg, gvh, lip, chg, aac, alm1, alm2) et nommé la dernière colonne `classe`.
- Classes déjà codées 0 à 4. Aucun trou, aucun doublon.
- Normalisation Min-Max.
- Résultat : 336 lignes, 7 attributs, 5 classes : 0 (143), 1 (77), 4 (52), 2 (39), 3 (25).

## heart

- 1 ligne en double retirée → 288 lignes.
- Dans ce jeu, `caa = 4` (4 lignes) et `thall = 0` (2 lignes) sont des codes « valeur manquante » : remplacés par la valeur la plus fréquente.
- `cp` (type de douleur), `restecg` (électrocardiogramme) et `thall` sont des catégories **sans ordre** codées en chiffres : découpées en colonnes 0/1. Sinon, la distance croirait que « type 3 » est trois fois plus loin que « type 1 ».
- `slp` (pente) et `caa` (nombre de vaisseaux) ont un ordre : gardés comme nombres.
- Normalisation Min-Max.
- Résultat : 288 lignes, 20 attributs, classes 1 (164), 0 (124).

## hepatitis

- Fichier déjà sans trous et déjà en nombres (les trous d'origine semblent avoir été remplis avant nous : certaines valeurs comme 1,42 ou 3,81 reviennent très souvent). Classe en première colonne (`class`, 1 ou 2), déplacée à la fin.
- 1 valeur `protime = 0` (impossible) remplacée par la médiane.
- Les attributs oui/non sont codés 1/2 : la normalisation les ramène à 0/1.
- Résultat : 142 lignes, 19 attributs, classes 2 (116), 1 (26). Jeu déséquilibré : regarder le recall et le F1, pas seulement l'accuracy.

## hepatitisequilibre

- Fichier ARFF, version « équilibrée » du jeu hépatite : 70 patients, classes DIE (32) et LIVE (38).
- 69 valeurs manquantes (« ? ») : médiane pour les mesures (âge, bilirubine, etc.), valeur la plus fréquente pour les oui/non.
- no/yes → 0/1 ; SEX : male = 0, female = 1.
- Normalisation Min-Max.
- Résultat : 70 lignes, 19 attributs, classes LIVE (38), DIE (32).

## diabetes

- Fichier ARFF, 768 patientes, 8 mesures, classe `tested_negative` / `tested_positive`. Aucun « ? », aucun doublon.
- Piège : des **zéros impossibles** (glucose, tension, pli cutané, insuline ou IMC à 0). Ce sont des valeurs manquantes déguisées, remplacées par la médiane : glucose (5), tension (35), pli cutané (227), insuline (374), IMC (11).
- `preg` (nombre de grossesses) peut valoir 0 : gardé tel quel.
- Normalisation Min-Max.
- Résultat : 768 lignes, 8 attributs, classes tested_negative (500), tested_positive (268).

## lymph

- Fichier ARFF, 148 patients, presque tout en texte.
- 9 attributs no/yes → 0/1. Les 3 nombres (`lym_nodes_dimin`, `lym_nodes_enlar`, `no_of_nodes_in`) gardés.
- 6 attributs texte sans ordre (`lymphatics`, `changes_in_lym`, `defect_in_node`, `changes_in_node`, `changes_in_stru`, `special_forms`) découpés en colonnes 0/1.
- Classe `normal` retirée : seulement 2 exemples. Après ce retrait, la colonne `lymphatics_normal` devient constante et est retirée aussi.
- La classe `fibrosis` (4 exemples) est gardée mais reste très rare : les résultats sur elle sont fragiles.
- Normalisation Min-Max.
- Résultat : 146 lignes, 37 attributs, classes metastases (81), malign_lymph (61), fibrosis (4).

## contact-lenses

- Fichier ARFF, 24 lignes, tout en texte, aucun trou. C'est un petit jeu « jouet » : toutes les combinaisons possibles, une fois chacune.
- `age` a un ordre : young = 0, pre-presbyopic = 1, presbyopic = 2.
- Les 3 autres attributs n'ont que 2 valeurs : myope/hypermetrope, no/yes, reduced/normal → 0/1.
- Normalisation Min-Max.
- Résultat : 24 lignes, 4 attributs, classes none (15), soft (5), hard (4).
- À dire à l'oral : avec si peu de lignes, les métriques varient beaucoup d'un réglage à l'autre. Les clusters ont peu de sens ici (pas de « nuages » de points, seulement des combinaisons).

## horse-colic

- 300 chevaux, 28 colonnes, **beaucoup de « ? »**.
- Classe choisie : `surgical lesion` (la lésion était-elle chirurgicale ? oui / non). Elle n'a aucun trou et a deux classes nettes.
- Colonnes retirées :
  - `Hospital Number` : un identifiant, pas une mesure ;
  - `outcome` (vivant / mort / euthanasié) : connu seulement après coup ;
  - `type of lesion 1, 2, 3` : codes de diagnostic détaillés, établis après coup ;
  - `cp_data` : dit seulement si des analyses de pathologie existent pour ce cheval.
- Colonnes à plus de 50 % de trous retirées : `nasogastric reflux PH` (82 %), `abdominocentesis appearance` (55 %), `abdomcentesis total protein` (66 %). Les remplir inventerait plus de données qu'il n'y en a.
- `total protein` : 79 valeurs entre 46 et 89 étaient en g/L au lieu de g/dL (les autres sont entre 3 et 13). Divisées par 10.
- `surgery` : oui = 1, non = 0. `Age` : adulte = 1, jeune = 0.
- 994 trous restants : médiane pour les mesures (température, pouls, respiration, hématocrite, protéines), valeur la plus fréquente pour les codes (douleur, péristaltisme, etc.). Les codes de 1 à 4 ou 5 suivent un ordre de gravité : gardés comme nombres.
- Normalisation Min-Max.
- Résultat : 300 lignes, 18 attributs, classes oui (191), non (109).

## hypothyroid

- Fichier ARFF, 3 772 patients, 30 colonnes. Le plus gros jeu.
- 61 lignes en double retirées.
- `TBG` est vide partout (jamais mesuré) et `TBG measured` vaut toujours « f » : retirées.
- Un âge de 455 ans (erreur de saisie) traité comme manquant.
- 1 992 trous : médiane pour les mesures (âge, TSH, T3, TT4, T4U, FTI), valeur la plus fréquente pour `sex`. Les colonnes « … measured » (mesuré oui / non) sont gardées : elles disent si la valeur était un trou.
- f/t → 0/1 ; sex : F = 0, M = 1 ; `referral source` (sans ordre) découpée en colonnes 0/1.
- Classe `secondary_hypothyroid` retirée : seulement 2 exemples.
- Normalisation Min-Max.
- Résultat : 3 709 lignes, 31 attributs, classes negative (3 420), compensated_hypothyroid (194), primary_hypothyroid (95).
- À dire à l'oral : jeu très déséquilibré (92 % de « negative »). Une accuracy de 92 % ne veut rien dire : un modèle qui répond toujours « negative » l'obtient. Regarder le recall, le F1 et la matrice de confusion. GaussianNB y est mauvais : il suppose des attributs gaussiens, alors que la plupart sont des 0/1.
