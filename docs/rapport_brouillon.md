# Brouillon du rapport · Équipe 09

> À recopier dans le PDF final (2 à 5 pages + au moins 2 figures).
> Encore à écrire : **2.3 EEG (P2)**, **2.4 Corps (P3)**, **Introduction** et **Discussion** (tous ;
> des idées sont déjà notées). Tous les chiffres viennent de `resultats/*.csv` et de
> `python -m src.modeles`.

**Titre proposé :** *Le repos personnel aide-t-il à prédire la valence et l'arousal à partir de la
physiologie chez des personnes jamais vues ?*

## Résumé (Abstract)

Nous avons testé si des mesures physiologiques courtes (EEG, cœur, peau, respiration) prédisent
l'émotion ressentie devant une vidéo chez des participants **jamais vus** par le modèle, et si une
version « personnalisée », qui soustrait le repos du même jour, fait mieux que les mesures brutes.
Sur 20 266 vidéos de 10 s notées par 309 participants (jeu de données HABS), nous avons extrait
13 mesures EEG et 7 mesures du corps par vidéo et par repos (30 s, yeux ouverts), puis comparé
3 groupes de signaux × 2 versions × 3 modèles (régression logistique, Random Forest, LightGBM) en
validation croisée par participant (GroupKFold, 5 plis), pour prédire une note haute ou basse
(médiane). La prédiction dépasse le hasard (seuil des permutations : AUC 0,508) mais reste
**faible** : meilleure AUC 0,536 ± 0,011 pour l'arousal (LightGBM, EEG + corps, brut) et 0,525 ±
0,012 pour la valence (régression logistique, EEG brut). La personnalisation par le repos **n'aide
pas** : pour l'arousal, elle fait baisser l'AUC dans 8 combinaisons modèle × groupe sur 9 (gain
moyen −0,013 ; la version brute gagne dans 36 plis sur 45) ; pour la valence, l'effet est nul
(gain moyen −0,002 ; 23 plis sur 45 en faveur de la version personnalisée). La soustraction d'un seul
repos de 30 s ne retire presque pas les différences entre personnes (50 % → 47 % de la variance
des mesures) et ajoute du bruit. Avec 10 s de signal par vidéo, les différences entre personnes
dominent le signal émotionnel ; une meilleure référence personnelle (plusieurs repos, ou
calibration sur quelques vidéos notées) est la piste la plus prometteuse.

## 1. Introduction

_(tous, court)_ Idées :

* question : peut-on lire l'émotion (valence = agréable / désagréable, arousal = calme / excité)
  dans les signaux du corps et du cerveau d'une personne que le modèle n'a jamais vue ?
* problème connu : les personnes diffèrent beaucoup au repos (rythme cardiaque, conductance de la
  peau, puissance EEG). Un modèle général confond « qui est la personne » et « ce qu'elle ressent » ;
* hypothèse : comparer chaque vidéo au **repos de la même personne, le même jour** enlève ces
  différences et améliore la prédiction ;
* ce que nous comparons : brut vs personnalisé, EEG seul vs corps seul vs les deux, 3 modèles.

## 2. Méthodes

### 2.1 Données (P1)

Nous utilisons le jeu de données HABS multimodal EEG–émotion (`HABSteam/multimodal-eeg-emotion`,
enregistrements CURATED). Chaque participant regarde de courtes vidéos émotionnelles sur un à trois
jours et note chaque vidéo en **valence** et en **arousal** (échelle 1–9 ; notes entières pour la
première cohorte, curseur ensuite). Chaque jour comprend un enregistrement de **repos** et un
enregistrement **vidéos**, au format BDF, échantillonnés à **1000 Hz** : 64 électrodes EEG (µV),
ECG (mV), respiration (unité arbitraire) et conductance de la peau (GSR, convertie de µV en µS avec
la table de calibration du lecteur officiel). Le regard et la pupille **ne sont pas utilisés**.

Les notes viennent de `labels_train.csv` (27 221 vidéos notées, 317 participants). Les participants
sans notes forment le jeu de test caché et ne sont pas utilisés. Les jours publiés varient selon les
participants (certains n'ont que le jour 2, par exemple) : le découpage part des fichiers présents,
pas de la table des notes.

### 2.2 Découpage et référence personnelle (P1)

Pour chaque participant et chaque jour, on lit la liste des événements de `_metadata.json` et on
découpe :

* **un segment par vidéo notée**, à partir du début de la vidéo, pour la durée indiquée dans le
  metadata. Toutes les vidéos ont été **coupées à 10 s** pendant l'expérience, donc chaque segment
  vidéo fait 10 000 échantillons ;
* **un segment de repos par jour** : les **30 premières secondes** de l'enregistrement de repos,
  avec la consigne « repos calme sans clignements des yeux, ni mouvements » (yeux ouverts). On prend
  cette partie parce que les vidéos sont aussi regardées les yeux ouverts ; les 60 s suivantes, yeux
  fermés, ne sont pas utilisées.

Les temps des événements sont convertis du temps de la séance au temps du fichier avec
`metadata_time_origin_s` ; une tolérance de 50 ms absorbe les arrondis aux bornes des fichiers. Les
notes sont rattachées par (participant, jour, marqueur de début). Quelques lignes de notes n'ont pas
de jour (P042, P103 par exemple) : elles sont rattachées par marqueur **et** nom de vidéo, chaque
ligne une seule fois. Les vidéos présentes dans le metadata mais absentes de `labels_train.csv` sont
écartées.

Les mêmes fonctions de mesures (sections 2.3 et 2.4) sont appliquées à chaque segment vidéo et
repos. On compare ensuite deux versions de chaque mesure :

* **brute** : la mesure calculée sur la vidéo ;
* **personnalisée (delta)** : mesure de la vidéo − même mesure sur le **repos du même participant,
  le même jour**.

Le calcul a tourné sur le serveur HABS (`process.py`, trois tranches de participants, 72 min au
total, 0 erreur). Le tableau final contient **20 266 vidéos notées de 309 participants** (355
participants et 590 jours-séances traités ; 252 vidéos différentes ; 174 participants ont un jour,
121 deux jours et 14 trois jours ; 55 vidéos par participant en médiane). Chaque vidéo a son repos
du même jour.

### 2.3 Mesures EEG (P2)

_(P2)_ Idées, d'après `src/features_eeg.py` : retrait du décalage, électrodes plates ou saturées
écartées, référence moyenne, filtre 1–40 Hz (Butterworth ordre 4, aller-retour), spectre de Welch
(fenêtres de 2 s, 50 % de recouvrement) ; puissance absolue (log) et relative en delta 1–4, theta
4–8, alpha 8–13 et bêta 13–30 Hz ; asymétrie alpha frontale ln(F4) − ln(F3) et ln(F8) − ln(F7) ;
alpha postérieur, theta frontal, rapport theta/bêta. **13 mesures**.

### 2.4 Mesures du corps (P3)

_(P3)_ Idées, d'après `src/features_corps.py` : ECG avec NeuroKit2 → fréquence cardiaque, RMSSD,
SDNN (calculés dès 8 s) ; GSR → niveau de fond (tonique), nombre et amplitude des pics de sudation ;
respiration → amplitude. Le **rythme respiratoire a été retiré** : une vidéo de 10 s ne contient
que 1 à 3 respirations, il manquait pour 99 % des vidéos. **7 mesures**.

### 2.5 Modèles et évaluation (P4)

* **Cible** : note haute vs basse, séparément pour la valence et l'arousal. Le seuil est la
  médiane des notes **des participants d'entraînement** de chaque pli (≈ 50 % / 50 %).
* **Validation** : GroupKFold à 5 plis **par participant** : aucun participant n'est à la fois en
  entraînement et en test. Les **mêmes plis** servent à toutes les comparaisons, qui sont donc
  appariées pli par pli.
* **Comparaisons** : 3 groupes de signaux (EEG seul : 13 mesures ; corps seul : 7 ; EEG + corps : 20)
  × 2 versions (brute, personnalisée) × 3 modèles : régression logistique (standardisation,
  `class_weight="balanced"`), Random Forest (300 arbres, ≥ 20 exemples par feuille), LightGBM
  (300 arbres, 15 feuilles, taux 0,03).
* **Valeurs manquantes** (GSR 21 %, respiration 17 %, asymétrie F4–F3 18 %, autres < 3 %) :
  remplacées par la médiane **des données d'entraînement du pli** (dans le Pipeline) ; LightGBM les
  gère directement. Seulement 51 % des vidéos ont toutes les mesures, donc on ne retire pas les
  lignes incomplètes.
* **Scores** : ROC AUC (0,5 = hasard) et exactitude équilibrée, moyenne ± écart-type sur les 5 plis.
* **Niveau du hasard** : on mélange les notes (100 permutations), on refait toute la validation
  croisée (régression logistique, EEG + corps, delta) ; le **95e centile** des AUC obtenues
  (0,508 pour la valence, 0,507 pour l'arousal) est le seuil au-dessus duquel un score bat le hasard.
* **Interprétation** : valeurs SHAP (TreeExplainer) du meilleur modèle (LightGBM, EEG + corps,
  brut), entraîné sur tous les participants, calculées sur 4 000 vidéos tirées au hasard.

## 3. Résultats

**Figure 1** (`figures/figure1_brut_vs_personnalise.png`) : AUC des 36 combinaisons.
**Figure 2** (`figures/figure2_shap.png`) : les mesures les plus utiles au meilleur modèle.

1. **La physiologie prédit l'émotion de personnes jamais vues un peu mieux que le hasard, mais
   faiblement.** Les meilleurs scores sont 0,536 ± 0,011 pour l'arousal (LightGBM, EEG + corps,
   brut ; exactitude équilibrée 0,525) et 0,525 ± 0,012 pour la valence (régression logistique,
   EEG brut ; exactitude équilibrée 0,520). Le hasard donne au plus 0,508.
2. **La personnalisation (vidéo − repos) n'améliore pas la prédiction.** Pour l'**arousal**, la
   version personnalisée est moins bonne dans 8 combinaisons modèle × groupe sur 9 (perte de
   −0,008 à −0,023 d'AUC, moyenne −0,013 ; la version brute gagne dans 36 plis sur 45). La seule
   exception est la régression logistique sur le corps (+0,009). Pour la **valence**, il n'y a pas
   d'effet : gain moyen −0,002, de −0,022 (régression logistique, EEG) à +0,009 (régression
   logistique, corps), et la version personnalisée gagne dans 23 plis sur 45, comme à pile ou face.
3. **EEG + corps ≥ chaque groupe seul** pour l'arousal (0,536 contre 0,522 et 0,522 avec
   LightGBM). Pour la valence, le **corps seul est au niveau du hasard ou juste au-dessus** (0,496 à 0,519) et l'EEG
   porte l'essentiel du signal.
4. **Les modèles non linéaires n'aident pas beaucoup** : la régression logistique est aussi bonne
   que LightGBM et Random Forest à ± 0,01 près, ce qui est attendu avec des effets aussi faibles.
5. **Les mesures utiles (Figure 2)** : pour l'**arousal**, le corps domine (amplitude de la
   respiration, amplitude des pics de sudation, fréquence cardiaque, niveau de fond de la peau),
   avec l'alpha postérieur en tête des mesures EEG (moins d'alpha → arousal plus haut, ce qui
   correspond à un cerveau plus « en éveil »). Pour la **valence**, l'EEG domine : theta relatif
   et **asymétrie alpha frontale** (F4–F3 et F8–F7), la mesure classique de la littérature
   « approche / retrait ».

Contrôle : la soustraction du repos fait seulement passer de **50 % à 47 %** la part de la
variance des mesures due à la personne (moyenne des 20 mesures). Côté notes, la personne explique
11 % de la variance de l'arousal et 3 % de celle de la valence.

## 4. Discussion

_(tous)_ Idées :

* **Résultat négatif bien justifié** : avec 10 s de signal, une personne jamais vue et une seule
  référence de 30 s, l'émotion est à peine lisible (AUC ≈ 0,53). C'est cohérent avec la difficulté
  connue de la reconnaissance d'émotion « inter-sujets ».
* **Pourquoi la personnalisation échoue ?** (a) un seul repos de 30 s est une référence bruitée :
  la soustraction ajoute son bruit à chaque vidéo ; (b) le repos est enregistré avant la séance de
  vidéos, alors que les signaux dérivent pendant la séance (peau, fatigue) ; (c) les mesures brutes
  contiennent des informations sur la personne qui sont **utiles** pour l'arousal, car certaines
  personnes donnent en moyenne des notes plus hautes (11 % de la variance de l'arousal) : les
  retirer fait perdre cette information.
* **Limites** : vidéos de 10 s (trop court pour la variabilité cardiaque et le rythme respiratoire) ;
  cible binaire (médiane) ; GSR manquante pour 21 % des vidéos ; pas de pupille ; pas de réglage
  des hyperparamètres ; mesures EEG simples (pas de connectivité).
* **Avec 4 semaines de plus** : normaliser par la moyenne de la personne sur toute la séance au
  lieu du repos (z-score intra-sujet) ; calibration avec quelques vidéos notées de la nouvelle
  personne ; fenêtres plus longues autour des vidéos ; ajouter la pupille ; modèles sur le signal
  brut (réseaux de neurones).
