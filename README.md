# Équipe 09 · Le repos personnel aide-t-il à prédire l'émotion ?

HABS Neuro-AI Hackathon 2026 · thème IA multimodale · mentor : Kevin Avrilla

**Question.** Les signaux physiologiques (EEG, cœur, peau, respiration) prédisent-ils la valence
et l'arousal ressentis devant une vidéo chez des personnes **jamais vues** par le modèle ? Et une
version **personnalisée**, qui soustrait le repos de la même personne le même jour, fait-elle
mieux que les mesures brutes ?

**Réponse courte.** Un peu mieux que le hasard, mais faiblement (meilleure AUC 0,536 pour
l'arousal, 0,525 pour la valence ; seuil du hasard 0,508, 95e centile de 100 permutations). La personnalisation par le repos
**n'aide pas** : elle fait même un peu baisser l'arousal (8 combinaisons sur 9). Une seule
référence de 30 s ajoute du bruit sans retirer les différences entre personnes.

![Figure 1](figures/figure1_brut_vs_personnalise.png)

![Figure 2](figures/figure2_shap.png)

Le détail est dans [`notebooks/04_resultats.ipynb`](notebooks/04_resultats.ipynb) et dans le
brouillon du rapport, [`docs/rapport_brouillon.md`](docs/rapport_brouillon.md).

## Ce que fait le code

| Étape | Fichier | Qui |
|---|---|---|
| Lire les .bdf, découper 1 repos de 30 s (yeux ouverts) par jour + 1 segment de 10 s par vidéo notée | [`src/donnees.py`](src/donnees.py) | P1 |
| 13 mesures EEG (bandes, asymétrie alpha frontale…) | [`src/features_eeg.py`](src/features_eeg.py) | P2 |
| 7 mesures du corps (cœur, peau, respiration ; pics de sudation par minute calculés dans `assembler.py`) | [`src/features_corps.py`](src/features_corps.py) | P3 |
| Calcul sur tous les participants (serveur HABS, par tranches) | [`process.py`](process.py) | P1 |
| Un tableau par vidéo : brut + repos + delta | [`src/assembler.py`](src/assembler.py) | P1 |
| GroupKFold par participant, 3 modèles, hasard par permutations, SHAP, figures | [`src/modeles.py`](src/modeles.py) | P4 |

Notebooks : `01_explorer_labels` (les notes), `02_decoupage_P001` (contrôle du découpage),
`03_features_eeg_P001` (mesures EEG), `04_resultats` (résultats principaux).

## Refaire les résultats

**1. Environnement** (Python 3.12) :

```bash
pip install -r requirements.txt
pip install lightgbm==4.7.0 shap==0.54.1 matplotlib jupyter   # seulement pour les modèles
```

**2. Données.** Le jeu de données `HABSteam/multimodal-eeg-emotion` est accessible sur demande
(Hugging Face). Mettez-le **hors du repo**, par exemple dans `../data/` :
`../data/labels_train.csv` et `../data/CURATED/Pxxx/...`. **Aucune donnée n'est dans ce repo.**

**3. Mesures** (une ligne par segment) :

* sur le serveur HABS : réglez `PREMIER` / `DERNIER` dans `process.py`, poussez, puis
  *Actions → HABS → Run workflow*. Nous avons fait 3 tranches : 0–80, 80–240 et 240–400
  (72 min au total). Copiez les `features_xxx_yyy.csv` dans `../data/resultats/` ;
* ou en local : `habs run --data ../data --out ../data/resultats`.

**4. Tableau, modèles et figures** (environ 10 min sur un portable) :

```bash
python -m src.assembler ../data/resultats      # -> ../data/resultats/features_modele.csv
python -m src.modeles ../data/resultats        # -> resultats/*.csv et figures/figure1, figure2
```

`resultats/` contient seulement des scores agrégés (aucune donnée de participant) :
`scores_plis.csv` (36 combinaisons × 5 plis), `scores_resume.csv`, `hasard_permutations.csv`,
`importances_shap.csv` et `variance_personne.csv` (contrôle : part de la variance due à la
personne, brut vs personnalisé ; seul, en quelques secondes : `python -m src.modeles ../data/resultats --controles`).

## Choix importants

* **Vidéos = 10 s** : elles ont été coupées à 10 s pendant l'expérience (vérifié dans le
  metadata). C'est trop court pour le rythme respiratoire, qui est donc retiré ; la variabilité
  cardiaque est calculée dès 8 s.
* **Repos** = les 30 premières secondes, yeux ouverts, du même jour. Les jours publiés varient selon
  les participants : on part des fichiers présents.
* **Pas de fuite** : plis par participant ; seuil de la médiane, imputation et standardisation
  appris sur les participants d'entraînement de chaque pli.
* **Pupille non utilisée.**

Les instructions d'origine du hackathon sont dans [`docs/README_hackathon.md`](docs/README_hackathon.md).
