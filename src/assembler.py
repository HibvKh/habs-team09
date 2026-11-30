"""P1 · Assemble les résultats du serveur en un seul tableau pour les modèles (P4).

Entrée : les fichiers ``features_000_080.csv``, ``features_080_240.csv``,
``features_240_400.csv`` écrits par process.py (une ligne par segment : repos ou vidéo).

Sortie : ``features_modele.csv``, **une ligne par vidéo notée**, avec :

* ``participant_id``, ``day``, ``marker_id``, ``video``, ``valence``, ``arousal``, ``emotion`` ;
* les mesures brutes de la vidéo (``eeg_alpha_log``, ``ecg_hr_mean``…) ;
* les mesures du repos yeux ouverts du même jour (suffixe ``_repos``) ;
* la version personnalisée = vidéo − repos du même jour (suffixe ``_delta``).

Les listes ``EEG``, ``CORPS`` donnent les colonnes de chaque groupe de signaux.

Usage ::

    python -m src.assembler ../data/resultats           # écrit features_modele.csv
    from src.assembler import charger_tableau, colonnes
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ID = ["participant_id", "day", "marker_id", "video", "onset_s", "valence", "arousal", "emotion"]

EEG = ["eeg_delta_log", "eeg_delta_rel", "eeg_theta_log", "eeg_theta_rel",
       "eeg_alpha_log", "eeg_alpha_rel", "eeg_beta_log", "eeg_beta_rel",
       "asym_alpha_F4F3", "asym_alpha_F8F7", "eeg_alpha_posterieur_log",
       "eeg_theta_frontal_log", "eeg_theta_beta_ratio"]
# Pas de rythme respiratoire : les vidéos durent 10 s (1 à 3 respirations), il est
# vide pour 99 % des vidéos. L'amplitude respiratoire le remplace.
CORPS = ["ecg_hr_mean", "ecg_rmssd", "ecg_sdnn",
         "gsr_tonic_mean", "gsr_pics_par_min", "gsr_peaks_amplitude",
         "resp_amplitude"]
CONTROLE = ["eeg_n_electrodes_ecartees"]   # qualité du signal, pas une mesure à apprendre
# Durée des segments (s) : vidéos coupées à 10 s, repos yeux ouverts de 30 s.
DUREE_S = {"video": 10.0, "repos": 30.0}


def colonnes(groupe: str = "eeg+corps", version: str = "brut") -> list[str]:
    """Colonnes d'un groupe ('eeg', 'corps', 'eeg+corps') dans une version ('brut', 'delta')."""
    base = {"eeg": EEG, "corps": CORPS, "eeg+corps": EEG + CORPS}[groupe]
    return base if version == "brut" else [c + "_delta" for c in base]


def assembler(dossier: Path) -> pd.DataFrame:
    fichiers = sorted(Path(dossier).glob("features_[0-9][0-9][0-9]_[0-9][0-9][0-9].csv"))
    if not fichiers:
        raise FileNotFoundError(f"aucun features_xxx_yyy.csv dans {dossier}")
    df = pd.concat([pd.read_csv(f) for f in fichiers], ignore_index=True)
    # Un nombre de pics dépend de la durée (30 s de repos contre 10 s de vidéo) : on le
    # ramène à un nombre par minute, sinon « vidéo − repos » compare des durées différentes.
    df["gsr_pics_par_min"] = df["gsr_peaks_count"] / df["kind"].map(DUREE_S) * 60
    mesures = EEG + CORPS + CONTROLE

    repos = df[df["kind"] == "repos"].drop_duplicates(["participant_id", "day"])
    repos = repos.set_index(["participant_id", "day"])[mesures].add_suffix("_repos")
    videos = df[df["kind"] == "video"].drop_duplicates(["participant_id", "day", "marker_id"])
    tab = videos[ID + mesures].join(repos, on=["participant_id", "day"], how="inner")
    for c in EEG + CORPS:
        tab[c + "_delta"] = tab[c] - tab[c + "_repos"]

    print(f"{len(fichiers)} fichiers · {len(tab)} vidéos notées · "
          f"{tab['participant_id'].nunique()} participants · "
          f"{len(videos) - len(tab)} vidéos sans repos du même jour (retirées)")
    return tab.reset_index(drop=True)


def charger_tableau(dossier: Path) -> pd.DataFrame:
    """Lit features_modele.csv (le crée s'il n'existe pas)."""
    chemin = Path(dossier) / "features_modele.csv"
    if not chemin.is_file():
        assembler(dossier).to_csv(chemin, index=False)
    return pd.read_csv(chemin)


if __name__ == "__main__":
    dossier = Path(sys.argv[1] if len(sys.argv) > 1 else "../data/resultats")
    tab = assembler(dossier)
    tab.to_csv(dossier / "features_modele.csv", index=False)
    print("écrit", dossier / "features_modele.csv", tab.shape)
    print("part de valeurs manquantes (delta) :")
    print(tab[colonnes("eeg+corps", "delta")].isna().mean().round(3).to_string())
