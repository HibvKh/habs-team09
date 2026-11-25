"""P1 · Données et découpage.

Lit les enregistrements d'un participant et les découpe en morceaux (« segments ») :

* un segment par **vidéo** notée dans ``labels_train.csv`` ;
* un segment de **repos yeux ouverts** par jour (30 s « repos calme sans clignements
  des yeux, ni mouvements », au début de l'enregistrement de repos).

Chaque vidéo est rattachée au repos **du même jour**. Les jours publiés varient selon les
participants (ex. P004 n'a que le jour 2) : on part des fichiers présents, pas des labels.

Usage ::

    from src.donnees import charger_labels, charger_segments
    labels = charger_labels(DATA_DIR)
    segments = charger_segments("P001", DATA_DIR, labels)

Unités renvoyées : EEG en µV, ECG en mV (unité de l'en-tête), respiration en unité
arbitraire, GSR en µS (même conversion que ``starting_notebooks/bdf_loader.py``).
Les données de regard et de pupille ne sont pas lues (exclues du projet).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import pyedflib

# Les enregistrements bruts.
SOURCE = "CURATED"
# Instruction du repos yeux ouverts dans _metadata.json.
REPOS_YEUX_OUVERTS = "repos calme sans clignements des yeux, ni mouvements"
REPOS_YEUX_FERMES = "repos calme yeux fermes"
# MNE convertit tout en volts ; on revient à l'unité de l'en-tête BDF.
VERS_UNITE = {"V": 1.0, "mV": 1e3, "uV": 1e6, "µV": 1e6, "μV": 1e6, "nV": 1e9}
CANAUX_CORPS = ("ECG", "Resp", "GSR")
# Débordement accepté entre les temps du metadata et les bornes du fichier.
TOLERANCE_S = 0.05
COLONNES_LABELS = ["rating_valence", "rating_arousal", "final_emotion_label"]


def uV_to_uS(voltage, calibration_table=None):
    """GSR : microvolts → microsiemens (copie de starting_notebooks/bdf_loader.py)."""
    if calibration_table is None:
        calibration_table = {
            "voltage_reading": [-2.14, -1.99755, -1.59528, 0.0167, 1.70074, 2.00199],
            "resistance": [1000, 500, 250, 125, 50, 25],
        }
    resistance = np.interp(np.asarray(voltage) / 1e6,
                           calibration_table["voltage_reading"],
                           calibration_table["resistance"])
    return 1000 / resistance


@dataclass
class Segment:
    """Un morceau de signal : une vidéo, ou le repos d'un jour."""

    participant_id: str
    day: int
    kind: str                     # "video" ou "repos"
    onset_s: float                # début, temps de la séance (metadata)
    duration_s: float
    fs: float                     # fréquence d'échantillonnage (Hz)
    eeg: np.ndarray               # (64, n) en µV
    eeg_names: list[str]
    ecg: np.ndarray               # (n,) en mV
    resp: np.ndarray              # (n,) unité arbitraire
    gsr: np.ndarray               # (n,) en µS
    marker_id: int | None = None
    video: str | None = None
    valence: float = np.nan
    arousal: float = np.nan
    emotion: str | None = None
    info: dict = field(default_factory=dict)

    @property
    def n_samples(self) -> int:
        return self.ecg.shape[0]


# --------------------------------------------------------------------------- labels

def charger_labels(data_dir: Path) -> pd.DataFrame:
    """labels_train.csv avec TESTSUBJECT lu comme valeur manquante."""
    chemin = Path(data_dir) / "labels_train.csv"
    if not chemin.is_file():  # ex. le dossier sample/ du repo n'a pas les labels
        print(f"{chemin} absent : aucune vidéo notée")
        return pd.DataFrame(columns=["participant_id", "day", "start_marker", *COLONNES_LABELS])
    return pd.read_csv(chemin, na_values=["TESTSUBJECT"], low_memory=False)


def lister_jours(participant_id: str, data_dir: Path, source: str = SOURCE) -> list[int]:
    """Jours publiés pour ce participant (ceux qui ont un _metadata.json)."""
    dossier = Path(data_dir) / source / participant_id
    return sorted(int(p.name.split("_day-")[1].split("_")[0])
                  for p in dossier.glob(f"{participant_id}_day-*_metadata.json"))


def lister_participants(data_dir: Path, source: str = SOURCE) -> list[str]:
    return sorted(p.name for p in (Path(data_dir) / source).glob("P*") if p.is_dir())


# --------------------------------------------------------------------------- lecture

class _Enregistrement:
    """Un fichier .bdf, lu une seule fois : EEG + ECG + Resp + GSR, sans le regard."""

    def __init__(self, bdf: Path, n_samples: int):
        raw = mne.io.read_raw_bdf(bdf, preload=False, verbose="ERROR")
        with pyedflib.EdfReader(str(bdf)) as f:
            unites = dict(zip(f.getSignalLabels(),
                              (f.getPhysicalDimension(i) for i in range(f.signals_in_file))))
        carte = json.loads(bdf.with_suffix(".record_map").read_text(encoding="utf-8"))
        self.eeg_names = _canaux_eeg(carte, raw.ch_names)
        noms = self.eeg_names + list(CANAUX_CORPS)
        # MNE complète le dernier bloc du fichier : on garde les n_samples réels.
        data = raw.get_data(picks=noms)[:, :n_samples]
        for i, nom in enumerate(noms):
            data[i] *= VERS_UNITE.get(unites[nom], 1.0)
        n_eeg = len(self.eeg_names)
        self.fs = float(raw.info["sfreq"])
        self.eeg = data[:n_eeg].astype(np.float32)
        self.ecg = data[n_eeg]
        self.resp = data[n_eeg + 1]
        self.gsr = uV_to_uS(data[n_eeg + 2])      # µV → µS
        self.n_samples = n_samples

    def couper(self, debut_s: float, duree_s: float):
        """Échantillons [debut_s, debut_s + duree_s[ ; debut_s relatif au fichier."""
        n = int(round(duree_s * self.fs))
        i0 = int(round(debut_s * self.fs))
        tol = int(TOLERANCE_S * self.fs)
        # Les bornes du metadata peuvent déborder du fichier d'une milliseconde.
        if -tol <= i0 < 0:
            i0 = 0
        if self.n_samples < i0 + n <= self.n_samples + tol:
            i0 = self.n_samples - n
        i1 = i0 + n
        if i0 < 0 or i1 > self.n_samples:
            return None
        return (self.eeg[:, i0:i1], self.ecg[i0:i1], self.resp[i0:i1], self.gsr[i0:i1])


def _canaux_eeg(carte: dict, ch_names: list[str]) -> list[str]:
    """Noms des 64 électrodes, d'après le .record_map (modalité EEG)."""
    for flux in carte["stream_map"].values():
        for spec in flux.values():
            corr = spec.get("correction", {}) if isinstance(spec, dict) else {}
            if str(corr.get("RecordType", "")).upper() == "EEG":
                if "channel_ranges" in spec:
                    a, b = spec["channel_ranges"]
                    idx = range(int(a), int(b) + 1)
                else:
                    idx = spec["channel_indices"]
                return [ch_names[i] for i in idx]
    raise ValueError("pas de canaux EEG dans le record_map")


# --------------------------------------------------------------------------- découpage

def charger_segments(participant_id: str, data_dir: Path, labels: pd.DataFrame | None = None,
                     source: str = SOURCE, jours: list[int] | None = None,
                     garder_non_notees: bool = False,
                     repos: str = REPOS_YEUX_OUVERTS) -> list[Segment]:
    """Tous les segments (repos + vidéos) d'un participant, jour par jour.

    * ``labels`` : table de ``charger_labels`` ; si None, elle est lue dans ``data_dir``.
    * ``garder_non_notees`` : garder aussi les vidéos absentes de labels_train.csv.
    * ``repos`` : instruction du repos à prendre (yeux ouverts par défaut).
    """
    data_dir = Path(data_dir)
    if labels is None:
        labels = charger_labels(data_dir)
    lab_p = labels[labels["participant_id"] == participant_id]
    lab_sans_jour = lab_p[lab_p["day"].isna()]
    deja_utilisees: set = set()

    segments: list[Segment] = []
    for day in (jours or lister_jours(participant_id, data_dir, source)):
        dossier = data_dir / source / participant_id
        meta = json.loads((dossier / f"{participant_id}_day-{day}_metadata.json")
                          .read_text(encoding="utf-8"))
        events = pd.DataFrame(meta["events"])
        segs = meta["dataset_export"]["segments"]
        if any(t not in segs or not (dossier / segs[t]["file"]).is_file()
               for t in ("resting-state", "emotion-video")):
            print(f"  {participant_id} jour {day} : repos ou vidéos absents, ignoré")
            continue

        # ---- repos du jour
        info_r = segs["resting-state"]
        rec = _Enregistrement(dossier / info_r["file"], info_r["n_samples"])
        ev_r = events[events["instruction_text"] == repos]
        if ev_r.empty:
            print(f"  {participant_id} jour {day} : pas d'événement '{repos}', ignoré")
            continue
        ev_r = ev_r.iloc[0]
        morceau = rec.couper(ev_r["onset_s"] - info_r["metadata_time_origin_s"], ev_r["duration_s"])
        if morceau is None:
            print(f"  {participant_id} jour {day} : repos hors du fichier, ignoré")
            continue
        segments.append(Segment(participant_id, day, "repos", float(ev_r["onset_s"]),
                                float(ev_r["duration_s"]), rec.fs, *morceau[:1],
                                rec.eeg_names, *morceau[1:],
                                info={"instruction": repos}))
        del rec

        # ---- vidéos du jour, avec leurs notes
        info_v = segs["emotion-video"]
        rec = _Enregistrement(dossier / info_v["file"], info_v["n_samples"])
        videos = events[events["trial_type"] == "emotion_video"]
        lab_j = lab_p[lab_p["day"] == day].set_index("start_marker")
        n_hors = n_sans_note = 0
        for _, ev in videos.iterrows():
            note = lab_j.loc[ev["marker_id"]] if ev["marker_id"] in lab_j.index else None
            if note is not None and isinstance(note, pd.DataFrame):
                note = note.iloc[0]
            if note is None:
                # Certaines lignes de labels n'ont pas de jour (ex. P042, P103) : on les
                # rattache par marqueur ET nom de vidéo, chaque ligne une seule fois.
                cand = lab_sans_jour[(lab_sans_jour["start_marker"] == ev["marker_id"])
                                     & (lab_sans_jour["video"] == ev["media_file"])
                                     & ~lab_sans_jour.index.isin(deja_utilisees)]
                if len(cand):
                    note = cand.iloc[0]
                    deja_utilisees.add(cand.index[0])
            if note is None or pd.isna(note["rating_valence"]):
                n_sans_note += 1
                if not garder_non_notees:
                    continue
            morceau = rec.couper(ev["onset_s"] - info_v["metadata_time_origin_s"], ev["duration_s"])
            if morceau is None:
                n_hors += 1
                continue
            segments.append(Segment(
                participant_id, day, "video", float(ev["onset_s"]), float(ev["duration_s"]),
                rec.fs, morceau[0], rec.eeg_names, *morceau[1:],
                marker_id=int(ev["marker_id"]), video=ev["media_file"],
                valence=float(note["rating_valence"]) if note is not None else np.nan,
                arousal=float(note["rating_arousal"]) if note is not None else np.nan,
                emotion=note["final_emotion_label"] if note is not None else None))
        del rec
        n_ok = sum(s.kind == "video" and s.day == day for s in segments)
        print(f"  {participant_id} jour {day} : {n_ok} vidéos gardées "
              f"({n_sans_note} sans note dans labels_train, {n_hors} hors du fichier)")
    return segments


def resume(segments: list[Segment]) -> pd.DataFrame:
    """Une ligne par segment, sans les signaux (pour vérifier rapidement)."""
    return pd.DataFrame([{
        "participant_id": s.participant_id, "day": s.day, "kind": s.kind,
        "marker_id": s.marker_id, "video": s.video, "onset_s": s.onset_s,
        "duration_s": s.duration_s, "n_samples": s.n_samples,
        "valence": s.valence, "arousal": s.arousal, "emotion": s.emotion,
    } for s in segments])
