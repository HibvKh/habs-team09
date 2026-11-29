"""Équipe 09 · calcul sur le serveur HABS (ou en local).

Pour chaque participant d'une tranche : découpe repos + vidéos (src/donnees.py), calcule
les mesures de chaque segment, et écrit une ligne par segment dans un fichier .csv.

* Les mesures viennent de ``src/features_eeg.py`` (P2) et ``src/features_corps.py`` (P3).
  Tant que ces fichiers n'existent pas, seules quelques mesures de contrôle sont calculées.
* Un job dure 1 h maximum : on traite une **tranche** de participants (PREMIER → DERNIER)
  et on s'arrête proprement avant la limite. Changer la tranche, commit, push, puis
  Actions → HABS → Run workflow.

En local :  habs run --data ../data --out ./out     (dossier data hors du repo)
"""

import sys
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.donnees import charger_labels, charger_segments, lister_participants  # noqa: E402

# ---- tranche de participants à traiter (ordre alphabétique des dossiers CURATED/P*)
PREMIER = 240        # index du premier participant
DERNIER = 400        # index exclu ; fait : 0 → 80 (14 min), 80 → 240 (39 min) ; dernière : 240 → fin
LIMITE_S = 50 * 60   # on arrête de commencer de nouveaux participants après 50 min


def _mesures_controle(seg) -> dict:
    """Mesures simples, utilisées tant que P2/P3 n'ont pas livré leurs fonctions."""
    return {"gsr_moyenne": float(np.mean(seg.gsr)),
            "gsr_pente": float(np.polyfit(np.arange(seg.n_samples) / seg.fs, seg.gsr, 1)[0]),
            "resp_ecart_type": float(np.std(seg.resp))}


def _fonctions_mesures():
    """Les fonctions disponibles : celles de P2/P3 si elles existent."""
    fonctions = []
    try:
        from src.features_eeg import features_eeg
        fonctions.append(lambda s: features_eeg(s.eeg, s.fs, s.eeg_names))
    except ImportError:
        print("src/features_eeg.py absent : pas de mesures EEG")
    try:
        from src.features_corps import features_ecg, features_gsr, features_resp
        fonctions += [lambda s: features_ecg(s.ecg, s.fs),
                      lambda s: features_gsr(s.gsr, s.fs),
                      lambda s: features_resp(s.resp, s.fs)]
    except ImportError:
        print("src/features_corps.py absent : mesures de contrôle seulement")
        fonctions.append(_mesures_controle)
    return fonctions


def process(data_dir: Path, out_dir: Path) -> None:
    # NeuroKit2 écrit des milliers d'avertissements (« Too few peaks »…) qui noient le log
    # et cachent la progression : on les coupe. Les mesures ratées restent NaN.
    warnings.filterwarnings("ignore")
    sys.stdout.reconfigure(line_buffering=True)   # chaque print arrive tout de suite au log
    debut = time.time()
    labels = charger_labels(data_dir)
    participants = lister_participants(data_dir)[PREMIER:DERNIER]
    fonctions = _fonctions_mesures()
    print(f"{len(participants)} participants dans la tranche {PREMIER}-{DERNIER}")

    lignes, erreurs = [], []
    for i, pid in enumerate(participants):
        if time.time() - debut > LIMITE_S:
            print(f"limite de temps : arrêt avant {pid}")
            erreurs.append({"participant_id": pid, "erreur": "non traité (temps)"})
            continue
        try:
            for seg in charger_segments(pid, data_dir, labels):
                ligne = {"participant_id": pid, "day": seg.day, "kind": seg.kind,
                         "marker_id": seg.marker_id, "video": seg.video,
                         "onset_s": seg.onset_s, "valence": seg.valence,
                         "arousal": seg.arousal, "emotion": seg.emotion}
                for f in fonctions:
                    try:
                        ligne.update(f(seg))
                    except Exception as e:  # une mesure ratée ne doit pas tout arrêter
                        ligne[f"erreur_{len(ligne)}"] = repr(e)[:200]
                lignes.append(ligne)
        except Exception as e:
            traceback.print_exc()
            erreurs.append({"participant_id": pid, "erreur": repr(e)[:300]})
        print(f"[{i + 1}/{len(participants)}] {pid} ok · {time.time() - debut:.0f} s", flush=True)

    nom = f"features_{PREMIER:03d}_{DERNIER:03d}"
    pd.DataFrame(lignes).to_csv(Path(out_dir) / f"{nom}.csv", index=False)
    pd.DataFrame(erreurs, columns=["participant_id", "erreur"]).to_csv(
        Path(out_dir) / f"{nom}_erreurs.csv", index=False)
    print(f"écrit {nom}.csv ({len(lignes)} lignes, {len(erreurs)} erreurs) "
          f"en {time.time() - debut:.0f} s")
