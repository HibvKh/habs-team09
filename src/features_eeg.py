"""P2 · Mesures EEG pour un segment (repos ou vidéo).

Appelé par process.py et par les notebooks :

    feats = features_eeg(seg.eeg, seg.fs, seg.eeg_names)   # -> dict {nom: float}

Le même appel marche sur le repos de 30 s et sur les vidéos de 10 s : la version
« personnalisée » se fait ensuite par différence (vidéo − repos du même jour).

Étapes, dans l'ordre :

1. Nettoyage : on enlève le décalage continu de chaque électrode, on repère les
   électrodes mortes (plates) ou saturées, et on les écarte.
2. Référence moyenne : l'EEG BioSemi n'a pas de référence fixe, on soustrait à
   chaque instant la moyenne des bonnes électrodes.
3. Filtre passe-bande 1-40 Hz (Butterworth ordre 4, aller-retour : pas de décalage).
4. Spectre de puissance par Welch (fenêtres de 2 s, 50 % de recouvrement,
   résolution 0,5 Hz : 9 fenêtres sur 10 s de vidéo, 29 sur 30 s de repos).
5. Mesures :
   * puissance absolue (log10 µV²/Hz × Hz) et relative (part du total 1-40 Hz)
     dans delta 1-4, theta 4-8, alpha 8-13, bêta 13-30 Hz, moyennées sur les
     bonnes électrodes ;
   * asymétrie alpha frontale = ln(alpha F4) − ln(alpha F3) (et F8/F7) :
     positif = plus d'alpha à droite = moins d'activité à droite, associé dans la
     littérature à une valence plus positive / approche ;
   * alpha postérieur (O1, Oz, O2, PO7, PO8, Pz), theta frontal (Fz, FCz),
     rapport theta/bêta ;
   * nombre d'électrodes écartées (contrôle qualité).

Si le segment est inutilisable, toutes les mesures valent NaN au lieu de lever
une erreur : un segment raté ne doit pas faire planter un job du serveur.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt, welch

BANDES = {"delta": (1.0, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 13.0), "beta": (13.0, 30.0)}
FILTRE_HZ = (1.0, 40.0)
FENETRE_S = 2.0

FRONTALES_THETA = ["Fz", "FCz"]
POSTERIEURES_ALPHA = ["O1", "Oz", "O2", "PO7", "PO8", "Pz"]
PAIRES_ASYMETRIE = {"asym_alpha_F4F3": ("F4", "F3"), "asym_alpha_F8F7": ("F8", "F7")}

# Seuils pour écarter une électrode (sur le signal centré, avant filtrage fin)
ECART_TYPE_MIN_UV = 0.5     # en dessous : électrode plate / débranchée
ECART_TYPE_MAX_UV = 500.0   # au-dessus : saturation, électrode qui décroche
FACTEUR_MEDIANE = 6.0       # ou > 6 × l'écart-type médian des électrodes


def noms_features() -> list[str]:
    """Liste fixe des colonnes renvoyées (même ordre pour tous les segments)."""
    noms = []
    for b in BANDES:
        noms += [f"eeg_{b}_log", f"eeg_{b}_rel"]
    noms += list(PAIRES_ASYMETRIE)
    noms += ["eeg_alpha_posterieur_log", "eeg_theta_frontal_log", "eeg_theta_beta_ratio",
             "eeg_n_electrodes_ecartees"]
    return noms


def _vide(n_ecartees: float = np.nan) -> dict:
    d = {k: np.nan for k in noms_features()}
    d["eeg_n_electrodes_ecartees"] = float(n_ecartees)
    return d


def _index(eeg_names: list[str]) -> dict[str, int]:
    """Nom d'électrode (insensible à la casse) -> numéro de ligne."""
    return {str(n).strip().upper(): i for i, n in enumerate(eeg_names)}


def electrodes_ecartees(eeg: np.ndarray) -> np.ndarray:
    """Masque booléen des électrodes plates, saturées ou contenant des NaN."""
    eeg = np.asarray(eeg, dtype=float)
    mauvais = ~np.isfinite(eeg).all(axis=1)
    sd = np.nanstd(eeg, axis=1)
    sd_med = np.nanmedian(sd[~mauvais]) if (~mauvais).any() else np.nan
    mauvais |= sd < ECART_TYPE_MIN_UV
    mauvais |= sd > ECART_TYPE_MAX_UV
    if np.isfinite(sd_med) and sd_med > 0:
        mauvais |= sd > FACTEUR_MEDIANE * sd_med
    return mauvais


def pretraiter_eeg(eeg: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Centre, écarte les mauvaises électrodes, référence moyenne, filtre 1-40 Hz.

    Renvoie (eeg_propre, mauvais). Les lignes des électrodes écartées sont à NaN.
    """
    eeg = np.asarray(eeg, dtype=float)
    eeg = eeg - np.nanmean(eeg, axis=1, keepdims=True)          # enlève le gros offset BioSemi
    # Pré-filtre large pour juger les électrodes sans être gêné par la dérive lente
    sos_large = butter(2, 0.5, btype="highpass", fs=fs, output="sos")
    propre = np.where(np.isfinite(eeg), eeg, 0.0)
    juge = sosfiltfilt(sos_large, propre, axis=1)
    juge[~np.isfinite(eeg).all(axis=1)] = np.nan
    mauvais = electrodes_ecartees(juge)

    out = np.full_like(eeg, np.nan)
    if (~mauvais).sum() < 2:
        return out, mauvais
    bons = propre[~mauvais]
    bons = bons - bons.mean(axis=0, keepdims=True)              # référence moyenne
    sos = butter(4, FILTRE_HZ, btype="bandpass", fs=fs, output="sos")
    out[~mauvais] = sosfiltfilt(sos, bons, axis=1)
    return out, mauvais


def spectre(eeg_propre: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Densité spectrale (Welch) de chaque électrode : (freqs, psd [n_elec × n_freqs], µV²/Hz)."""
    nperseg = int(min(FENETRE_S * fs, eeg_propre.shape[1]))
    freqs, psd = welch(np.nan_to_num(eeg_propre), fs=fs, nperseg=nperseg,
                       noverlap=nperseg // 2, axis=1)
    psd[~np.isfinite(eeg_propre).all(axis=1)] = np.nan
    return freqs, psd


def _puissance_bande(freqs: np.ndarray, psd: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Puissance dans [lo, hi[ pour chaque électrode (somme × pas de fréquence, µV²)."""
    m = (freqs >= lo) & (freqs < hi)
    df = freqs[1] - freqs[0]
    return psd[:, m].sum(axis=1) * df


def _moyenne_electrodes(valeurs: np.ndarray, idx: dict[str, int], noms: list[str]) -> float:
    lignes = [idx[n.upper()] for n in noms if n.upper() in idx]
    v = valeurs[lignes] if lignes else np.array([])
    v = v[np.isfinite(v)]
    return float(np.mean(v)) if v.size else np.nan


def features_eeg(eeg: np.ndarray, fs: float, eeg_names: list[str]) -> dict:
    """Mesures EEG d'un segment.

    eeg       : tableau (64 × n échantillons), en µV, brut (non filtré)
    fs        : fréquence d'échantillonnage (1000 Hz)
    eeg_names : noms des électrodes, dans l'ordre des lignes (« Fz », « F3 », …)
    """
    try:
        eeg = np.asarray(eeg, dtype=float)
        if eeg.ndim != 2 or eeg.shape[1] < 2 * fs:      # moins de 2 s : pas de spectre fiable
            return _vide()
        propre, mauvais = pretraiter_eeg(eeg, fs)
        if (~mauvais).sum() < 2:
            return _vide(mauvais.sum())

        freqs, psd = spectre(propre, fs)
        idx = _index(eeg_names)
        total = _puissance_bande(freqs, psd, *FILTRE_HZ)
        p = {b: _puissance_bande(freqs, psd, lo, hi) for b, (lo, hi) in BANDES.items()}

        out = {}
        with np.errstate(divide="ignore", invalid="ignore"):
            for b, pb in p.items():
                # moyenne des log sur les électrodes (moins sensible à une électrode bruyante)
                out[f"eeg_{b}_log"] = float(np.nanmean(np.log10(pb)))
                out[f"eeg_{b}_rel"] = float(np.nanmean(pb / total))

            for nom, (droite, gauche) in PAIRES_ASYMETRIE.items():
                d, g = idx.get(droite.upper()), idx.get(gauche.upper())
                if d is None or g is None or mauvais[d] or mauvais[g]:
                    out[nom] = np.nan
                else:
                    out[nom] = float(np.log(p["alpha"][d]) - np.log(p["alpha"][g]))

            out["eeg_alpha_posterieur_log"] = _moyenne_electrodes(np.log10(p["alpha"]), idx, POSTERIEURES_ALPHA)
            out["eeg_theta_frontal_log"] = _moyenne_electrodes(np.log10(p["theta"]), idx, FRONTALES_THETA)
            out["eeg_theta_beta_ratio"] = float(np.nanmean(p["theta"] / p["beta"]))
        out["eeg_n_electrodes_ecartees"] = float(mauvais.sum())
        return {k: out.get(k, np.nan) for k in noms_features()}
    except Exception:
        return _vide()


# --------------------------------------------------------------------------
# Test rapide sans données : python -m src.features_eeg
# --------------------------------------------------------------------------
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    fs, n = 1000, 10_000
    noms = ["Fp1", "F3", "F4", "F7", "F8", "Fz", "FCz", "Cz", "Pz", "O1", "Oz", "O2"]
    t = np.arange(n) / fs
    eeg = rng.normal(0, 10, (len(noms), n)) + 20_000.0           # bruit + gros offset BioSemi
    eeg += 5 * t                                                 # dérive lente
    eeg[noms.index("F4")] += 30 * np.sin(2 * np.pi * 10 * t)     # plus d'alpha à droite
    eeg[noms.index("F3")] += 10 * np.sin(2 * np.pi * 10 * t)
    eeg[noms.index("Cz")] = 20_000.0                             # électrode plate
    f = features_eeg(eeg, fs, noms)
    for k, v in f.items():
        print(f"{k:28s} {v: .3f}")
    assert f["asym_alpha_F4F3"] > 0, "l'asymétrie devrait être positive (plus d'alpha à droite)"
    assert f["eeg_n_electrodes_ecartees"] == 1
    print("OK")
