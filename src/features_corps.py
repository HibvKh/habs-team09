
import numpy as np
import neurokit2 as nk
import warnings


def _preparer_signal(signal, fs, duree_min=10):
    """Vérifie qu'un signal est exploitable."""
    x = np.asarray(signal, dtype=float).flatten()

    if not np.isfinite(fs) or fs <= 0:
        return None

    if len(x) / fs < duree_min:
        return None

    if not np.all(np.isfinite(x)):
        return None

    if np.std(x) == 0:
        return None

    return x


def features_ecg(signal, fs):
    """Fréquence cardiaque et variabilité RR."""
    resultats = {
        "ecg_hr_mean": np.nan,
        "ecg_rmssd": np.nan,
        "ecg_sdnn": np.nan,
    }

    x = _preparer_signal(signal, fs, duree_min=10)
    if x is None:
        return resultats

    try:
        processed, info = nk.ecg_process(
            x, sampling_rate=fs
        )

        peaks = np.asarray(info["ECG_R_Peaks"])
        rr = np.diff(peaks) / fs * 1000

        if len(rr) < 2:
            return resultats

        if not np.all(np.isfinite(rr)):
            return resultats

        if np.any(rr <= 0):
            return resultats

        resultats["ecg_hr_mean"] = float(
            60000 / np.mean(rr)
        )

        # Mesures HRV uniquement pour des
        # segments d'au moins 8 secondes (les vidéos durent 10 s).
        if len(x) / fs >= 8 and len(rr) >= 3:
            resultats["ecg_rmssd"] = float(
                np.sqrt(np.mean(np.diff(rr) ** 2))
            )

            resultats["ecg_sdnn"] = float(
                np.std(rr, ddof=1)
            )

    except Exception as e:
        warnings.warn(f"ECG non exploitable : {e}")

    return resultats


def features_gsr(signal, fs):
    """Niveau tonique et réponses électrodermales."""
    resultats = {
        "gsr_tonic_mean": np.nan,
        "gsr_peaks_count": np.nan,
        "gsr_peaks_amplitude": np.nan,
    }

    x = _preparer_signal(signal, fs, duree_min=10)
    if x is None:
        return resultats

    try:
        processed, info = nk.eda_process(
            x, sampling_rate=fs
        )

        tonic = processed["EDA_Tonic"].to_numpy()

        if np.any(np.isfinite(tonic)):
            resultats["gsr_tonic_mean"] = float(
                np.nanmean(tonic)
            )

        peaks = np.asarray(info["SCR_Peaks"])
        amplitudes = np.asarray(info["SCR_Amplitude"])

        resultats["gsr_peaks_count"] = int(
            len(peaks)
        )

        resultats["gsr_peaks_amplitude"] = (
            float(np.nanmean(amplitudes))
            if len(amplitudes) > 0
            and np.any(np.isfinite(amplitudes))
            else 0.0
        )

    except Exception as e:
        warnings.warn(f"GSR non exploitable : {e}")

    return resultats


def features_resp(signal, fs):
    """Fréquence et variabilité respiratoires."""
    resultats = {
        "resp_rate_mean": np.nan,
        "resp_rate_std": np.nan,
        # Amplitude (écart-type du signal nettoyé) : marche même sur 10 s,
        # alors que le rythme demande plusieurs respirations complètes.
        "resp_amplitude": np.nan,
    }

    x = _preparer_signal(signal, fs, duree_min=8)
    if x is None:
        return resultats

    try:
        processed, info = nk.rsp_process(
            x, sampling_rate=fs
        )

        resultats["resp_amplitude"] = float(np.std(processed["RSP_Clean"]))

        rate = processed["RSP_Rate"].to_numpy()
        rate = rate[np.isfinite(rate)]

        if len(rate) > 0:
            resultats["resp_rate_mean"] = float(
                np.mean(rate)
            )

            resultats["resp_rate_std"] = float(
                np.std(rate)
            )

    except Exception as e:
        warnings.warn(
            f"Respiration non exploitable : {e}"
        )

    return resultats
