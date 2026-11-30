"""P4 · Modèles, comparaisons et figures.

Question : les signaux physiologiques prédisent-ils la valence / l'arousal chez des
personnes jamais vues, et la version « personnalisée » (vidéo − repos du même jour)
fait-elle mieux que la version brute ?

Protocole (identique pour toutes les comparaisons) :

* cible binaire : note > médiane (médiane calculée sur les participants d'entraînement
  de chaque pli) ; valence et arousal séparément ;
* validation croisée **GroupKFold à 5 plis par participant** : aucun participant n'est
  à la fois en entraînement et en test. Les mêmes 5 plis servent pour tous les modèles,
  donc les comparaisons sont appariées pli par pli ;
* 3 groupes de signaux (EEG, corps, EEG + corps) × 2 versions (brut, delta) ×
  3 modèles (régression logistique, Random Forest, LightGBM) ;
* les valeurs manquantes sont remplacées par la médiane **des données d'entraînement
  du pli** (dans le Pipeline), LightGBM les gère lui-même ;
* score principal : ROC AUC (0,5 = hasard), plus l'exactitude équilibrée ;
* niveau du hasard : on mélange les notes entre participants (permutations) et on
  refait toute la validation croisée ; le 95e centile donne le seuil « mieux que le hasard ».

Usage ::

    python -m src.modeles ../data/resultats              # ~10 min, écrit resultats/ et figures/
    python -m src.modeles ../data/resultats --figures    # refait seulement les figures
    python -m src.modeles ../data/resultats --controles  # seulement resultats/variance_personne.csv
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.assembler import CORPS, EEG, charger_tableau, colonnes  # noqa: E402

RACINE = Path(__file__).resolve().parents[1]
GRAINE = 0
N_PLIS = 5
CIBLES = ["valence", "arousal"]
GROUPES = ["eeg", "corps", "eeg+corps"]
VERSIONS = ["brut", "delta"]
NOMS_GROUPES = {"eeg": "EEG seul", "corps": "Corps seul", "eeg+corps": "EEG + corps"}
NOMS_MODELES = {"logistique": "Régression logistique", "random_forest": "Random Forest",
                "lightgbm": "LightGBM"}
# Couleurs : bleu = brut, orange = personnalisé (slots 1 et 2 de la palette de référence).
COULEURS = {"brut": "#2a78d6", "delta": "#eb6834"}


def modeles() -> dict:
    from lightgbm import LGBMClassifier
    return {
        "logistique": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                    LogisticRegression(max_iter=2000, class_weight="balanced")),
        "random_forest": make_pipeline(SimpleImputer(strategy="median"),
                                       RandomForestClassifier(n_estimators=300, min_samples_leaf=20,
                                                              class_weight="balanced", n_jobs=-1,
                                                              random_state=GRAINE)),
        "lightgbm": LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15,
                                   min_child_samples=50, subsample=0.8, subsample_freq=1,
                                   colsample_bytree=0.8, class_weight="balanced",
                                   random_state=GRAINE, verbose=-1, n_jobs=-1),
    }


def plis(tab: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    """Les 5 plis par participant, mélangés une fois (graine fixe), communs à tout."""
    gkf = GroupKFold(n_splits=N_PLIS, shuffle=True, random_state=GRAINE)
    return list(gkf.split(tab, groups=tab["participant_id"]))


def _binaire(y: np.ndarray, tr: np.ndarray) -> np.ndarray:
    return (y > np.median(y[tr])).astype(int)


def evaluer(tab, cible, cols, modele, decoupage, y=None) -> list[dict]:
    """Validation croisée d'un modèle : un dict de scores par pli."""
    X = tab[cols].to_numpy(dtype=float)
    y = tab[cible].to_numpy(dtype=float) if y is None else y
    scores = []
    for k, (tr, te) in enumerate(decoupage):
        yb = _binaire(y, tr)
        m = clone(modele).fit(X[tr], yb[tr])
        p = m.predict_proba(X[te])[:, 1]
        scores.append({"pli": k, "auc": roc_auc_score(yb[te], p),
                       "bal_acc": balanced_accuracy_score(yb[te], (p > 0.5).astype(int))})
    return scores


def comparer_tout(tab: pd.DataFrame) -> pd.DataFrame:
    """Toutes les comparaisons : une ligne par (cible, groupe, version, modèle, pli)."""
    decoupage, lignes = plis(tab), []
    for cible in CIBLES:
        for groupe in GROUPES:
            for version in VERSIONS:
                for nom, modele in modeles().items():
                    t = time.time()
                    for s in evaluer(tab, cible, colonnes(groupe, version), modele, decoupage):
                        lignes.append({"cible": cible, "groupe": groupe, "version": version,
                                       "modele": nom, **s})
                    auc = np.mean([l["auc"] for l in lignes[-N_PLIS:]])
                    print(f"{cible:8s} {groupe:10s} {version:6s} {nom:14s} AUC {auc:.3f} "
                          f"({time.time() - t:.0f} s)", flush=True)
    return pd.DataFrame(lignes)


def niveau_hasard(tab: pd.DataFrame, n_perm: int = 100) -> pd.DataFrame:
    """AUC obtenues quand les notes sont mélangées entre participants (régression logistique,
    EEG + corps, delta). Le 95e centile = seuil au-dessus duquel un score bat le hasard."""
    decoupage, rng, lignes = plis(tab), np.random.default_rng(GRAINE), []
    modele = modeles()["logistique"]
    for cible in CIBLES:
        y = tab[cible].to_numpy(dtype=float)
        for i in range(n_perm):
            s = evaluer(tab, cible, colonnes("eeg+corps", "delta"), modele, decoupage,
                        y=rng.permutation(y))
            lignes.append({"cible": cible, "perm": i, "auc": np.mean([d["auc"] for d in s])})
    return pd.DataFrame(lignes)


def resumer(scores: pd.DataFrame) -> pd.DataFrame:
    """Moyenne ± écart-type sur les plis, et gain moyen delta − brut (apparié par pli)."""
    r = (scores.groupby(["cible", "groupe", "version", "modele"])
         .agg(auc=("auc", "mean"), auc_sd=("auc", "std"), bal_acc=("bal_acc", "mean"))
         .reset_index())
    p = scores.pivot_table(index=["cible", "groupe", "modele", "pli"], columns="version",
                           values="auc").reset_index()
    p["gain"] = p["delta"] - p["brut"]
    g = p.groupby(["cible", "groupe", "modele"]).agg(
        gain_delta=("gain", "mean"), plis_delta_meilleur=("gain", lambda x: int((x > 0).sum())))
    return r.merge(g.reset_index(), on=["cible", "groupe", "modele"])


def part_variance_personne(tab: pd.DataFrame) -> pd.DataFrame:
    """Contrôle : quelle part de la variance vient de « qui est la personne » ?

    Part = η² d'une ANOVA à un facteur « participant » : somme des carrés entre participants
    / somme des carrés totale (chaque vidéo compte autant). Pour chaque mesure en version
    brute et personnalisée (delta), et pour les notes. Si la soustraction du repos retirait
    les différences entre personnes, la part devrait fortement baisser de « brut » à « delta »."""
    def part(col: str) -> float:
        x = tab[["participant_id", col]].dropna()
        moyenne_personne = x.groupby("participant_id")[col].transform("mean")
        return float(((moyenne_personne - x[col].mean()) ** 2).sum()
                     / ((x[col] - x[col].mean()) ** 2).sum())

    lignes = [{"variable": c, "version": v, "part_personne": part(col)}
              for c in EEG + CORPS for v, col in (("brut", c), ("delta", c + "_delta"))]
    lignes += [{"variable": c, "version": "note", "part_personne": part(c)} for c in CIBLES]
    return pd.DataFrame(lignes)


# --------------------------------------------------------------------------- figures

def figure_1(scores: pd.DataFrame, hasard: pd.DataFrame, chemin: Path) -> None:
    """Brut vs personnalisé, par groupe de signaux, modèle et cible."""
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), sharey=True)
    x = np.arange(len(GROUPES))
    larg = 0.36
    for i, cible in enumerate(CIBLES):
        seuil = hasard.loc[hasard.cible == cible, "auc"].quantile(0.95)
        for j, nom in enumerate(NOMS_MODELES):
            ax = axes[i, j]
            ax.axhspan(0.5 - (seuil - 0.5), seuil, color="#9aa5b1", alpha=0.18, lw=0)
            ax.axhline(0.5, color="#6b7280", lw=1, ls="--")
            for v, version in enumerate(VERSIONS):
                s = scores[(scores.cible == cible) & (scores.modele == nom) & (scores.version == version)]
                m = s.groupby("groupe")["auc"].agg(["mean", "std"]).reindex(GROUPES)
                pos = x + (v - 0.5) * (larg + 0.03)
                ax.bar(pos, m["mean"] - 0.45, larg, bottom=0.45, color=COULEURS[version],
                       label="Brut" if version == "brut" else "Personnalisé (vidéo − repos)")
                ax.errorbar(pos, m["mean"], yerr=m["std"], fmt="none", ecolor="#374151",
                            elinewidth=1, capsize=3)
                for xx, val, sd in zip(pos, m["mean"], m["std"]):
                    ax.text(xx, val + sd + 0.002, f"{val:.3f}", ha="center",
                            va="bottom", fontsize=7.5, color="#374151")
            ax.set_xticks(x, [NOMS_GROUPES[g] for g in GROUPES])
            ax.set_ylim(0.45, 0.57)
            ax.grid(axis="y", color="#e5e7eb", lw=0.8)
            ax.set_axisbelow(True)
            if i == 0:
                ax.set_title(NOMS_MODELES[nom], fontweight="bold")
            if j == 0:
                ax.set_ylabel(f"{cible.capitalize()}\nROC AUC (participants jamais vus)")
    h, l = axes[0, 0].get_legend_handles_labels()
    from matplotlib.patches import Patch
    h.append(Patch(color="#9aa5b1", alpha=0.35)); l.append("Hasard (95 % des permutations)")
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Figure 1 · Prédiction haut / bas (médiane) chez des participants jamais vus "
                 "(GroupKFold, 5 plis)", fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(chemin, dpi=150, bbox_inches="tight")
    plt.close(fig)


def importances_shap(tab: pd.DataFrame, version: str = "brut", n: int = 4000) -> pd.DataFrame:
    """SHAP moyen |valeur| de LightGBM (EEG + corps), entraîné sur tous les participants."""
    import shap
    cols = colonnes("eeg+corps", version)
    X = tab[cols]
    rng = np.random.default_rng(GRAINE)
    echant = X.iloc[rng.choice(len(X), size=min(n, len(X)), replace=False)]
    lignes = []
    for cible in CIBLES:
        y = tab[cible].to_numpy(dtype=float)
        yb = (y > np.median(y)).astype(int)
        m = clone(modeles()["lightgbm"]).fit(X, yb)
        sv = shap.TreeExplainer(m).shap_values(echant)
        sv = sv[1] if isinstance(sv, list) else sv
        if sv.ndim == 3:
            sv = sv[..., 1]
        # signe : corrélation entre la valeur de la mesure et son effet SHAP
        for c, imp, sens in zip(cols, np.abs(sv).mean(axis=0),
                                [pd.Series(echant[c].to_numpy()).corr(pd.Series(sv[:, k]))
                                 for k, c in enumerate(cols)]):
            lignes.append({"cible": cible, "mesure": c.removesuffix("_delta"), "shap": imp,
                           "sens": sens})
    return pd.DataFrame(lignes)


ETIQUETTES = {
    "eeg_delta_log": "EEG delta (puissance)", "eeg_delta_rel": "EEG delta (relative)",
    "eeg_theta_log": "EEG theta (puissance)", "eeg_theta_rel": "EEG theta (relative)",
    "eeg_alpha_log": "EEG alpha (puissance)", "eeg_alpha_rel": "EEG alpha (relative)",
    "eeg_beta_log": "EEG bêta (puissance)", "eeg_beta_rel": "EEG bêta (relative)",
    "asym_alpha_F4F3": "Asymétrie alpha F4−F3", "asym_alpha_F8F7": "Asymétrie alpha F8−F7",
    "eeg_alpha_posterieur_log": "Alpha postérieur", "eeg_theta_frontal_log": "Theta frontal",
    "eeg_theta_beta_ratio": "Rapport theta/bêta", "ecg_hr_mean": "Fréquence cardiaque",
    "ecg_rmssd": "Cœur RMSSD", "ecg_sdnn": "Cœur SDNN", "gsr_tonic_mean": "Peau : niveau de fond",
    "gsr_pics_par_min": "Peau : pics par minute", "gsr_peaks_amplitude": "Peau : amplitude des pics",
    "resp_amplitude": "Respiration : amplitude",
}


def figure_2(imp: pd.DataFrame, chemin: Path, n_top: int = 12) -> None:
    """Les mesures les plus utiles (SHAP), valence et arousal côte à côte."""
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    for ax, cible in zip(axes, CIBLES):
        d = imp[imp.cible == cible].nlargest(n_top, "shap").iloc[::-1]
        couleur = ["#2a78d6" if m.startswith(("eeg", "asym")) else "#1baf7a" for m in d.mesure]
        ax.barh([ETIQUETTES.get(m, m) for m in d.mesure], d.shap, color=couleur, height=0.65)
        for yy, (val, s) in enumerate(zip(d.shap, d.sens)):
            ax.text(val, yy, f"  {'↑' if s > 0 else '↓'}", va="center", fontsize=9, color="#374151")
        ax.set_title(cible.capitalize(), fontweight="bold")
        ax.set_xlabel("importance SHAP moyenne |valeur|")
        ax.grid(axis="x", color="#e5e7eb", lw=0.8)
        ax.set_axisbelow(True)
    from matplotlib.patches import Patch
    fig.legend([Patch(color="#2a78d6"), Patch(color="#1baf7a")], ["EEG", "Corps"],
               loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Figure 2 · Mesures les plus utiles au meilleur modèle (LightGBM, EEG + corps, brut)\n"
                 "↑ : une valeur plus haute pousse vers « note haute », ↓ : vers « note basse »",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(chemin, dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    dossier = Path(next((a for a in sys.argv[1:] if not a.startswith("--")), "../data/resultats"))
    sortie, figs = RACINE / "resultats", RACINE / "figures"
    sortie.mkdir(exist_ok=True)
    tab = charger_tableau(dossier)
    print(f"{len(tab)} vidéos, {tab.participant_id.nunique()} participants")

    # contrôle rapide (quelques secondes) : part de la variance due à la personne
    var = part_variance_personne(tab)
    var.to_csv(sortie / "variance_personne.csv", index=False)
    print("part de la variance due à la personne (moyenne des 20 mesures, puis notes) :")
    print(var.groupby("version")["part_personne"].mean().round(3).to_string())
    print(var[var.version == "note"].round(3).to_string(index=False))
    if "--controles" in sys.argv:
        sys.exit()

    if "--figures" in sys.argv:          # refaire seulement les figures depuis resultats/*.csv
        figure_1(pd.read_csv(sortie / "scores_plis.csv"),
                 pd.read_csv(sortie / "hasard_permutations.csv"),
                 figs / "figure1_brut_vs_personnalise.png")
        imp = importances_shap(tab, version="brut")
        imp.to_csv(sortie / "importances_shap.csv", index=False)
        figure_2(imp, figs / "figure2_shap.png")
        sys.exit()

    scores = comparer_tout(tab)
    scores.to_csv(sortie / "scores_plis.csv", index=False)
    resume = resumer(scores)
    resume.to_csv(sortie / "scores_resume.csv", index=False)

    hasard = niveau_hasard(tab)
    hasard.to_csv(sortie / "hasard_permutations.csv", index=False)
    print(hasard.groupby("cible")["auc"].describe(percentiles=[0.95]).round(3))

    figure_1(scores, hasard, figs / "figure1_brut_vs_personnalise.png")
    imp = importances_shap(tab, version="brut")
    imp.to_csv(sortie / "importances_shap.csv", index=False)
    figure_2(imp, figs / "figure2_shap.png")
    print(resume.round(3).to_string())
