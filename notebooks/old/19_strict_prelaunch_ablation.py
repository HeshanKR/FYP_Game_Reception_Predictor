"""
19 - Strict pre-launch feature ablation + paired bootstrap (reviewer response, Nov 2026)

Run from the project root or from notebooks/ (same place as the other notebooks):
    python 19_strict_prelaunch_ablation.py

Read-only with respect to existing artefacts: it loads games_features_t4.csv, the NB03
hyperparameter JSON, the saved SBERT PCA embeddings and the saved Model D / Model E,
and writes ONE new file: outputs/results/19_strict_prelaunch_ablation.csv

Part 1  Paired bootstrap of (uncertainty router - Model D) using the SAVED models.
        Expected to reproduce NB04: Model D 0.6603, router 0.6735, 1,252 games routed.
Part 2  Retrain Model D, Model E and the router on three feature groups:
          A    listing-stable fields (16)
          AB   all developer-declared fields, no tags, no DLC ratio (32)
          ABC  full T4 set (53)  -> sanity check, should land close to Part 1
        The routing threshold is re-tuned for each group by 3-fold CV on the
        TRAINING set only (same candidates as NB04), then evaluated once on test.

Router rule (identical to NB04 route_uncertainty):
    c = max(P_D(y=0|x), P_D(y=1|x));  if c >= t: predict argmax P_D
    else: predict argmax( (P_D + P_E) / 2 )
"""
import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------- paths
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
try:
    from src.config import FEATURES_T4_CSV, MODEL_PATHS, SBERT_PCA_NPY, RANDOM_STATE
    FEAT, MD, ME, EMB = Path(FEATURES_T4_CSV), Path(MODEL_PATHS["D"]), Path(MODEL_PATHS["E"]), Path(SBERT_PCA_NPY)
except Exception:  # fall back to the default layout
    FEAT = ROOT / "data/processed/games_features_t4.csv"
    MD, ME = ROOT / "models/model_d.pkl", ROOT / "models/model_e.pkl"
    EMB = ROOT / "data/processed/sbert_embeddings_pca50.npy"
    RANDOM_STATE = 42
HP = ROOT / "outputs/results/03_winner_hyperparameters.json"
OUT = ROOT / "outputs/results/19_strict_prelaunch_ablation.csv"
for p in (FEAT, HP, EMB, MD, ME):
    assert p.exists(), f"Not found: {p}"

THRESHOLDS = [0.50, 0.52, 0.55, 0.58, 0.60, 0.63, 0.65, 0.70]  # same as NB04
N_BOOT = 1000
TARGET = "reception_label"

# ---------------------------------------------------------------- data
df = pd.read_csv(FEAT)
feature_cols = [c for c in df.columns if c not in (TARGET, "short_description", "dlc_count")]
assert len(feature_cols) == 53, len(feature_cols)
y = df[TARGET].values
emb = np.load(EMB)
assert emb.shape[0] == len(df)

idx = np.arange(len(df))
train_idx, test_idx = train_test_split(idx, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
y_tr, y_te = y[train_idx], y[test_idx]

hp = json.load(open(HP))["hyperparameters"]
print(f"Hyperparameters (NB03 JSON): {hp}")


def build():
    return CatBoostClassifier(
        iterations=hp["iterations"], learning_rate=hp["learning_rate"], depth=hp["depth"],
        l2_leaf_reg=hp["l2_leaf_reg"], scale_pos_weight=hp["scale_pos_weight"],
        random_seed=RANDOM_STATE, verbose=0, allow_writing_files=False,
    )


def route(prob_d, prob_e, t):
    use_e = prob_d.max(axis=1) < t
    pred = np.where(use_e, np.argmax((prob_d + prob_e) / 2, axis=1), np.argmax(prob_d, axis=1))
    return pred, use_e


def scores(y_true, pred, prob1=None):
    out = {"macro_f1": f1_score(y_true, pred, average="macro"),
           "minority_f1": f1_score(y_true, pred, pos_label=0)}
    if prob1 is not None:
        out["auc"] = roc_auc_score(y_true, prob1)
    return out


def paired_boot(y_true, pred_a, pred_b, seed=RANDOM_STATE):
    """Bootstrap the difference macroF1(a) - macroF1(b) on the SAME resampled games."""
    rng = np.random.default_rng(seed)
    n, d = len(y_true), np.empty(N_BOOT)
    for i in range(N_BOOT):
        s = rng.integers(0, n, n)
        d[i] = (f1_score(y_true[s], pred_a[s], average="macro")
                - f1_score(y_true[s], pred_b[s], average="macro"))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return d.mean(), lo, hi, (d > 0).mean()


rows = []

# ================================================================ Part 1
print("\n=== PART 1: saved models, paired bootstrap ===")
X = df[feature_cols].values
Xd_te = X[test_idx]
Xe_te = np.hstack([Xd_te, emb[test_idx]])
model_d, model_e = joblib.load(MD), joblib.load(ME)
pd_te, pe_te = model_d.predict_proba(Xd_te), model_e.predict_proba(Xe_te)
pred_d = np.argmax(pd_te, axis=1)
pred_r, used = route(pd_te, pe_te, 0.63)
sd, sr = scores(y_te, pred_d, pd_te[:, 1]), scores(y_te, pred_r)
m, lo, hi, share = paired_boot(y_te, pred_r, pred_d)
print(f"Model D  {sd['macro_f1']:.4f} (NB04 0.6603) | router {sr['macro_f1']:.4f} (NB04 0.6735) | "
      f"routed {used.sum()} (NB04 1252)")
print(f"Paired bootstrap router - D: mean {m:+.4f}, 95% CI [{lo:+.4f}, {hi:+.4f}], "
      f"router ahead in {share:.1%} of resamples")
rows.append(dict(part="1_saved_models", group="ABC_full_saved", n_features=53, threshold=0.63,
                 d_macro_f1=sd["macro_f1"], d_minority_f1=sd["minority_f1"], d_auc=sd["auc"],
                 router_macro_f1=sr["macro_f1"], router_minority_f1=sr["minority_f1"],
                 n_routed=int(used.sum()), diff_mean=m, diff_ci_low=lo, diff_ci_high=hi,
                 share_router_ahead=share))

# ================================================================ Part 2
tags = [c for c in feature_cols if c.startswith("tag_")]
C_POST = ["price_to_dlc_ratio"] + tags                                   # post-launch by construction
B_CHANGEABLE = ["price", "is_free", "genre_Free_To_Play", "genre_Early_Access",
                "platform_coverage", "supported_languages_count", "has_achievements",
                "screenshot_count", "movie_count", "cat_Steam_Achievements", "cat_Steam_Cloud",
                "cat_Full_controller_support", "cat_Partial_Controller_Support",
                "cat_Steam_Workshop", "cat_Remote_Play_Together", "cat_In_App_Purchases"]
A_STABLE = [c for c in feature_cols if c not in C_POST + B_CHANGEABLE]
assert len(A_STABLE) + len(B_CHANGEABLE) + len(C_POST) == 53
print(f"\nGroup A ({len(A_STABLE)}): {A_STABLE}")
print(f"Group B ({len(B_CHANGEABLE)}): {B_CHANGEABLE}")
print(f"Group C ({len(C_POST)}): {C_POST}")

GROUPS = {"A_stable": A_STABLE, "AB_developer": A_STABLE + B_CHANGEABLE,
          "ABC_full": [c for c in feature_cols]}  # CSV order, as NB04/NB12

cv3 = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
for name, cols in GROUPS.items():
    print(f"\n=== PART 2: {name} ({len(cols)} structured features) ===")
    Xg = df[cols].values
    Xd_tr, Xd_te = Xg[train_idx], Xg[test_idx]
    Xe_tr = np.hstack([Xd_tr, emb[train_idx]])
    Xe_te = np.hstack([Xd_te, emb[test_idx]])

    # threshold tuning on training data only (one D and one E fit per fold)
    fold_f1 = {t: [] for t in THRESHOLDS}
    for tr, va in cv3.split(Xd_tr, y_tr):
        d_, e_ = build().fit(Xd_tr[tr], y_tr[tr]), build().fit(Xe_tr[tr], y_tr[tr])
        p_d, p_e = d_.predict_proba(Xd_tr[va]), e_.predict_proba(Xe_tr[va])
        for t in THRESHOLDS:
            fold_f1[t].append(f1_score(y_tr[va], route(p_d, p_e, t)[0], average="macro"))
    cv_means = {t: float(np.mean(v)) for t, v in fold_f1.items()}
    best_t = max(cv_means, key=cv_means.get)
    print("CV threshold search: " + ", ".join(f"{t:.2f}={v:.4f}" for t, v in cv_means.items()))
    print(f"Selected threshold: {best_t:.2f}")

    d_full, e_full = build().fit(Xd_tr, y_tr), build().fit(Xe_tr, y_tr)
    p_d, p_e = d_full.predict_proba(Xd_te), e_full.predict_proba(Xe_te)
    pred_d = np.argmax(p_d, axis=1)
    pred_e = np.argmax(p_e, axis=1)
    pred_r, used = route(p_d, p_e, best_t)
    sd, se, sr = scores(y_te, pred_d, p_d[:, 1]), scores(y_te, pred_e, p_e[:, 1]), scores(y_te, pred_r)
    m, lo, hi, share = paired_boot(y_te, pred_r, pred_d)
    print(f"Model D {sd['macro_f1']:.4f} (min {sd['minority_f1']:.4f}, AUC {sd['auc']:.4f}) | "
          f"Model E {se['macro_f1']:.4f} | router {sr['macro_f1']:.4f} (min {sr['minority_f1']:.4f}), "
          f"routed {used.sum()} ({used.mean():.1%})")
    print(f"Paired bootstrap router - D: mean {m:+.4f}, 95% CI [{lo:+.4f}, {hi:+.4f}], "
          f"router ahead in {share:.1%}")
    rows.append(dict(part="2_retrained", group=name, n_features=len(cols), threshold=best_t,
                     cv_threshold_f1=cv_means[best_t],
                     d_macro_f1=sd["macro_f1"], d_minority_f1=sd["minority_f1"], d_auc=sd["auc"],
                     e_macro_f1=se["macro_f1"], e_minority_f1=se["minority_f1"], e_auc=se["auc"],
                     router_macro_f1=sr["macro_f1"], router_minority_f1=sr["minority_f1"],
                     n_routed=int(used.sum()), diff_mean=m, diff_ci_low=lo, diff_ci_high=hi,
                     share_router_ahead=share))

res = pd.DataFrame(rows).round(4)
res.to_csv(OUT, index=False)
print(f"\nSaved: {OUT}")
print(res.to_string(index=False))
