"""
20 - Temporal validation of the full uncertainty router + game-age check (reviewer response, Nov 2026)

Run from notebooks/ or the project root:
    python 20_temporal_router_and_age_check.py

Read-only with respect to existing artefacts. Writes two new files:
    outputs/results/20_temporal_router.csv
    outputs/results/20_age_check.csv

Part 0  Library versions (for the reproducibility statement, Reviewer 2 comment 4).
Part 1  Release dates rebuilt from the raw CSV with NB02's filter, row alignment checked
        against games_features_t4.csv (label and price must match exactly).
Part 2  Chronological split (earliest 80% train, latest 20% test, as NB16). For the full
        feature set (53) and the strict set (Groups A+B, 32): train Model D and Model E,
        tune the routing threshold by 3-fold CV on the temporal TRAINING set only, score
        once on the newest games, paired bootstrap router - D. (Reviewer 2 comment 5)
Part 3  Game-age check on the standard random split using the SAVED models: Macro F1 and
        AUC of Model D and the router by how long before the snapshot a game was released.
        If performance holds for recent games, the signal is not only post-launch drift.
        (Reviewer 2 comment 1)

Router rule (identical to NB04): c = max class probability of Model D; if c >= t use Model D,
else predict argmax of (P_D + P_E) / 2.
"""
import json
import sys
import warnings
from importlib import metadata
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
    from src.config import FEATURES_T4_CSV, MODEL_PATHS, SBERT_PCA_NPY, RANDOM_STATE, RAW_CSV
    FEAT, MD, ME, EMB, RAW = (Path(FEATURES_T4_CSV), Path(MODEL_PATHS["D"]), Path(MODEL_PATHS["E"]),
                              Path(SBERT_PCA_NPY), Path(RAW_CSV))
except Exception:
    FEAT = ROOT / "data/processed/games_features_t4.csv"
    MD, ME = ROOT / "models/model_d.pkl", ROOT / "models/model_e.pkl"
    EMB = ROOT / "data/processed/sbert_embeddings_pca50.npy"
    RAW = ROOT / "data/raw/Dataset-2.csv"
    RANDOM_STATE = 42
HP = ROOT / "outputs/results/03_winner_hyperparameters.json"
OUT_T = ROOT / "outputs/results/20_temporal_router.csv"
OUT_A = ROOT / "outputs/results/20_age_check.csv"
for p in (FEAT, HP, EMB, MD, ME, RAW):
    assert p.exists(), f"Not found: {p}"

THRESHOLDS = [0.50, 0.52, 0.55, 0.58, 0.60, 0.63, 0.65, 0.70]
N_BOOT = 1000
TARGET = "reception_label"

# ================================================================ Part 0
print("=== PART 0: library versions ===")
print(f"python {sys.version.split()[0]}")
for pkg in ["catboost", "scikit-learn", "numpy", "pandas", "sentence-transformers", "shap", "lime"]:
    try:
        print(f"{pkg} {metadata.version(pkg)}")
    except Exception:
        print(f"{pkg} (not installed in this environment)")

# ================================================================ Part 1
print("\n=== PART 1: release dates ===")
df = pd.read_csv(FEAT)
feature_cols = [c for c in df.columns if c not in (TARGET, "short_description", "dlc_count")]
assert len(feature_cols) == 53
y = df[TARGET].values
emb = np.load(EMB)
assert emb.shape[0] == len(df)

raw = pd.read_csv(RAW, low_memory=False)
raw["num_reviews_total"] = pd.to_numeric(raw["num_reviews_total"], errors="coerce")
raw = raw[raw["num_reviews_total"] > 0]
raw = raw[raw["num_reviews_total"] >= 100].reset_index(drop=True)      # NB02 filter, order kept
assert len(raw) == len(df), f"row count {len(raw)} vs {len(df)}"
lab = ((pd.to_numeric(raw["pct_pos_total"], errors="coerce") / 100.0) >= 0.75).astype(int).values
price = pd.to_numeric(raw["price"], errors="coerce").fillna(0).values
assert (lab == y).all(), "label mismatch: raw rows do not line up with games_features_t4.csv"
assert np.allclose(price, df["price"].values), "price mismatch: rows do not line up"
print("Row alignment verified: labels and prices match 100%.")

date_col = next(c for c in raw.columns if c.lower().replace(" ", "_") in ("release_date", "released", "release"))
try:
    dates = pd.to_datetime(raw[date_col], errors="coerce", format="mixed")
except (TypeError, ValueError):
    dates = pd.to_datetime(raw[date_col], errors="coerce")
n_bad = dates.isna().sum()
print(f"Date column '{date_col}': {n_bad} unparseable; range {dates.min().date()} to {dates.max().date()}")
assert n_bad == 0, "Some release dates could not be parsed; check the format before continuing."
snapshot = dates.max()
print(f"Snapshot proxy (latest release date in the data): {snapshot.date()}")


def build():
    hp = json.load(open(HP))["hyperparameters"]
    return CatBoostClassifier(
        iterations=hp["iterations"], learning_rate=hp["learning_rate"], depth=hp["depth"],
        l2_leaf_reg=hp["l2_leaf_reg"], scale_pos_weight=hp["scale_pos_weight"],
        random_seed=RANDOM_STATE, verbose=0, allow_writing_files=False)


def route(prob_d, prob_e, t):
    use_e = prob_d.max(axis=1) < t
    return np.where(use_e, np.argmax((prob_d + prob_e) / 2, axis=1), np.argmax(prob_d, axis=1)), use_e


def paired_boot(y_true, pred_a, pred_b, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)
    n, d = len(y_true), np.empty(N_BOOT)
    for i in range(N_BOOT):
        s = rng.integers(0, n, n)
        d[i] = f1_score(y_true[s], pred_a[s], average="macro") - f1_score(y_true[s], pred_b[s], average="macro")
    lo, hi = np.percentile(d, [2.5, 97.5])
    return d.mean(), lo, hi, (d > 0).mean()


def boot_ci(y_true, pred, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)
    n, v = len(y_true), np.empty(N_BOOT)
    for i in range(N_BOOT):
        s = rng.integers(0, n, n)
        v[i] = f1_score(y_true[s], pred[s], average="macro")
    return np.percentile(v, [2.5, 97.5])


# ================================================================ Part 2
print("\n=== PART 2: chronological split, full router ===")
order = np.argsort(dates.values, kind="mergesort")
n_tr = int(round(0.8 * len(df)))
tr_idx, te_idx = order[:n_tr], order[n_tr:]
y_tr, y_te = y[tr_idx], y[te_idx]
print(f"Train {len(tr_idx):,} games {dates.iloc[tr_idx].min().date()} to {dates.iloc[tr_idx].max().date()} "
      f"({y_tr.mean():.1%} well received)")
print(f"Test  {len(te_idx):,} games {dates.iloc[te_idx].min().date()} to {dates.iloc[te_idx].max().date()} "
      f"({y_te.mean():.1%} well received)")
maj = f1_score(y_te, np.ones_like(y_te), average="macro")
print(f"Always-majority Macro F1 on the temporal test set: {maj:.4f}")

tags = [c for c in feature_cols if c.startswith("tag_")]
C_POST = ["price_to_dlc_ratio"] + tags
GROUPS = {"ABC_full": feature_cols, "AB_developer": [c for c in feature_cols if c not in C_POST]}

# random-split reference from script 19, if available
ref = {}
p19 = ROOT / "outputs/results/19_strict_prelaunch_ablation.csv"
if p19.exists():
    r19 = pd.read_csv(p19)
    for _, r in r19[r19["part"] == "2_retrained"].iterrows():
        ref[r["group"]] = (r["d_macro_f1"], r["router_macro_f1"])

rows = []
cv3 = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
for name, cols in GROUPS.items():
    print(f"\n--- {name} ({len(cols)} structured features) ---")
    Xg = df[cols].values
    Xd_tr, Xd_te = Xg[tr_idx], Xg[te_idx]
    Xe_tr, Xe_te = np.hstack([Xd_tr, emb[tr_idx]]), np.hstack([Xd_te, emb[te_idx]])

    fold_f1 = {t: [] for t in THRESHOLDS}
    for a, b in cv3.split(Xd_tr, y_tr):
        d_, e_ = build().fit(Xd_tr[a], y_tr[a]), build().fit(Xe_tr[a], y_tr[a])
        pd_, pe_ = d_.predict_proba(Xd_tr[b]), e_.predict_proba(Xe_tr[b])
        for t in THRESHOLDS:
            fold_f1[t].append(f1_score(y_tr[b], route(pd_, pe_, t)[0], average="macro"))
    cv_means = {t: float(np.mean(v)) for t, v in fold_f1.items()}
    best_t = max(cv_means, key=cv_means.get)
    print("CV threshold search (temporal train): " + ", ".join(f"{t:.2f}={v:.4f}" for t, v in cv_means.items()))
    print(f"Selected threshold: {best_t:.2f}")

    d_m, e_m = build().fit(Xd_tr, y_tr), build().fit(Xe_tr, y_tr)
    p_d, p_e = d_m.predict_proba(Xd_te), e_m.predict_proba(Xe_te)
    pred_d, pred_e = p_d.argmax(1), p_e.argmax(1)
    pred_r, used = route(p_d, p_e, best_t)
    pred_r63, used63 = route(p_d, p_e, 0.63)
    d_f1, e_f1, r_f1, r63_f1 = (f1_score(y_te, p, average="macro") for p in (pred_d, pred_e, pred_r, pred_r63))
    d_lo, d_hi = boot_ci(y_te, pred_d)
    r_lo, r_hi = boot_ci(y_te, pred_r)
    m, lo, hi, share = paired_boot(y_te, pred_r, pred_d)
    print(f"Model D {d_f1:.4f} [{d_lo:.4f}, {d_hi:.4f}] (min {f1_score(y_te, pred_d, pos_label=0):.4f}, "
          f"AUC {roc_auc_score(y_te, p_d[:, 1]):.4f}) | Model E {e_f1:.4f} | "
          f"router {r_f1:.4f} [{r_lo:.4f}, {r_hi:.4f}] (min {f1_score(y_te, pred_r, pos_label=0):.4f}), "
          f"routed {used.sum()} ({used.mean():.1%})")
    print(f"Router at the fixed 0.63 threshold: {r63_f1:.4f} (routed {used63.mean():.1%})")
    print(f"Paired bootstrap router - D: mean {m:+.4f}, 95% CI [{lo:+.4f}, {hi:+.4f}], router ahead in {share:.1%}")
    if name in ref:
        print(f"Random-split reference (script 19): Model D {ref[name][0]:.4f}, router {ref[name][1]:.4f} "
              f"-> temporal change D {d_f1 - ref[name][0]:+.4f}, router {r_f1 - ref[name][1]:+.4f}")
    rows.append(dict(split="temporal", group=name, n_features=len(cols), threshold=best_t,
                     cv_threshold_f1=cv_means[best_t], majority_macro_f1=maj,
                     d_macro_f1=d_f1, d_ci_low=d_lo, d_ci_high=d_hi,
                     d_minority_f1=f1_score(y_te, pred_d, pos_label=0), d_auc=roc_auc_score(y_te, p_d[:, 1]),
                     e_macro_f1=e_f1, e_auc=roc_auc_score(y_te, p_e[:, 1]),
                     router_macro_f1=r_f1, router_ci_low=r_lo, router_ci_high=r_hi,
                     router_minority_f1=f1_score(y_te, pred_r, pos_label=0),
                     router_macro_f1_t063=r63_f1, n_routed=int(used.sum()), pct_routed=used.mean(),
                     diff_mean=m, diff_ci_low=lo, diff_ci_high=hi, share_router_ahead=share,
                     random_split_d=ref.get(name, (np.nan, np.nan))[0],
                     random_split_router=ref.get(name, (np.nan, np.nan))[1]))
pd.DataFrame(rows).round(4).to_csv(OUT_T, index=False)
print(f"\nSaved: {OUT_T}")

# ================================================================ Part 3
print("\n=== PART 3: game-age check (random split, saved models) ===")
idx = np.arange(len(df))
_, test_idx = train_test_split(idx, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
X = df[feature_cols].values
md, me = joblib.load(MD), joblib.load(ME)
p_d = md.predict_proba(X[test_idx])
p_e = me.predict_proba(np.hstack([X[test_idx], emb[test_idx]]))
pred_d = p_d.argmax(1)
pred_r, _ = route(p_d, p_e, 0.63)
y_t = y[test_idx]
assert abs(f1_score(y_t, pred_d, average="macro") - 0.6603) < 0.002, "saved Model D does not reproduce 0.6603"
age_years = ((snapshot - dates.iloc[test_idx]).dt.days / 365.25).values
bins = [(-1, 1, "< 1 year"), (1, 2, "1-2 years"), (2, 5, "2-5 years"), (5, 100, "5+ years")]
arows = []
for lo_, hi_, label in bins:
    m_ = (age_years >= lo_) & (age_years < hi_) if lo_ >= 0 else (age_years < hi_)
    yy, dd, rr, pp = y_t[m_], pred_d[m_], pred_r[m_], p_d[m_, 1]
    d_lo, d_hi = boot_ci(yy, dd)
    row = dict(age_bucket=label, n_games=int(m_.sum()), pct_well_received=yy.mean(),
               d_macro_f1=f1_score(yy, dd, average="macro"), d_ci_low=d_lo, d_ci_high=d_hi,
               d_auc=roc_auc_score(yy, pp), router_macro_f1=f1_score(yy, rr, average="macro"))
    arows.append(row)
    print(f"{label:<10} n={row['n_games']:>5}  {row['pct_well_received']:.1%} well received  "
          f"Model D {row['d_macro_f1']:.4f} [{d_lo:.4f}, {d_hi:.4f}]  AUC {row['d_auc']:.4f}  "
          f"router {row['router_macro_f1']:.4f}")
pd.DataFrame(arows).round(4).to_csv(OUT_A, index=False)
print(f"Saved: {OUT_A}")
print("\nNote: the SBERT PCA embeddings were fitted in NB05; Part 2 reuses them unchanged.")
