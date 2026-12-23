# Notebook 04 — Specialist Models & Confidence Router
## FYP: Adaptive Explainable Ensemble for Pre-Launch Steam Game Reception Prediction
### Heshan Ratnaweera | IIT Sri Lanka | W2082289 | 2026

**Purpose:** Train four specialist CatBoost models — one per feature tier — and implement
a confidence-based router that selects the most reliable prediction given available features.

**Inputs:** `data/processed/games_features_t4.csv`, `outputs/results/03_winner_hyperparameters.json` (from notebook 03)
**Outputs:** `models/model_a.pkl` through `model_d.pkl`, `outputs/results/tier_ablation.csv`
**Key results:** *(fill in after running)*

> **Revision note (v2):** Fixed three issues.
> 1. **Wrong hyperparameters, hand-typed and never synced with notebook 03.** This
>    notebook previously hardcoded `depth=8, learning_rate=0.05, l2_leaf_reg=3` as "the
>    tuned params from notebook 03" — but notebook 03's actual `RandomizedSearchCV` found
>    `depth=4, learning_rate=0.1, l2_leaf_reg=5`. Only `scale_pos_weight=0.5` and
>    `iterations=1000` happened to be right. This is the exact "unverified hyperparameter
>    provenance" problem flagged across the original notebook audit, still present here.
>    Fixed: notebook 03 now exports its winning hyperparameters to
>    `03_winner_hyperparameters.json`, and this notebook **loads** that file instead of
>    retyping numbers by hand — so it can't silently drift again.
> 2. **`routing_ablation.csv` grew a duplicate row every re-run.** Section 8b appended a
>    new `"T4+E"` row to the CSV without checking whether one already existed. Running the
>    notebook twice produced two (possibly conflicting) uncertainty-router rows in the same
>    file. Fixed: any existing `T4+E` row is dropped before the new one is appended.
> 3. **`avg_confidence` for the uncertainty-router row was computed inconsistently.** Every
>    other row's `avg_confidence` is the mean of the router's own returned confidence across
>    *all* 4,077 test games (see Section 8). The uncertainty-router row instead used **Model
>    D's raw confidence on only the first 100 games** — not the actual router's blended
>    confidence, and not the full test set. Fixed to match the same definition as every other
>    row: mean of the uncertainty router's own returned confidence, across all test games.
>
> **Revision note (v3):** Fixed a fourth issue found after running v2.
> 4. **Summary cell (Section 10) still printed the OLD wrong hyperparameters as a hardcoded
>    literal**, even though training itself was already correct after the v2 fix: it printed
>    `depth=8, learning_rate=0.05, l2_leaf_reg=3` as plain text, unrelated to the
>    `BEST_DEPTH`/`BEST_LEARNING_RATE`/`BEST_L2_LEAF_REG` variables actually loaded from
>    `03_winner_hyperparameters.json` and used to build the models. Fixed: the print
>    statement now references those variables directly, so it can never drift from what was
>    actually trained again.

> **Revision note (v4):** Fixed a fifth issue -- the reason `routing_ablation.csv` kept
> showing only 8 rows (missing the uncertainty-router `T4+E` row) even after v3.
> 5. **Section 9's model-saving cell overwrote `routing_ablation.csv` right after Section
>    8b had correctly saved it**, because Section 9 runs later and rebuilds the routing
>    table from scratch using only the Direct/Confidence results (`router_results`, 8
>    rows) -- it never knew about the uncertainty-router row Section 8b had just added,
>    so every full run clobbered it back down to 8 rows regardless of the v2/v3 fixes.
>    Fixed: Section 9 now folds the uncertainty-router row back in (when Model E is
>    available) before saving, so the file is correct no matter what order the cells
>    that touch it run in.

> **Revision note (v5):** Fixed a Windows-only CatBoost crash reported after running v4.
> 6. **`CatBoostError 1224: ... file with a user-mapped section open`** during Section 8b's
>    threshold search. `build_catboost()` left CatBoost's training-log files enabled
>    (default `allow_writing_files=True`), and Section 8b calls it dozens of times back to
>    back (2 models x 3 folds x 8 candidate thresholds = 48 fits) -- all writing to the same
>    default `catboost_info/catboost_training.json`. On Windows, the previous fit's log file
>    can still be memory-mapped (antivirus scanning, OneDrive sync, etc. can hold the handle
>    open briefly) when the next fit tries to overwrite it, which raises this error. Fixed:
>    `build_catboost()` now passes `allow_writing_files=False` -- these logs/plots were never
>    used downstream, so disabling them removes the whole class of Windows file-lock errors.

---
## Contents
1. Setup & Imports
2. Load Dataset & Define Tier Features
3. Train-Test Split (identical to notebook 03)
4. Specialist Model Classifier Configuration
5. Train Models A–D (one per tier)
6. Tier Degradation Ablation
7. Confidence-Based Router
8. Router Evaluation
8b. Uncertainty-Based Router — Model E as Tiebreaker
9. Save Models
10. Summary


## 1. Setup & Imports


`In [1]`

```python
import sys
import warnings
import time
import joblib
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.metrics import (f1_score, roc_auc_score, classification_report,
                              confusion_matrix, ConfusionMatrixDisplay, make_scorer,
                              accuracy_score)

from catboost import CatBoostClassifier

warnings.filterwarnings('ignore')
pd.set_option('display.float_format', '{:.4f}'.format)
sns.set_theme(style='darkgrid', palette='muted')

# ── Add project root to path ───────────────────────────────────────────────────
PROJECT_ROOT = Path.cwd().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    FEATURES_T4_CSV, MODELS_DIR, RESULTS_DIR, FIGURES_DIR,
    TARGET_COL, RANDOM_STATE, CV_FOLDS,
    TIER1_FEATURES, TIER2_FEATURES, TIER3_FEATURES,
    TOP_20_TAGS, KEY_CATEGORIES
)

MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# ── Scorers ───────────────────────────────────────────────────────────────────
f1_minority_scorer = make_scorer(f1_score, pos_label=0)
f1_majority_scorer = make_scorer(f1_score, pos_label=1)

print('All imports OK')
print(f'Project root : {PROJECT_ROOT}')
print(f'Models dir   : {MODELS_DIR}')
```

**Output:**

```
All imports OK
Project root : C:\Users\3214h\Documents\fyp-steam-reception
Models dir   : C:\Users\3214h\Documents\fyp-steam-reception\models
```


## 2. Load Dataset & Define Tier Features

The tier feature definitions create a meaningful progression — each tier adds a
genuinely new type of information that a developer might have available pre-launch.

| Tier | Model | New information added | Features |
|---|---|---|---|
| T1 | A | Core game identity (price, age, genre) | 13 |
| T2 | B | Monetisation strategy (free/paid, DLC ratio) | 15 |
| T3 | C | Community labels (tags, categories) | 47 |
| T4 | D | Developer effort signals (platforms, languages, media, achievements) | 53 |

T3 → T4 is the most interesting transition: it tests whether the 6 derived effort
signals (platform coverage, screenshot count, movie count, etc.) add meaningful
signal on top of community labels alone.


`In [2]`

```python
# ── Load processed feature matrix ─────────────────────────────────────────────
assert FEATURES_T4_CSV.exists(), f'Run notebook 02 first. Not found: {FEATURES_T4_CSV}'
df = pd.read_csv(FEATURES_T4_CSV)
print(f'Loaded: {df.shape[0]:,} rows × {df.shape[1]} columns')

# ── Define tier feature sets ───────────────────────────────────────────────────
# These are built from config.py but with T3 and T4 made distinct
# T1 and T2 come directly from config.py
# T3 is T2 + tags + categories (community labels only)
# T4 is T3 + the 6 derived effort-signal features (= full structured feature set)

# The 6 derived effort signals that separate T3 from T4
EFFORT_SIGNALS = [
    'platform_coverage',
    'has_achievements',
    'has_website',
    'supported_languages_count',
    'screenshot_count',
    'movie_count',
]

# Build tag and category column names
tag_cols = [f'tag_{t.replace(" ","_").replace("-","_")}' for t in TOP_20_TAGS]
cat_cols = [f'cat_{c.replace(" ","_").replace("-","_").replace("/","_")}'
            for c in KEY_CATEGORIES]

# Confirm all columns exist in the CSV
all_feature_cols = [c for c in df.columns if c not in [TARGET_COL, 'short_description', 'dlc_count']]

TIER_FEATURES = {
    1: TIER1_FEATURES,                              # 13 features
    2: TIER2_FEATURES,                              # 15 features
    3: TIER2_FEATURES + tag_cols + cat_cols,        # 15 + 20 + 12 = 47 features
    4: all_feature_cols,                            # all 53 structured features
}

print()
for tier, features in TIER_FEATURES.items():
    # Verify all features exist in the dataframe
    missing = [f for f in features if f not in df.columns]
    status = '✓' if not missing else f'✗ MISSING: {missing}'
    print(f'  Tier {tier} (Model {"ABCD"[tier-1]}): {len(features):>3} features  {status}')

print()
print('Tier progression:')
print(f'  T1 → T2: +{len(TIER_FEATURES[2])-len(TIER_FEATURES[1])} features (monetisation signals)')
print(f'  T2 → T3: +{len(TIER_FEATURES[3])-len(TIER_FEATURES[2])} features (tags + categories)')
print(f'  T3 → T4: +{len(TIER_FEATURES[4])-len(TIER_FEATURES[3])} features (effort signals)')
print(f'  Total T4 features: {len(TIER_FEATURES[4])}')
```

**Output:**

```
Loaded: 20,383 rows × 55 columns

  Tier 1 (Model A):  13 features  ✓
  Tier 2 (Model B):  15 features  ✓
  Tier 3 (Model C):  47 features  ✓
  Tier 4 (Model D):  53 features  ✓

Tier progression:
  T1 → T2: +2 features (monetisation signals)
  T2 → T3: +32 features (tags + categories)
  T3 → T4: +6 features (effort signals)
  Total T4 features: 53
```


## 3. Train-Test Split (Identical to Notebook 03)

**Critical:** Using the exact same RANDOM_STATE and split parameters as notebook 03
ensures the test set is identical. Without this, comparisons between the benchmark
classifier and specialist models would be invalid — they could be evaluated on
different games.


`In [3]`

```python
# ── Use the full T4 feature set to define X and y ────────────────────────────
# Each specialist model uses a SUBSET of these features (defined by its tier)
# but the split must be done on the full dataset with the same seed
X_all = df[TIER_FEATURES[4]].values
y     = df[TARGET_COL].values

X_train_all, X_test_all, y_train, y_test = train_test_split(
    X_all, y,
    test_size=0.2,
    random_state=RANDOM_STATE,  # MUST match notebook 03
    stratify=y
)

# Also create index arrays so we can slice feature subsets correctly
train_idx, test_idx = train_test_split(
    np.arange(len(df)),
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y
)

# Create per-tier X matrices (train and test)
tier_col_names = {tier: feats for tier, feats in TIER_FEATURES.items()}

X_train = {}
X_test  = {}
for tier, features in TIER_FEATURES.items():
    X_train[tier] = df.iloc[train_idx][features].values
    X_test[tier]  = df.iloc[test_idx][features].values

print(f'Train set: {len(train_idx):,} games  ({y_train.mean()*100:.1f}% positive)')
print(f'Test set : {len(test_idx):,} games   ({y_test.mean()*100:.1f}% positive)')
print()
print('Feature matrix shapes:')
for tier in TIER_FEATURES:
    print(f'  Tier {tier}: X_train={X_train[tier].shape}  X_test={X_test[tier].shape}')
```

**Output:**

```
Train set: 16,306 games  (71.8% positive)
Test set : 4,077 games   (71.8% positive)

Feature matrix shapes:
  Tier 1: X_train=(16306, 13)  X_test=(4077, 13)
  Tier 2: X_train=(16306, 15)  X_test=(4077, 15)
  Tier 3: X_train=(16306, 47)  X_test=(4077, 47)
  Tier 4: X_train=(16306, 53)  X_test=(4077, 53)
```


## 4. Specialist Model Classifier Configuration

All four specialist models use CatBoost with the tuned hyperparameters found in notebook 03.
Using the same algorithm across all tiers ensures that performance differences between
tiers reflect genuine information gain, not algorithmic differences.

**Best params from notebook 03:**
`depth=8, learning_rate=0.05, iterations=200, l2_leaf_reg=3, scale_pos_weight=0.5`


`In [4]`

```python
# ── CatBoost configuration — loaded from notebook 03's winning-model export ───
# Previously these were hand-typed as "best params from notebook 03" and were
# actually WRONG (depth/learning_rate/l2_leaf_reg didn't match what NB03's
# RandomizedSearchCV found). Loading directly from NB03's export closes that gap
# — same "load, don't retype" principle used for NB01→NB02's categorical features.
import json as _json

_HP_PATH = RESULTS_DIR / '03_winner_hyperparameters.json'
assert _HP_PATH.exists(), (
    f'{_HP_PATH} not found — run the updated notebook 03 (Section 9b export) first.'
)
with open(_HP_PATH) as f:
    _hp = _json.load(f)

assert _hp['classifier_type'] == 'CatBoostClassifier', (
    f'Notebook 03 selected {_hp["classifier_type"]} ("{_hp["winner_label"]}"), not '
    f'CatBoost — this notebook assumes CatBoost for all four specialist models. '
    f'If notebook 03\'s winner has changed, this notebook needs updating too.'
)

_params = _hp['hyperparameters']
BEST_ITERATIONS     = _params['iterations']
BEST_LEARNING_RATE  = _params['learning_rate']
BEST_DEPTH          = _params['depth']
BEST_L2_LEAF_REG    = _params['l2_leaf_reg']
BEST_SCALE_POS_WEIGHT = _params['scale_pos_weight']

def build_catboost():
    """Build a fresh CatBoost classifier with the winning params from notebook 03."""
    return CatBoostClassifier(
        iterations=BEST_ITERATIONS,
        learning_rate=BEST_LEARNING_RATE,
        depth=BEST_DEPTH,
        l2_leaf_reg=BEST_L2_LEAF_REG,
        scale_pos_weight=BEST_SCALE_POS_WEIGHT,
        random_seed=RANDOM_STATE,
        verbose=0,              # suppress per-iteration output
        allow_writing_files=False,  # FIX (v5): avoid catboost_info/ log files entirely --
                                     # this function is called dozens of times back-to-back
                                     # (e.g. Section 8b's threshold search fits 48 models),
                                     # and on Windows the previous fit's log file can still
                                     # be memory-mapped when the next fit tries to overwrite
                                     # it, raising CatBoostError 1224 ("user-mapped section
                                     # open"). We don't use the training plots/logs anyway.
    )

cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

print(f'Classifier: CatBoost — loaded from {_HP_PATH.name}')
print(f'  Winner in NB03      : {_hp["winner_label"]}  (CV Macro F1={_hp["cv_macro_f1"]})')
print(f'  iterations={BEST_ITERATIONS}, depth={BEST_DEPTH}, learning_rate={BEST_LEARNING_RATE}')
print(f'  l2_leaf_reg={BEST_L2_LEAF_REG}, scale_pos_weight={BEST_SCALE_POS_WEIGHT}')
print(f'  CV: {CV_FOLDS}-fold stratified')
print(f'  Primary metric: Macro F1')
```

**Output:**

```
Classifier: CatBoost — loaded from 03_winner_hyperparameters.json
  Winner in NB03      : CB tuned  (CV Macro F1=0.6695)
  iterations=1000, depth=4, learning_rate=0.1
  l2_leaf_reg=5, scale_pos_weight=0.5
  CV: 5-fold stratified
  Primary metric: Macro F1
```


## 5. Train Models A–D

Each model is trained twice:
1. **Cross-validation** on the training set — gives an unbiased performance estimate
   with uncertainty (mean ± std across 5 folds)
2. **Final fit** on the full training set — this is the model saved to disk and
   used by the router at prediction time


`In [5]`

```python
model_names = {1: 'A', 2: 'B', 3: 'C', 4: 'D'}
cv_results  = {}
fitted_models = {}

print('Training specialist models...')
print(f'Primary metric: Macro F1  |  Secondary: Minority F1, AUC-ROC')
print()

for tier in [1, 2, 3, 4]:
    name = f'Model {model_names[tier]} (T{tier}, {len(TIER_FEATURES[tier])} features)'
    print(f'Training {name}...', end=' ', flush=True)
    start = time.time()

    clf = build_catboost()

    # ── 5-fold CV on training set ──────────────────────────────────────────────
    scores = cross_validate(
        clf, X_train[tier], y_train,
        cv=cv,
        scoring={
            'f1_macro':    'f1_macro',
            'f1_minority': f1_minority_scorer,
            'f1_majority': f1_majority_scorer,
            'roc_auc':     'roc_auc',
            'accuracy':    'accuracy',   # NEW — raw accuracy across both classes
        },
        n_jobs=1,
        return_train_score=False
    )

    elapsed = time.time() - start

    cv_results[tier] = {
        'model':           f'Model {model_names[tier]}',
        'tier':            tier,
        'n_features':      len(TIER_FEATURES[tier]),
        'f1_macro_mean':   scores['test_f1_macro'].mean(),
        'f1_macro_std':    scores['test_f1_macro'].std(),
        'f1_minority_mean': scores['test_f1_minority'].mean(),
        'f1_minority_std':  scores['test_f1_minority'].std(),
        'f1_majority_mean': scores['test_f1_majority'].mean(),
        'auc_mean':        scores['test_roc_auc'].mean(),
        'auc_std':         scores['test_roc_auc'].std(),
        'cv_time_sec':     elapsed,
        'fold_macro_f1s':  scores['test_f1_macro'].tolist(),
        'accuracy_mean':    scores['test_accuracy'].mean(),
        'accuracy_std':     scores['test_accuracy'].std(),
    }

    print(f'done in {elapsed:.1f}s  |  '
          f'Macro F1={scores["test_f1_macro"].mean():.4f} ± {scores["test_f1_macro"].std():.4f}  |  '
          f'Minority F1={scores["test_f1_minority"].mean():.4f}  |  '
          f'AUC={scores["test_roc_auc"].mean():.4f}  |  '
          f'Accuracy={scores["test_accuracy"].mean():.4f}')

    # ── Final fit on full training set ────────────────────────────────────────
    clf_final = build_catboost()
    clf_final.fit(X_train[tier], y_train)
    fitted_models[tier] = clf_final

print()
print('=== SPECIALIST MODEL CV RESULTS ===')
results_df = pd.DataFrame([{
    'Model':        r['model'],
    'Tier':         f'T{r["tier"]}',
    'Features':     r['n_features'],
    'Macro F1':     f'{r["f1_macro_mean"]:.4f} ± {r["f1_macro_std"]:.4f}',
    'Minority F1':  f'{r["f1_minority_mean"]:.4f}',
    'Majority F1':  f'{r["f1_majority_mean"]:.4f}',
    'AUC-ROC':      f'{r["auc_mean"]:.4f} ± {r["auc_std"]:.4f}',
    'Accuracy':      f'{r["accuracy_mean"]:.4f}',
} for r in cv_results.values()])
print(results_df.to_string(index=False))
```

**Output:**

```
Training specialist models...
Primary metric: Macro F1  |  Secondary: Minority F1, AUC-ROC

Training Model A (T1, 13 features)... done in 24.5s  |  Macro F1=0.6009 ± 0.0077  |  Minority F1=0.4233  |  AUC=0.6448  |  Accuracy=0.6799
Training Model B (T2, 15 features)... done in 24.6s  |  Macro F1=0.5966 ± 0.0065  |  Minority F1=0.4191  |  AUC=0.6490  |  Accuracy=0.6747
Training Model C (T3, 47 features)... done in 26.8s  |  Macro F1=0.6566 ± 0.0068  |  Minority F1=0.5152  |  AUC=0.7265  |  Accuracy=0.7149
Training Model D (T4, 53 features)... done in 27.8s  |  Macro F1=0.6695 ± 0.0063  |  Minority F1=0.5313  |  AUC=0.7382  |  Accuracy=0.7273

=== SPECIALIST MODEL CV RESULTS ===
  Model Tier  Features        Macro F1 Minority F1 Majority F1         AUC-ROC Accuracy
Model A   T1        13 0.6009 ± 0.0077      0.4233      0.7784 0.6448 ± 0.0069   0.6799
Model B   T2        15 0.5966 ± 0.0065      0.4191      0.7740 0.6490 ± 0.0057   0.6747
Model C   T3        47 0.6566 ± 0.0068      0.5152      0.7981 0.7265 ± 0.0071   0.7149
Model D   T4        53 0.6695 ± 0.0063      0.5313      0.8077 0.7382 ± 0.0061   0.7273
```


## 6. Tier Degradation Ablation

This evaluates each specialist model on the **held-out test set**, producing the
tier degradation curve — how much performance is lost as fewer features are available.

This is a core result for the thesis. It answers: *"How much does each tier of
pre-launch information contribute to prediction quality?"*


`In [6]`

```python
# ── Test set evaluation for each specialist model ─────────────────────────────
test_results = {}

print('Evaluating specialist models on held-out test set...')
print()

for tier in [1, 2, 3, 4]:
    clf = fitted_models[tier]

    y_pred = clf.predict(X_test[tier])
    y_prob = clf.predict_proba(X_test[tier])[:, 1]

    test_results[tier] = {
        'model':         f'Model {model_names[tier]}',
        'tier':          tier,
        'n_features':    len(TIER_FEATURES[tier]),
        'test_macro_f1': f1_score(y_test, y_pred, average='macro'),
        'test_minor_f1': f1_score(y_test, y_pred, pos_label=0),
        'test_major_f1': f1_score(y_test, y_pred, pos_label=1),
        'test_auc':      roc_auc_score(y_test, y_prob),
        'test_accuracy': accuracy_score(y_test, y_pred),
        'y_pred':        y_pred,
        'y_prob':        y_prob,
    }

    r = test_results[tier]
    print(f'  Model {model_names[tier]} (T{tier}, {r["n_features"]:>2} features):  '
          f'Macro F1={r["test_macro_f1"]:.4f}  '
          f'Minority F1={r["test_minor_f1"]:.4f}  '
          f'AUC={r["test_auc"]:.4f}  '
          f'Accuracy={r["test_accuracy"]:.4f}')

# ── Tier degradation chart ─────────────────────────────────────────────────────
tiers       = list(test_results.keys())
macro_f1s   = [test_results[t]['test_macro_f1']  for t in tiers]
minor_f1s   = [test_results[t]['test_minor_f1']  for t in tiers]
major_f1s   = [test_results[t]['test_major_f1']  for t in tiers]
aucs        = [test_results[t]['test_auc']        for t in tiers]
n_feats     = [test_results[t]['n_features']      for t in tiers]
x_labels    = [f'T{t}\nModel {model_names[t]}\n({n} feats)'
               for t, n in zip(tiers, n_feats)]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Tier Degradation Ablation — Specialist Models A–D (Test Set)', fontsize=13)

# Macro F1 + per-class F1 degradation
axes[0].plot(x_labels, macro_f1s,  'o-', color='#3b82f6', linewidth=2.5,
             label='Macro F1 (PRIMARY)', markersize=8)
axes[0].plot(x_labels, minor_f1s,  's--', color='#ef4444', linewidth=1.5,
             label='Minority F1 (Not Well Received)', markersize=6)
axes[0].plot(x_labels, major_f1s,  '^--', color='#22c55e', linewidth=1.5,
             label='Majority F1 (Well Received)', markersize=6)
axes[0].set_ylim(0.4, 0.9)
axes[0].set_ylabel('F1 Score')
axes[0].set_title('F1 Scores by Tier')
axes[0].legend(fontsize=9)
axes[0].grid(True, alpha=0.4)

# Annotate macro F1 values on chart
for i, (xl, mf) in enumerate(zip(x_labels, macro_f1s)):
    axes[0].annotate(f'{mf:.4f}', (xl, mf), textcoords='offset points',
                     xytext=(0, 10), ha='center', fontsize=9, color='#3b82f6')

# AUC degradation
axes[1].plot(x_labels, aucs, 'o-', color='#8b5cf6', linewidth=2.5, markersize=8)
axes[1].set_ylim(0.6, 0.85)
axes[1].set_ylabel('AUC-ROC')
axes[1].set_title('AUC-ROC by Tier')
axes[1].grid(True, alpha=0.4)
for i, (xl, auc) in enumerate(zip(x_labels, aucs)):
    axes[1].annotate(f'{auc:.4f}', (xl, auc), textcoords='offset points',
                     xytext=(0, 10), ha='center', fontsize=9, color='#8b5cf6')

plt.tight_layout()
plt.savefig(PROJECT_ROOT / 'outputs' / 'figures' / '04_tier_degradation.png',
            dpi=150, bbox_inches='tight')
plt.show()
print('Saved: 04_tier_degradation.png')

# ── Print incremental gains ────────────────────────────────────────────────────
print()
print('=== INCREMENTAL GAIN PER TIER TRANSITION ===')
transitions = [(1,2,'T1→T2'), (2,3,'T2→T3'), (3,4,'T3→T4')]
for t_from, t_to, label in transitions:
    delta_macro = test_results[t_to]['test_macro_f1'] - test_results[t_from]['test_macro_f1']
    delta_minor = test_results[t_to]['test_minor_f1'] - test_results[t_from]['test_minor_f1']
    n_new = len(TIER_FEATURES[t_to]) - len(TIER_FEATURES[t_from])
    direction = '+' if delta_macro >= 0 else ''
    print(f'  {label} (+{n_new:>2} features):  '
          f'Macro F1 {direction}{delta_macro:+.4f}   Minority F1 {delta_minor:+.4f}')
```

**Output:**

```
Evaluating specialist models on held-out test set...

  Model A (T1, 13 features):  Macro F1=0.5944  Minority F1=0.4123  AUC=0.6330  Accuracy=0.6762
  Model B (T2, 15 features):  Macro F1=0.5967  Minority F1=0.4209  AUC=0.6453  Accuracy=0.6733
  Model C (T3, 47 features):  Macro F1=0.6538  Minority F1=0.5146  AUC=0.7281  Accuracy=0.7098
  Model D (T4, 53 features):  Macro F1=0.6603  Minority F1=0.5214  AUC=0.7383  Accuracy=0.7172
```

![cell 13 output](data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAABWIAAAHsCAYAAABYP9RQAAAAOnRFWHRTb2Z0d2FyZQBNYXRwbG90bGliIHZlcnNpb24zLjExLjAsIGh0dHBzOi8vbWF0cGxvdGxpYi5vcmcvlcelbwAAAAlwSFlzAAAPYQAAD2EBqD+naQABAABJREFUeJzs3Qd4U2UXB/D/TbpbVsvee+8tyJQlKktZigNUPjcq7oGLISoqiHvgRlFRFAHZKrL33nuV0VJogY7kfs9505smadqmbdKR/n8+Mcm9N3flprw5Oe95NV3XdRARERERERERERGRz5h8t2oiIiIiIiIiIiIiEgzEEhEREREREREREfkYA7FEREREREREREREPsZALBEREREREREREZGPMRBLRERERERERERE5GMMxBIRERERERERERH5GAOxRERERERERERERD7GQCwRERERERERERGRjzEQS0RERERERERERORjDMQSEVGRsn37dvTs2TPLW58+fXDy5En1ePbs2T7dp379+jltu3fv3rjpppvwv//9D99//z2SkpJQGO3du1cdz+LFi7P92p07d+KTTz6xP8+r9yIj7733ntr+u+++63b+4cOH1fw5c+Zkup4DBw6o5ebPn1/oz4mvnD59GlOmTMGtt96Kvn37Yvjw4Zg8eTKOHTuW37uW43Pu+r7ndD2u10BGjL8lL774YobLHD9+3L7c+vXrkZ+f+dx8LnL6mc3Pv9G///47xo4dqx7fcsstHv2btHr1aniLp9eRrz6PrtuPj4/HoEGDcOTIkRyvk4iIqLAIyO8dICIiykvh4eFo1qyZ07S5c+eidOnSaN++vX2a2WxGcnIyjh49iosXL/p0n+QLbWhoKDp06KCe67qOhIQE7N69G8uXL8fPP/+Mr776CsWKFUNhkpiYqM6fHEt2Pfroo6hRo4b9eV69F+7ItiXYYrFY8N133+G+++5DSEiI0zISiJH9u3TpUqbrMpaTwENhPie+smnTJowaNUpdO82bN0ft2rVx/vx5df1/++23KrjWtWvXfNu/nJ5z1/c9p+txvQYyIusWZ86cwTPPPKP+7rmaN2+efbnLly8jPz/zuflc5PQzm19/o+V6njBhAt5//331vFGjRk7na8OGDSpQf+ONN0LTNPv0EiVKwFs8vY589Xl03X5ERAS6d++OF154AV9//bXTcRMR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M7olJXm+HtdgreN6ckCCrkuXLlKPpTv7f//9o4JcGZURkMczZnyqApsvvPAK9uzZhe+++1rNe/PNiSpA+8QTz+HRR5/A4sUL8dFH0+0BPKlz+uyz41Q3f2OdEmTr1auPCsKNHfsMGjRopIKnsh+GuXPnpNsnR2vWrE5XI1YCm6JSpcpqexIMzorUaG3RomW66T169FbBv4MHD6Sbl9Exux6XOy1atMLu3TvV482bN6Fq1WqoWbMWGjZspIKZQgKxLVvaArFSu/bMmWi89NIEdUwTJ76MrVs3I7dkHRJYNc5xZtt56qlH1fszfvwbKgg7fvzL2Lt3d5avM0oTtG/fUZ0jo3busWNH1bZbt26b6TrktWPHPoyoqChMmjRFZb3+99+/LueztVM2MRERERERZY4ZsURE5JcCR92a4Txr85awDE6rQZoZ85efwTppiv15wJj7oKXWlU3+XjIws6djx85qcK4rV65g+/atqF69hurGn5l+/QaiffsO6rHUGt20aYMKrEmg9ZNPvkK9evXVPMkgffTRB/HAA4+o55JRKxm4jqQkQmhomHpcqlQpdd+tW081YFW3bj1UkE+yJI1AnTuSWepaIzarY3DnyJFDKkvXnYceelRlY7799nv2aVkds+txuQvESnd6qcsrdWDbtr1GTZd7OafXX38jdu7cjgcffFTVmpWA5J9/LlElFmrVqq0Cwz/99AOaNs1eOYFPP/0I3377lXqclJSoAvB33DEK117bJdPtREQUU/PfffcDlU0t85o1a4ng4GCP90+CzbVr11EZw3363KBqFEtGcFhYmH0d8+Ytsa/fWMfAgbeo4P2YMU8gMDAQNWrUxL//Og80V6VKFRw+fChb54KIiIiIqChjIJaIiCgPVa5cRdULlW7569ev8airu2N9UQnCWSxWVTpAAnoSyDXIIFoS6Dt//px6XsbDkgqSSfrAA/eo8gWLF/+FHj16qa7zOakRmx3x8ZcyDODWr98QpUuXxooVaZm6nhxzZiSrU4KWkhW6adN63Hffw/ZA7EsvPavKE0jpBnmP/v57mQrY3n77EPvrZWCvnBy3lH+QALoM3CUZvRLkvuuue9S8kydPZLid6OjTiIyMUkFSg9Svzep1rmQgMsnClkCsvL8SXHVcx4gR7rct9xKENcigao7kvZPguLwnmV0vRERERERkw0AsERH5peQvvs94pskEnEgbHCszlrvugebwPGXqR7netw4dOmHx4gXYsmWzyozMitTjdFW6dBl1LwFIGYTK6I4uyxqBO5McpwcaNmysgpRSp1a6sU+c+Bbyguyn0WXendGjH1Rd86XcgKfHnBXJ5l2zZpUa2KtZsxZqWoMGDZGQkKCClEZZAgl4yjo//niG0+tzEnA0BuuSm2T4jho1QnX9lxq8mW3n3LlzuHgxzm2gMzv7J4H1jz56T2UBSwkJI9vZWMcnn3ypArKO69i7d48KHMt04/qLi7uASpWq2JeT906CsQzCEhERERF5hjViiYjIP4WEZHxLHZTKIw4ZgenWm0NSJ/bff/9WGZ8yQFROhIaGqkzOjz9+Xw1glZh4FZ999pEa2Eu6nWdGshyNGrSOdVlnzPhErbd+/QbIC3Ls0dHRGc6X89Ot23X444/fPDpmd8flLhD744/fqe77kl1sBKwlOPnrrz/bA7FyDmSdEpyVzOJixYqrkhIzZ36bq2OWAbGef/5lzJr1vRpwLLPtSP1ayYidOfMb9dqLFy/isccexLJli7O1f7LN1q3b4e23J6NHjz72wKmxjkWL0q+jZctW6rz88MN3atkdO7argb8cSW3ZChUq5Op8EBEREREVJQzEEhER5bEmTZqpoJfUi82NZ599UWVM9u3bHddff50KQsqAXlmRYKN0Vb/vvlFO5Qmk63+vXtcjr0jwU2qyZmbo0NtgMpk9OmZ3x+WuTuzp06fSDUbWrl17FVg0ArHBwSEqM1hqqvbu3RV9+nRVNVPvuGNkLo/atp833zxUlSmQUgAZbUcCy6+++rqqi9urVxcMGNAHVapURefO3bK9f1KWQOq59unT1z4ts3XIvAkT3sDs2bPUtsePH6cG53IkA5tlVkuYiIiIiIicabpjX7QiSOrsxcRk3C3Sm6RrX3BwABITU5y6ABL5A17flF+Sk5Nw/vwpREVVQGBgNjJdz51FwNiHoCUnZ7iIHhiIlCnToZUpm+u/25LNKBmGUqNUxMbGqgxPGTxL7c65sypzUYJvjvNcl5NBviR4Z9QKFZIZKv+eOWbCur7O9fnly5dhtVrt+yPHd8MNPfD5599kmqUrA3lZLClqX7MiXetLlCjhVGfUdV1DhvTH99//oo7H9RwZLl26pLrnZ3XM7o7LHSlnULx4CXtGrEhOTlZBSHd1dWWdZrNJBScNErSNiiqtsksdH7uKjY1BSEioOveOpDRBTMx5dX6M9brbjkFKCsj0gID0VaXcvU6OsVSpSPvycv5ke+6OT/5+S2kGd9uW60IC33K+5P2SZYy6vsOGDcJLL72GBg0aefSZjIyUMgbMAfA1tm2JvINtW/JXvLbJn2l5GHfLaduWgVgGYom8gv+gU6ELxIpzZ4FLFzOeX6w4ULqMur79/Qc0GRRLuuy/997Hebrd99+fiqioKAwbNiJPt0tpcnJ9b9mySZWFcHe9MBCbv9i2JfIOtm3JX/HaJn+mFYJALAfrIiKioksGf0odAKook8GjTp48gXfffT/Pt33XXXdjzJgHMHDgLW4zQalg+vrrGXjkkbH5vRtERERERIUKM2KZEUvknT8mLL1BhTEj1kP+nhErdVZtn+G0rvp5SUoPSMmEjEoYkG/l5PqWkgtS+sAdZsTmL7ZtibyDbVvyV7y2yZ9pzIglIiKigs6oG5tfihUrlq/bp+zLKAhLREREREQZ44gJRERERERERERERD7GQCwRERERERERERGRjzEQS0RERERERERERORjDMQSERERERERERER+ViArzdAREREwK+//oxt27Zg6NDbUK9efadTsmTJQvz337+46657ULVqtUxP15dffoamTZujZcvW2TqtX331OZo0aZbt17latGgBVq36L930GjVq4fbb73Ka9sMP36JDh05ZHtPXX3+BunXrY82aVRgzZqx9+sGD+/Htt1+hf/9BaNashX36559/jMaNm6Jdu2syXOerr76Ihx56FJGRUU6PXX388fuIjj5tfx4QEICoqNLo0+cGVKtWHb4yceIruOee+1C2bDmvrfOnn35AxYqV0LFjJ3Vcd9/9P3U8RERERERUMDAjloiIKA9IEHblyn8xd+6cdPNmzZqJZcsWIzY2Nsv1SLDyxInj2d7+unVr7K/bsGGdCujmxJ49u3HkyGEVBHW8NWjQ0Gm5efP+wPvvT83ymGS/Dh48gLJly+Lnn39AQkK8fd6KFf9g+fIlWLp0kX2axWJRAd7w8PBM17tw4Xxcvnw53WNXElQ2mUz245Bg9eHDh3DPPXfk6Dx7avHivxAff8mr69yyZaM6l6JEiRKYOfMbr66fiIiIiIhyh2kSREREANZe3o23z/yMx8vegrZhzhmr3tK27TX455+leOyxJ1XwTxw9ehglSpT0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m3POOce6dOkS/33btm1222232fXXX28ZGfw7UHG98847Nn78+GLXV69e3bVj+frrr+3zzz+3TZs2WefOne24446zzMzMMtxbYNfccssttnnz5mLXDx482I499lgLgsDee+89mz59utWrV89GjRplTZs25e1GhTVv3jx7/PHHd7jNhRdeaK1bt05a9t///teaNWtmRx55ZCnvISoy+rZIZ/Rtkc7o2yJdzUuDvi0ZsXuRAlG9e/eO32bPnm1TpkxJWla3bt349pFIxK699lp7/vnn3X2gItNBK9aOe/ToYS+//LJrt4nL5JlnnrHzzjvPtm7d6gJUTz75pJ155pm2ffv28v4TgGJ179493pbVrtW+1aZjy1q0aOG2u/rqq+3ee+91bXvhwoV2zDHHuGM9UFHVqlUrqR+iiwizZs1KWlazZs2kx3z00Ud2xx13uItqqNro2yKd0bdFOqNvi3RVKw36tl6g9B6Uij/84Q+2fv16e/rpp4usW7JkicseVKA2NzfXNYjs7Gz+E6gUcnJybL/99rObbrrJTjnllPhyBVsHDhxof/3rX12moGzcuNEOOeQQu/zyy+30008vx70GSuall15yx+fCx2Udr88991z75JNPbJ999olfbdVohp2NhgAqCl0oq1GjRrFtds2aNW4Ug0bsnHbaaXbNNdeU+T6i4qJvi3RF3xbpjL4t0tl5lbBvS0ZsOVFAqlq1anbDDTeU1y4Ae50Obtddd50ddNBB8WV16tSxtm3b2ty5c3nHUanVrl3b/vWvf8WDsNKuXTtbvHhxue4XsDdppM7hhx9uHTp04I3FLqFvi3RE3xbpjL4tqoJrK2DflkBsOXn00UftoYcessaNG5fXLgB7nYKuypBNLMGhjNg5c+ZYy5YtecdRqane8RFHHBH/fcuWLTZmzBjr27dvue4XsLc8++yztmjRogqRKYDKh74t0hF9W6Qz+rZId89W0L4ts0OVk65du5bXSwNlShmEqtFy4okn8s4jbfzlL39xE9I1atTIrrrqqvLeHWCPzZ8/3+6++2574okn3IgdYFfRt0VVQd8W6Yi+LdLN/ArctyUjFkCp+d///mdvvPGG3X///W7oC5AOVFpd5TeuuOIKl/GtchxAZZaXl+cuKFxwwQXWs2fP8t4dAKiw6NsiHdG3RbrJq+B9WzJiAZSKJ5980h544AF77LHHrFevXrzLSBue59mBBx7o7qv+scpxfPnllzZgwIDy3jVgt4wePdpmz55tnTp1il9YUO3jrVu3uosNN998M+8sgCqPvi3SFX1bpJvRFbxvSyAWwF738MMP29NPP21PPfUUQxWRNt566y1btmyZXXjhhfFlsdrHq1evLsc9A/aMLpbdeOONScsmTZpkTZo0sd69e/P2Aqjy6NsiHdG3RbrqVcH7tgRiAexVyoJ97rnnXGHsNm3a8O4ibai20L333uuyYTt27OiWPf/882452bCozNSeY2065qWXXnJZBMr4BoCqjL4t0hV9W6SrjhW8b0sgFsBeM2PGDBeo6t69u5s9OZFmlj/ppJN4t1FpHXLIIXbmmWfaGWecYcOHD7cVK1a4WTjvuecea9y4cXnvHgAA2Mvo2yKd0bcFyocXqDIzSsUXX3xhOTk5dsABBxS7zfLly23cuHFuRvlwOMx/ApVCJBKxV1991fr162ft2rWLL587d65Nnz495WOUHUvWICrLDJtTp04t9rj8448/uppDdevWdcNeatWqVS77CeyOzz//3DIzM23o0KE73O7jjz92Fxj2228/3mjE0bdFuqJvi3RG3xbp7PNK2LclEAsAAAAAAAAApSxU2i8AAAAAAAAAAFUdgVgAAAAAAAAAKGUEYgEAAAAAAACglBGIBQAAAAAAAIBSRiA23913323dunWzs846K+Ub9eabb7r1F1544R694b///e/t2muvLfG211xzzQ63ue2229x+vffee3u0X0hfmh1QbaR///62bdu2IusXLVpk3bt3t0GDBu3R6zz66KN2zDHHlHjbI444IuW6Dz74wO1v7KZ9Gzx4sP3ud7+zhQsX7tE+Ir3MmTMn3kYWL15cZP3WrVtdu9c269ev3+3XUZvs2bNnibfV6+3IqlWr7JZbbrHDDjvM+vTp437q93Xr1u32PiL93Hvvva4tnX766SnXv/POO279BRdcsEevc9lll+20r5G47RVXXFHscT3x2N2jRw8bMmSIXXTRRfbNN9/s0T5i99C3Rbqib4t0Rd8W6Yy+bQECsfkikYg1adLEZs2aZStWrLDC3n77bWvZsqXbbk/o8b7vl3jbHb1eXl6evfHGGy5A8H//9397tF9IX0EQuHbUsGFD+/zzz1O27RYtWuxx29brqE3uyj6los+H1n366af29ddf2/Tp0+2ll15yQeRf/vKXlpubu0f7ifQRa0dqv++++26R9WpDavfaRtvurlib3Bvb/vDDD3bCCSfYmjVr7L777rOxY8faP//5T/vqq6/szDPPJBiLOLWjRo0a2ffff29Lly4ttX7Jrrbv4vow+oxlZ2e747ZuU6dOtRdffNGaNm3qLnKrjaNs0bdFuqJvi3RF3xbpjL5tAQKxCapVq+Yy7wpnl27cuNF+/PHHnWY5lbXPPvvM7ZuydL/44guX2QgU5+CDD04ZrNIyratoQqGQZWRkWFZWlgs2XHLJJbZkyRJ3sQRIpPabalSAAlWHHHJIhepcX3nllda7d2+76667rHPnzlarVi3bb7/97JFHHrHVq1fbY489Vt67iQpEgc1hw4YVOXb//PPPLqivrNOKRsdt3bTvOnb/9a9/tQEDBtiNN95Y3rtWJdG3RTqjb4t0Rd8W6Yq+bRSB2BJ8oWuo6YgRIywVZeodd9xxbniphlo/++yzSSfdDz30kB1wwAHWr18/+8tf/mI5OTlJjx89erQbzq3H63n0fCX12muv2cCBA+3AAw90WV9kxWJnbVsZsRquHTNv3jx3MFQ2eGETJ060s88+2w3t3n///e32229Par/6nBx77LGu7WpobOFM8ilTprgMv9jQaw2RLNz+d4VO7BWcTbWvqNpGjhzphnIlXoxSoGrmzJmu/RX23XffuQtYKsehodN//vOf7aeffoqvnzx5sp166qnusaeccooLeCXS50aP13Fdx98bbrjBNmzYsNP9nDZtmstu/NWvflVkXb169ezpp5+2X//617vxDqCq9Us++ugjF6D1PK/I9q+++qodf/zxrv0efvjh9swzzyT1SxT0V7tV+73uuuuSvhPk9ddfjx/b9VNZrXuSUS5nnHGGffvttzZ//vw9eh7sHvq2SFf0bZGu6NsinR1M35ZAbKpGoVpmy5cvT6rDlipjUJlLqtGq2pXKTr388svtX//6l/33v/+N10t74okn7NZbb7UPP/zQateubePGjYs/XhlcN998s8uQGjNmjP3pT3+yf//73/b888/vtPGqlqCCagpwKTilrC8FZhm2jeJ07NjRBTETyxO89dZbKdv2pEmTXBkAXUTQhQjVc/nkk0/sqquuiq9XncBf/OIXbvi3LiYkXghQLVcFZ4888ki3XkOw1faVGbU7lCn48MMPu89Ks2bN+Ccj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)

```
<Figure size 1400x500 with 2 Axes>
```

```
Saved: 04_tier_degradation.png

=== INCREMENTAL GAIN PER TIER TRANSITION ===
  T1→T2 (+ 2 features):  Macro F1 ++0.0022   Minority F1 +0.0086
  T2→T3 (+32 features):  Macro F1 ++0.0572   Minority F1 +0.0937
  T3→T4 (+ 6 features):  Macro F1 ++0.0065   Minority F1 +0.0068
```


## 7. Confidence-Based Router

The router enables adaptive prediction based on whatever features a developer
has available at prediction time. Two routing strategies are implemented:

**Strategy A — Direct routing:** Use only the specialist model for the available tier.
Simpler, but ignores the fact that lower-tier models may sometimes be more confident.

**Strategy B — Confidence routing:** Query all eligible models (T1 up to available tier)
and select the prediction from whichever model returns the highest confidence
(`max(predict_proba)`). This is the primary strategy — it lets a T1 model
override a T4 model if it is more certain about the outcome.

The ablation in section 8 compares both strategies.


`In [7]`

```python
def route_direct(game_features_by_tier, available_tier, fitted_models):
    """
    Direct routing: use only the specialist for the available tier.
    game_features_by_tier: dict {tier: feature_array_for_one_game}
    Returns: (prediction, confidence, model_tier_used)
    """
    clf   = fitted_models[available_tier]
    feats = game_features_by_tier[available_tier].reshape(1, -1)
    proba = clf.predict_proba(feats)[0]
    pred  = int(np.argmax(proba))
    conf  = float(proba[pred])
    return pred, conf, available_tier


def route_confidence(game_features_by_tier, available_tier, fitted_models):
    """
    Confidence routing: query all eligible models (T1 to available_tier),
    select prediction from the model with highest max predict_proba.
    Returns: (prediction, confidence, model_tier_used)
    """
    best_pred  = None
    best_conf  = -1
    best_tier  = None

    for tier in range(1, available_tier + 1):
        clf   = fitted_models[tier]
        feats = game_features_by_tier[tier].reshape(1, -1)
        proba = clf.predict_proba(feats)[0]
        pred  = int(np.argmax(proba))
        conf  = float(proba[pred])

        if conf > best_conf:
            best_conf = conf
            best_pred = pred
            best_tier = tier

    return best_pred, best_conf, best_tier


print('Router functions defined:')
print('  route_direct()     — use specialist for available tier only')
print('  route_confidence() — query all eligible tiers, pick highest confidence')
```

**Output:**

```
Router functions defined:
  route_direct()     — use specialist for available tier only
  route_confidence() — query all eligible tiers, pick highest confidence
```


## 8. Router Evaluation

We evaluate both routing strategies across all tier scenarios on the test set.
For each scenario (T1 available, T2 available, T3 available, T4 available),
we compare:
- **Direct**: use the specialist for that tier
- **Confidence**: pick whichever eligible model is most confident

This ablation forms part of the thesis results — it justifies the confidence
routing design choice.


`In [8]`

```python
# ── Build per-game feature dicts for the test set ─────────────────────────────
# For each test game, we need feature arrays for each tier
test_features_by_tier = {}
for tier, features in TIER_FEATURES.items():
    test_features_by_tier[tier] = df.iloc[test_idx][features].values

router_results = {}

print('Evaluating routing strategies on test set...')
print()
print(f'  {"Scenario":<20} {"Strategy":<15} {"Macro F1":>10} {"Minority F1":>12} '
      f'{"Model used most often":>22}')
print('  ' + '-' * 82)

for avail_tier in [1, 2, 3, 4]:
    for strategy_name, route_fn in [('Direct', route_direct),
                                     ('Confidence', route_confidence)]:
        preds       = []
        confs       = []
        tiers_used  = []

        for i in range(len(test_idx)):
            # Build single-game dict for this test sample
            game_feats = {tier: test_features_by_tier[tier][i]
                          for tier in range(1, avail_tier + 1)}
            pred, conf, tier_used = route_fn(game_feats, avail_tier, fitted_models)
            preds.append(pred)
            confs.append(conf)
            tiers_used.append(tier_used)

        preds = np.array(preds)
        macro = f1_score(y_test, preds, average='macro')
        minor = f1_score(y_test, preds, pos_label=0)

        # Which model was used most often in confidence routing?
        from collections import Counter
        tier_counts = Counter(tiers_used)
        most_used   = f'Model {model_names[tier_counts.most_common(1)[0][0]]} '                       f'({tier_counts.most_common(1)[0][1]/len(test_idx)*100:.0f}%)'

        key = (avail_tier, strategy_name)
        router_results[key] = {
            'available_tier':  avail_tier,
            'strategy':        strategy_name,
            'macro_f1':        macro,
            'minority_f1':     minor,
            'avg_confidence':  np.mean(confs),
            'tier_usage':      dict(tier_counts),
        }

        scenario = f'Tier {avail_tier} available'
        print(f'  {scenario:<20} {strategy_name:<15} {macro:>10.4f} {minor:>12.4f} '
              f'{most_used:>22}')

# ── Routing strategy comparison chart ─────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Routing Strategy Comparison — Direct vs Confidence (Test Set)', fontsize=13)

avail_tiers   = [1, 2, 3, 4]
direct_macro  = [router_results[(t, 'Direct')]['macro_f1']   for t in avail_tiers]
conf_macro    = [router_results[(t, 'Confidence')]['macro_f1'] for t in avail_tiers]
direct_minor  = [router_results[(t, 'Direct')]['minority_f1']   for t in avail_tiers]
conf_minor    = [router_results[(t, 'Confidence')]['minority_f1'] for t in avail_tiers]
x_labels_r    = [f'T{t} available' for t in avail_tiers]

axes[0].plot(x_labels_r, direct_macro, 'o-', color='#3b82f6', linewidth=2,
             label='Direct routing', markersize=8)
axes[0].plot(x_labels_r, conf_macro,   's-', color='#f59e0b', linewidth=2,
             label='Confidence routing', markersize=8)
axes[0].set_ylabel('Macro F1')
axes[0].set_title('Macro F1 — Routing Strategies')
axes[0].legend(fontsize=9)
axes[0].set_ylim(0.45, 0.80)
axes[0].grid(True, alpha=0.4)

axes[1].plot(x_labels_r, direct_minor, 'o-', color='#3b82f6', linewidth=2,
             label='Direct routing', markersize=8)
axes[1].plot(x_labels_r, conf_minor,   's-', color='#f59e0b', linewidth=2,
             label='Confidence routing', markersize=8)
axes[1].set_ylabel('Minority F1 (Not Well Received)')
axes[1].set_title('Minority F1 — Routing Strategies')
axes[1].legend(fontsize=9)
axes[1].set_ylim(0.3, 0.70)
axes[1].grid(True, alpha=0.4)

plt.tight_layout()
plt.savefig(PROJECT_ROOT / 'outputs' / 'figures' / '04_routing_comparison.png',
            dpi=150, bbox_inches='tight')
plt.show()
print('Saved: 04_routing_comparison.png')

# ── Identify winning routing strategy ─────────────────────────────────────────
print()
# Compare at T4 (full tier) where we expect the best performance
direct_t4_macro = router_results[(4, 'Direct')]['macro_f1']
conf_t4_macro   = router_results[(4, 'Confidence')]['macro_f1']
print(f'At T4 (most features available):')
print(f'  Direct routing     Macro F1 = {direct_t4_macro:.4f}')
print(f'  Confidence routing Macro F1 = {conf_t4_macro:.4f}')
BEST_ROUTING = 'Confidence' if conf_t4_macro >= direct_t4_macro else 'Direct'
print(f'  Winner: {BEST_ROUTING} routing')
```

**Output:**

```
Evaluating routing strategies on test set...

  Scenario             Strategy          Macro F1  Minority F1  Model used most often
  ----------------------------------------------------------------------------------
  Tier 1 available     Direct              0.5944       0.4123         Model A (100%)
  Tier 1 available     Confidence          0.5944       0.4123         Model A (100%)
  Tier 2 available     Direct              0.5967       0.4209         Model B (100%)
  Tier 2 available     Confidence          0.5968       0.4152          Model A (52%)
  Tier 3 available     Direct              0.6538       0.5146         Model C (100%)
  Tier 3 available     Confidence          0.6439       0.4859          Model C (61%)
  Tier 4 available     Direct              0.6603       0.5214         Model D (100%)
  Tier 4 available     Confidence          0.6600       0.5090          Model D (41%)
```

![cell 17 output](data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAABWMAAAHsCAYAAAC3/b9uAAAAOnRFWHRTb2Z0d2FyZQBNYXRwbG90bGliIHZlcnNpb24zLjExLjAsIGh0dHBzOi8vbWF0cGxvdGxpYi5vcmcvlcelbwAAAAlwSFlzAAAPYQAAD2EBqD+naQAA2ztJREFUeJzs3Qd4U2X7BvDnJOlmlrL3FJENIiAOUBEQ2cOFuPf4cG8/FcHxudffvRVEFBe4wAEqiCBLRLZsWlpK6W6T87/uNz1tZpukaZpx/66rV9uMk5PktHlz53mfV9N1XRciIiIiIiIiIiIiqlGmmt08EREREREREREREQHDWCIiIiIiIiIiIqIQYBhLREREREREREREFAIMY4mIiIiIiIiIiIhCgGEsERERERERERERUQgwjCUiIiIiIiIiIiIKAYaxRERERERERERERCHAMJaIiIiIiIiIiIgoBBjGEhEREREREREREYWAJRQ3QkREFArPP/+8fPbZZ26nx8fHS/369aVXr15y8cUXS5MmTWpsH3JycuTFF1+UG2+8UZKSktRp1157rZjNZnn22WcllEpKSuSTTz6RJUuWyL59+yQuLk46dOggZ599tpxyyilV7nd11cQ2a+Ix+u677+Trr7+WPXv2qOepbdu2MmnSJBk4cKBEq9o6JmvTk08+KYsWLSr/XdM09TfRoEED6d27t5x33nnSsmXLWn+cwunvpjb/PnRdl//7v/+T77//XoqLi+Wcc86RX3/91afnY/r06dKmTRt56KGHJJJlZGTI5ZdfLi+//LLMmzfP4+ubq9NPP11uv/32kB+L/rzeVOf2Z86cqY7BadOmBbRNIiKicMDKWCIiihpZWVmya9cumTx5slxxxRXlX1OmTFEhy1tvvaV+xuVqyhtvvCFvvvmm2Gy28tP2798vBw4ckFDKy8tT4dJ9992nHhMEE6mpqfLLL7+ox+See+6pcr+rqya2GUy7d++WqVOnym233SYJCQkyevRoOeOMM+TgwYMqzLn77rtVIBSNauOYrG2ZmZnqb+HYY49VH8z07NlThUWFhYXy+uuvq+d/+fLltf44hcvfTW3/fSCEffrpp6VFixYqiMXz5evzgTAwPT1dIh3C5L59+0rTpk2lVatW6rg1vvChIo7nRo0aOZ3eunXrkB+L/r7eVOf2cSw89dRT6naIiIgiFStjiYgo6owaNUq9cXWFN6p4c/vhhx+qirea4CmcQGVPqH3wwQeybt069eb4/PPPLz+9oKBAbrrpJlVlhQqqU089VZ1eE6FKOAeZ+fn5KiRA5dWCBQukU6dO5efhdLzZR1Veu3btVGVatKmNYzJc3HvvvdK4cWOn0/744w+58sor5brrrlOVoA0bNqy1xykc/m7C4e8DgSr85z//kY4dO8bccbts2TL54YcfVKUpjBs3Tn0ZUK2M4xYfME6YMKFWj0V/X2+qc/s4FocOHaoqZF955RW/tkdERBQuGMYSEVHMGD58uApjN23a5HT69u3bVQUO3kyaTCY1ZfnSSy91qjDC72lpafLoo486XRcVYqjcmj17ttx///3l06DHjh2rqsgwXRS36Ti19qqrrpIuXbrIoEGD5O2331YVaM2aNZMLLrhAvcl0hH1C1R72EQESpmZiqi6ugzDEmw0bNojFYpFzzz3X6XRM9bzrrrvUG/wff/xRvTn2tt8IWY477jg13XTx4sXq9h977DHV8uHnn39WIc22bdvEarWqx2DixIly5plnqu142ybs3btXXn31VVmzZo16s92jRw/1+LZv396v+46pux9//LF6DHH7jvBYourxwQcf9Pj4vPPOO2q7CJUcgybD9ddfL59//rl8++23ctlll6kp7b4eK8bz279/f3U7qOTDtFpsE9+x73j8EhMT1QcH2Fdj+7gugqcBAwaoijBUc3bt2lUFha77WdVzAN6eQ9djEpVteE4Q7mRnZ6tKcjxv2D9H/tx/X47vcIHnCn8X+Hr33XflhhtuUKe7Pk6V/U34elz/+++/6jFcv3692jYuh2MMz19lfzeuLRdwbOL4r1OnTvnpmM6PY+DEE0+UO+64w+fntTb+Pio7PvA44/EBbL9u3brq9lyfD8DjjdvcsWOHHHPMMaqS1xNfnh9/jt3Knkd/btMbBI1Dhgxx++DAF77cblXHhq/Hor+vN77uY2W3j2McLYf++ecf9ZwTERFFGrYpICKimGFMW3V8c4s3ouPHj1fTkxHW4g03QhZUGv31119ObxwxPbey6bAIwfr06aN+xhtF442n69Ra/I43majOxRtPtFXANq6++mpZsWJF+eV+++03VWWEgAN991Dti+t89dVXahuVwTTR0tJSmTt3rlt1EYIRBHl4k1zVfiOYQuCCiiyEFAidENQgLEHVEx6ns846S+0jAixUclW2Tbx5xnUwfRWXGTFihKxatUqdhjfl/tx3BJaYqvrNN9843T88bytXrlTTe7354osvVMCD2/cEwQJuCxVdRtDk67GC/fvyyy/l1ltvVVOrMb37999/l0suuUR9IbjA44nbR3UX+iw6Xhf3xzg2cN0///xTVb/hegZfnoPKnkPXY3LGjBmqYhyhJKamG6e999575Zfx5/77cnyHGzyGKSkpKjQyePrb9fR4+npc4znEaT/99JN6/FAtiOn4eMzx/8Xb342rfv36qfDR8bkG3P7mzZvV8+jr81obfx9VHR84DYGoMS0dj4Wn52Pp0qUqKEVoisAO4R/+xoqKipz219fnx9djt6rn0Z/b9ATXxe15e/yruq4vt1vVseHrsejv642v+1jZ7eN/P6rX8X+QiIgoIulERERR4oEHHtC7dOmi79692+08nDZ16lS9W7du+saNG9VppaWl+umnn66fcsopenZ2dvllDx48qB9//PH6mDFjyk8788wz9enTp7ttF9e/5JJLyn9/8skn1T7k5uaWnzZ+/Hh98uTJ5b9ju7jM6tWry087fPiwftxxx+k333yz+t1ms+nDhw9Xt5uXl1d+uTlz5qjrOu6bJ5mZmer6uOzQoUP1++67T//ss8/0/fv3e7y8p/0+66yz9GOOOUbft29f+WlWq1UfPHiw22ORkZGh9v/666+vdJt4HLBfjqfh/o0YMUIfPXq03/d92LBh6nl19Nhjj+k9e/bUjx496vG+4nk/9thj9WnTplX6GLpex9djxXh+V61aVX7a66+/rk678MILy08rKirSTz75ZP3yyy93u+78+fOdnssBAwbo5557rt/Pgafn0PWY3LVrl7rNd999t/x8PAfjxo3TR40aFfD9r+z4rg133XWX2q/09HSvlzn77LPVsePtb9fb4+nLcQ04VocMGaKeU8PWrVv1rl276s8995zXvxtXJSUl+qBBg/Rrr73W6fTbbrtNPR84tnx5Xmvz76Oq4+PNN99Ul9u5c6fH5wP35YwzztDHjh2rFxYWuv2fuOKKK/x+fnzdN1+eR19v05OXX35Z7Qdu25tFixa5/a/w9XZ9PTZ8ORYDeb3x9bGp7PZvueUW/cQTT6x0v4iIiMIVK2OJiCjqXHjhhWpKo/GFKbunnXaamvKNqe1YwMeobkJlJSqrUN1mwMIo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cYXnDPuJfcLfiLfLVPW81ubfh6fTjWMZgbARuHk7bvE3hNs0Kuvx2GEfPU1hr+z58ffYrep59OU2PcH9QRA5cOBANTvAE7SnwG3j+PX2wYsvt1vVseHPsejP642v++jp9rFwHD4sQHsOzFohIiKKNAxjiYiIwhD6P2KqOipyHav1EP4OHTpUVU1iim40CuS+oyoU01YXLlwokcwxjCWi2IU2JOihipkcgQTo0QwVvb/99lt5VTIREVGkYZsCIiKiMIQpm1gt+uGHH1YVZugFiR6CTzzxhKp+83eRoWi872gPgcACvXwxLRqruhMRRYPx48ertgf4YObSSy+t7d0JG6jixeJfCKoZxBIRUaRiZSwREVGYQsiIXpBLlixRUzUBC1Xde++9Tgv1xPJ9x2mYzowpq1hUyFh9O1KxMpaIDFgYDL3JsegcPqQiUR/SIZDFh3NERESRimEsERFRmEMFKPrq4c14rE1Xreq+oxcreidW1uc3ktR2X1UiCi/79u1TPbPR55xEzZJAL1pv/ZGJiIgiAcNYIiIiIiIiIiIiohCI7Ll8RERERERERERERBGCYSwRERERERERERFRCDCMJSIiIiIiIiIiIgoBhrFEREREREREREREIcAwloiIiIiIiIiIiCgEGMYSERERERERERERhQDDWCIiIiIiIiIiIqIQYBhLREREREREREREFAIMY4mIiIiIiIiIiIhCgGEsERERERERERERUQgwjCUiIiIiIiIiIiIKAYaxRERERERERERERCHAMJaIiIiIiIiIiIgoBBjGEhEREREREREREYUAw1giIiIiIiIiIiKiEGAYS0RERERERERERBQCDGOJiIiIiIiIiIiIQoBhLBEREREREREREVEIMIwlIiIiIiIiIiIiCgGGsUREREREREREREQhwDCWiIiIiIiIiIiIKAQYxhIRERERERERERGFAMNYIiIiIiIiIiIiohBgGEtEREREREREREQUApZQ3AgRhYc//vhDXnrpJfXz3XffLR06dHC7THFxsdxwww1SUlIiM2bMkO7du0u42rlzpzz00EOVXubVV18Vk8n5c6evv/5a/vrrL7n55pulNmzatEkef/xxt9Pj4+OlQYMGMmDAABkzZoyYzeag3/Y333wjLVu2LH9eFy5cKPPnz5f/+7//k7i4OAmFDRs2qNvdtWuXaJomrVq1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fG/7SkREREQcy3IsG/7YpoCIiIicoEcsWhNUBYFsXrH98qd2Cd6Kpgb0jh006ERZvfoPufjiy52m9p933kR13oYN62TChCkyZMjJ8tBD90lWVqYUF5fI+PET5aqrrheTyaQqUnEeplcVFhbIuHET5frrb5L58+fKjh3bZc6c99WiEOedN81tH1xvp1+/ATJ79oNy9OgRKSoqkhEjzpIbb7xF9X4955zxMmfOp9KqVWt13aeeekyOOaabFBUVut2O433Bz6NGjZEff1ws+fl50qlTF3n66RckOTlFVqz4TR5++L8qrK1Tp466PFodXH319UF/vImIiIiiAceyFTiWDU8MY4mIiGLML9s0+XClSQrdC0gVLNSFqFW8VMU60+Wln0zy3gr3cxLjRM473iaDOwYe1KamNiqvCnXVrl0HeeSRJyU/P18uuuhcGTXqbLnoostUJeqNN14l7dt3lDPOGCH33HO7TJ58jlxwwUWqOvW222aogPayy66SVatWytlnj1PX9ca4nSNHjsjUqePk0kuvVNvDtm688Wr58MN35cILL/F6fV9uByHsggWL1H255JLzZfHi7+S0086Q//73brnhhptk5MjR8s8/m+Tqqy+t8f62REREROGMY1mOZSMdw1giIqIYs2CNSfZmB6vXqybFVpHMPC+3tdYkgztaA9661WpVi3p5MnDgYPV927YtkpGRLsOGna5aBcDJJw+VxYu/ldat20peXq6ce6696rVhw1R59dW3/doH43bWr18jCQkJKog1toXtzps3p9Iw1hdjxoxXrRnq1asnxx3XQw4dypDVq1ep+44gFo45pqucdNIp1bodIiIiokjHsSzHspGOYSwREVGMGd/bJh9UURmLgNXXyth4s0jdRM+VseN6VfRZDcTu3f9K8+YtPZ6HMBTQmgB9XW+99T9O57dq1Ub1aq1Xr76YzeaA98G4HVStGj8bGjRoWL7AmCvsk68Qwhqwr2hLcPRojtq+a6UwERERUSzjWNY/HMuGH4axREREMQZtAyqrVv1xsybPLPE1vNTk6lOsNdIztqCgQJYt+7nK/qjNmrVQPVvfeWeuqlwFVMPm5eWpHrEIa/F7SkoddR7CUwSeCGnRl9ZXLVq0kn379qpFwBIT7enz9u1bpWnTZupnbLO4uKj88lgwzODP7RhatrTfHhb2wv2Df//dIZ07H+P3toiIiIiiBceyHMtGOvtSyURERERlBnfQJSUey3NVHrDifFwOlw+G7Oxs1WZg165/5Y8/fpebb75e2rZtp/q+VgbT9xFQPvjgPbJp00a16NU111wuX375mbRp00569Ogls2c/JJs2/S1Ll/4ol146TfVfBYSqWFwLbQ6qctxx3dX+zJx5n7od9HV9//13ZOzYCer8jh07y9tvvy6bN2+SDz54R7VPMPhzOwbsd7NmzeSJJx5R2/zww/dU71kiIiIi8o5jWY5lwx3DWCIiInISbxG5cZi9vYC3QNY4HZfD5asL1aWLFn2pAtg77rhJ3nrrNdWr9dFHn1K9VI3K1Li4+PKqUeN0eOyxp9U2/ve/R+T111+WM88cqRbzglmz/ieNGjWSxx6bKXPnfiDXXTdDjj/+BHXexIlT5fffl8vnn3/qcb8cbwfVrU888axqFfDYYw/Lp5/Ok5tuuq28p+tdd90vxcUl8vDD/1WLiJ1//nSpW7eux9txvC+OPwO2b1Ttzpr1hKrwffjhB9RCZqeeOkzi4ysuS0RERETOOJblWDbcabo/Dc1ikNVqk6wsL6uSBBHecCUkWKSoqNSvHnNE4YjHM0WTSD+eS0qKJTNzvzRq1Nwp8PPF7zs1eXaJSfKKNRW+olbW+I6KWASxx7eLvMckUqA9QXr6QRUIG2688Wo59dTTZPz4SdU6poN5LHs7xlJTU8Rs5uf+tY1jWaLYe+0niqbjmWPZyMWxrHfsGUtEREQeDWinyxsXWuXX7Zqs2KHJ0SJd6iaInNDepqZ/BaMilrxDb9oLLpgsN954i/Ts2VtWr14pf/21Xu64414+bERERERV4Fi2dnEs6x0rY6vAagKi2Pv0lSiajufqVBNQ7UNrgzlz3lcVss2bN5dp0y5WwWx1sDI2tnAsSxR7r/1E0XQ8cywb2TiW9Yw1LURERERhasCAgeqLiIiIiCjScCzrGRt5EREREREREREREYUAw1giIiIiIiIiIiKiEGAYS0RERERERERERBQCDGOJiIiIiIiIiIiIQoALeBEREZETrWCPaMVZPj8qenyq6Emt+CgSERERUa3jWJbCHcNYIiIichq8Jv0wRDRbkc+Pim5KkIKhy6odyObkHJEPP3xPfv99uRQWFkinTp1l2rRL1Pfq+PffnfLIIw/J4cOH5cknn5MZM66Vxx9/Wtq0aed22ccee1g6deoiEyZMlmiSn58nyckp6ucpU8Z6vf9EREREkYxjWY5lIwHbFBAREVE5VMT6E8Sq69iK/Kqk9SQz85Bceuk0SU8/IDfffLs8/PDjKiy8+upL5Z9/NlVr2++//7Y0apQm//vfM9K0aTPJyEiX0tJSr4FwXl6eRJNHH50pP/64pPz3yu4/ERERUSTjWJZj2UjAMJaIiIhq3fPPPy0dOnSUe+99SLp16y7t2rWXSy+9Uk49dZi89dar1dp2dna29OjRU1q1ai1ms1nmzl0QU1WhO3fucPr9o48+i6n7T0RERFTTOJatOTujcCzLNgVERERUq4qLi+Xnn3+QmTMfdTtvxozbJD4+Xv2clZUpr776f7J+/RqpX7+BaiVw2mnD1XlTp46Tyy+/WhYsmC9Hj+bIwIEnypVXXiuzZz8of/zxu6xb96esX79O3cZ1111RPk1/7949avC8Y8c2GTBgoFPFaG5urrzyyguyZs1qdXvnnjtNBg8eUuntmUwmOXw4S1566TlZv35t2fUukFNOGVblNl1NmnS2TJgwRRYu/EImTpwip5wy1Ov9Hz9+lLz44mvSvHkLp3YL6ekHZdOmjWoQi+rjadMulmuvvbz8/ld2Pw4c2C/PP/+UbN++TXr06CVpaY0lMTFRbYOIiIiIOJblWDYwrIwlIiKiWoVp80VFRdK2bXu385KTk8VisaiQ9MYbr1a9ZB98cLZMmXKePPnko/LDD9+Xb2Pu3Pfluuv+I1dddZ18+unHsmzZz+p3BIm4/M0331F+WWwPXzfffL00atRIZs9+Qpo1ay6//LK0/LbvvPNmFWbef//DMmXKuTJr1n9l3bo1ld4e3Hbbf1SP1pkzH1NB7MyZ/5XNmzdVuU1PjwtCZNzfgQMHV3n/rVarW7uF88+frnruXnTRpeV9cB3bFHi7Hzj/lltukLp166uWER07dpJ3331ThclERERExLEsx7KBY2UsERFRjDHv+0LiNz8mUuqhN6qtJKBtJqw4X8QU53yiJUWKu9wu1hajK72uzWZT3zVN83qZtWv/VMHha6+9IwkJidKhQyfZt2+vfPzxXBk69HR1mUsuuUK6du2mfj7++AGyfftWOfnkUyUhIV7q1KkjDRs2dNomQtDs7MNy4423SFxcnLRv30GWLv1Rnbdly2Z1/ldfLVbXRRiJCtF58+ZIz569vd4eWiHguk8//aKkpNiv16tXX0lISPBpm65QGYv2DatWrazy/ntSt25dsVjipG7demp/PPF0P3A9VPjedNNt5Y/N8uW/VvIsEhEREYUGx7J2HMtG7liWYSwREVGMidv2ophytwZ1m6biQ55va/uLVYaxjRs3UdWv+/fvK59mbzh06JAcOLBPBZHNmrVQQaQBg6p58z4s/71Jk2blP+NyjpWinhw8eECaNGmqBmgGozoXQaeu6zJt2pTy81C9i8tXdnvYZmpqI6fgs0GDBj5v09NjA77c/0B5uh/256Klx8eGiIiIqDZxLGvHsWzkjmUZxhIREcWYko7Xirb5Ua+Vsd6C1crY4tM8VsaWdLimyuuiD2mfPv1kyZLvpW/f/k7nLVjwsSxd+pNcf/0M1TMWYaZRQXvoULqqMDVUUljrUYMGDSUrK8tpm0eOZEvLlq1VgIpA9eWX33S6DhYAq+z2EMSiRQAGgY6Xtd9e1dt0hd6tgH6tld1/nOYYPh896ns7AW/3A7fnCL+jlQMRERFRbeJY1o5j2cgdy7JnLBERUYxBpWrBqUul4PTVbl9FJ7wf0DZxPbftnbq0yqpYAxaRWrToC/n44zmqXylCx59+WiIffviuXHbZlXLccT1UMInfcR4qZufM+UBOOulUCVTfvv3UNufMsd/nv/7aUD59qWvXY1W/2u+//0ZVp2Ka/6uvviQffvhepdtESwEM/rCfkJOTIzNmXKt6uwa6Tajq/qO6dtmyn9TPGzdukA0b1pZfFxUBhYWFfj02vXv3Vc/Dl19+pn7ftOnv8u0TERER1SaOZe04lo3csSzDWCIiIqp13bp1l0ceeVK++upzOfPMU2T48JPlhReekbvuul8FjklJSWohqUWLvpQzzzxVpk4dK7169Zbp0y8N+DYxjenhhx+TTz75SIYPP0VmzrxP+vTpX37erFn/k++++1rd3ogRp6r+shdeeHGl20Tw+eCDj8i33y5S2xw3boS0bt1GTj55aMDbhKru/zXX3CDvv/+O2uZTTz2ubs8wYMBAee65J+Wppx7z+bFBtfK99z4or776ono+/ve/2dK9ey/VToKIiIiInHEsy7GsPzQd5RXkldVqk6wsD9M4gwzTCxMSLFJUZK8GIopkPJ4pmkT68VxSUiyZmfulUaPmEhcXX+XlTUfWSdLSM/2+nYKTvhFb/Z4SDOijWlpa4nXBqby8XHVf4uMr7g96qjZsmFoeFqIi1Ww2qW2g9QAuj6pUT5fF84rWAvXq1Zfc3Fx1veTklPJt5+fnq9Mc+7VWdnuO+4nreAowPW3TlettVHb/jftx9GhO+f0wmbTy+4H7h0XEcHuHDmWoaW3YblX3A4urYVv16tWTO++8WXr16iPnnHOBT8dYamqK2hbVLo5liWLvtZ8omo5njmU5lo3GsSzLG4iIiCis2AdaCV7P9xTSGgtdGTDgMtSv36DSy+JNinEZrLzqyghxfb29yvazsm1WdRtVbRf3A0EsOPbSte9ffaftGm/GvN0PrD576aXT5IknnlMLhW3Zsln++GOlXHjhJVXud6zKzMyUjIwMadu2rapkrgreGOzZs0eaN28u9etXPD+wYcMGNbXOUcuWLaVx48ZB328iIiIKLo5l7TiW9Y5hLBEREZXT41NFNyWIZivy+VHB5XE9ih6oMBg9eqxcccVFkpAQL6WlVrnkkivk2GOPq+1dCzuouLj//vvlyy+/VGEpFoV78MEHZdSoUV6v89xzz8kbb7yhAtZdu3bJxRdfLDNmzFDnFRQUyOTJk+WYY45xqn6+6KKLKt0mERERcSxLkTGWZRhLRERE5fSkVlIwdJloxVn+BbhJrfgoRhkMWNGTFtO9UDFrNptre5fC0jvvvCPLli2Tr7/+Wpo2bSqfffaZ3HbbbdKzZ09p1cr97+LTTz9VQSyu16NHD1m/fr2ce+650q9fPzn55JNl69atqnL5gw8+8KmCmoiIiCpwLEuRMJZlGEtERERug1iGqwQYtDZs2JAPRiU++ugjVcmKIBbGjh0rr732mixYsECuu+46t8u/+eabcv7556sgFvAd19+2bZsKY7ds2SItWrRgEEtERBQgjmUp3MeyDGOJiIiIiAKAvq/bt2+X445znvJ27LHHqr6vro4ePSr//POP3HvvvVJcXCw7duxQPWPR5sCAMLZDhw5q23v37lWtDFx7ABMRERFR5GIYS0REFAN03Vbbu0BRKhJXZg6Ww4cPq/vvWnGB3xHSukK4Cps3b1atDNCGAD1jzzvvPLnjjjvUImw4D19jxoxRC4H9+++/MmnSJLnnnnvKVwr2F7Zb03ATxpdIzd8eUU3i8UzRJNKPZ+M1jGNZqumxLI61UIyZgGEsERFRFLNY4kTTTHLkSKbUqdNAzGZLyAYZFJ7w9AcrP8XgNTf3iHpzh2Mr1qC6FVx7kOH30tJSt8tjcS6YM2eOam+ABb9QCTt16lRp166d6h2LAHbkyJFy++23q+38/fffqq0BLnvttdcG9HwnJITmubFYzEE7tohqG49niiaRfDzHx5skK8usxrJ16zYsG8vW9l5RtNB1kby8I2IymSQ5OUFMpooxXU0eZ2ExarZarfLLL7/IwYMHpXv37mpqlycYwM6fP9/jeXXr1lU9ugCDW2NwbOjfv7907dq1BvaeiIgofCF4bdSomRw5kiVHjhyq7d2hsICRZTDfkWnSsGFjNYiNNSkpKep7YWGh0+n43TjPUWJiovo+bdo0Fa5C586dZfTo0WoBMISxzz//vNN1MC6eMGGCOj+QMBZvMoqK3IPhYDOqroqLSyP2DT+RgcczRZNoOJ4xls3OzpTs7Iza3hUKk/c3elAPZk1SU5tISQm2WTFmSk6Ol6gNY9EPa/r06So8xWD0kUcekQsuuEBmzJjhMbR1nfKF0xDQDho0SIWxR44cUX24xo0b5zQIxraJiIhitToWAwybzSo2G9sVxDK8GYuPtwT1DRkqVGIxiIUmTZqogHX//v1Op+/bt0/atGnjdvlWrVqp7w0aNHA6HSv8ouVBUVGRqoTt1KmTU59YFB3k5eWFeSsJvDGyh7+x3LqCogWPZ4omkX88Y6zBsSzV9Fg2lH8ftR7GvvDCC+oOI1CNj4+XdevWyTnnnCNnnHGGqpJ1hEHpfffd53Taiy++KPXr15dZs2ap3zHVC/20HnroIbU9IiIisn+CjIGGy2xqisHjAANYXTdH7BuycIKB+8CBA2XZsmWquhUQmq5atcptzGqEqr1795aff/5Zhg8fXn76H3/8oca9eH4uuugi+c9//qO+A54nzCDr27dvCO8ZERFReOFYlqJpLFvrYezChQvl0ksvLQ9Oe/bsKb169ZKvvvrKLYx1tXv3bhXGzpw5s3yqFxY8aN26NYNYIiIiIqpx11xzjerp2rRpU+nTp4+8/vrraiyKvq+QkZGhFu7q0aOH6gF76623qrFvo0aNVJCLMe/WrVvl0UcfVePXq666Sp599ln1M7bzySefqEW8nnjiCT6bRERERFGgVueUZWdny4EDB9RULEcdOnSQTZs2VXn9J598Urp06VLeK9aojMX21q5dq6ptly9fzimZRERERFQjUETwzjvvyM6dO+WNN95QoSu+Y6YWrFy5Us3gMvrKYh0DLOCFMTBmiMG8efOkbdu26meEsbNnz5YVK1bIK6+8Ig0bNlRjWgSzRERERBT5arUyFv1djSlbjvC7cZ43e/bskW+++Ub+97//Oa0KjTAWQSwW+0pLS1PTulq2bCmvvvqq6scViFCsOm001bbfFJcGpMjG45miCY9niiY8nmsGWgh4ayMwatQo9eW6KBcqYb0588wz1RcRERERRZ9aDWONRURcF33wJfz86KOPVNjqOlBFtcGUKVNkzJgx6neEuljMC6Htgw8+6Pc+YlcSEkLzMFks6HkRkpsiqnE8nima8HimaBKq4zkEn2UTEREREUWcWg1jjYpY19Vh8bvjCrKefPvttyqIRe8tR1jwwBEW9zrrrLNUFW0g8GalqKhUQlWpEswV4YhqC49niiY8nimahPJ4Tk7mQqpERERERGEVxqKytUGDBrJr1y4ZMGBA+en4vXPnzpUu3LVjxw7573//6xbifvrpp3L66adLs2bNyk/HCmtG365AhGaFNk29KbJ/MY2lSMfjmaIJj2eKJjyeiYiIiIhidgEvGDZsmCxcuLA8gMRqs6tWrVKne7N+/XrV2qBnz55OpycnJ8uLL76oFlEwoHcsqmJPOeWUGrwXRERERERERERERGFcGQvXXXedTJ48WS677DLp06ePfPLJJ6qy9cQTT1Tnb9q0Sf744w/VBzY+3j7dDavVovIV4atrr1lUy95yyy2SnZ2tVp1F0JuUlCTXXHNNrdw/IiIiIiIiIiIiorCojG3ZsqV8/vnnMnDgQMnPz1dB6hNPPFF+Phbg2r59e/liX9CpUyc5//zzPW5v+PDhanvt27eXnJwcufjii2X+/PlSr169kNwfIiIiIiIiIiIiIk80nQ1KK2W12iQry3mBsZqAqt6EBItaLIxPCUU6Hs8UTXg8UzQJ5fGcmpoiZnOtf+4f8ziWJfIfX/spmvB4pmiiRclYliNkIiIiIiIiIiIiohBgGEtEREREREREREQUAgxjiYiIiIiIiIiIiEKAYSwRERERERERERFRCDCMJSIiIiIiIiIiIgoBhrFEREREREREREREIcAwloiIiIiIiIiIiCgEGMYSERERERERERERhQDDWCIiIiIiIiIiIqIQYBhLREREREREREREFAKWUNwIEREREVG4KCoqkiVLlsgvv/wiO3bskOzsbKlXr540b95cBg8eLMOGDZPU1NTa3k0iIiIiikIMY4mIiIgoJhQXF8u7774rb775pmRkZEjTpk2lXbt20rZtWzl69Khs3LhRFi5cKBaLRSZNmiRXX321ugwRERERUbAwjCUiIiKiqLdp0ya59dZb1c/Tp0+Xs846S1q0aOF2uaysLFUxO3fuXBk1apTcd999Mnbs2FrYYyIiIiKKRgxjiYiIiCjqPfzww3LllVeqEFbTNK+XQ3uCs88+W32tW7dOZs6cKX379pXWrVuHdH+JiIiIKDppuq7rtb0T4cxqtUlWVl6N3w7eFCQkWKSoqFT4lFCk4/FM0YTHM0WTUB7PqakpYjaHz1qxJSUlEhcX5/f18DhZrVbVuiAScSxL5D++9lM04fFM0USLkrFsZI4qiYiIiIj8gAE7Fu7yVXx8vBrw4ytSg1giIiIiCj8cWRIRERFR1EN7gl27dvl8+W+//VYt7EVEREREFEwMY4mIiIgo6l1xxRWSk5Ojfs7Pz5cXX3xR+vTpI2eccYY0btxYjhw5onrEfvnllzJx4kRJS0ur7V0mIiIioijEnrFVYJ8togD+sbAHMkURHs8UTaKlz1Z1zZo1SwWzjzzyiNt5ixcvVot2LVmypNKFviIFx7JE/uNrP0UTHs8UTbQoGcuG5wiZiIiIiKiG/Pbbb3Leeed5PO+0005TlbPp6el8/ImIiIgo6BjGEhEREVFMSUlJ8do/dv/+/ZKbmyt169YN+X4RERERUfRjGEtEREREMQV9Yh966CH54osvVBUsFBcXy/Lly1Vv2dNPP12Sk5NrezeJiIiIKApxAS8iIiIiiinTp0+Xv/76S2655Rb1O4LXgoIC1XsMi3o98MADtb2LRERERBSlGMYSERERUUyxWCzy5JNPykUXXSRLly6VjIwMqVevnvTr109OOukkMZk4eYyIiIiIagZHmkREREQUk9AXFv1jURl78cUXq9NKSkpqe7eIiIiIKIqxMpaIiIiIYs4TTzwhr776qmpNAFOnTpWZM2dKXFycvPHGG9KsWbPa3kUiIiIiikKsjCUiIiKimLJgwQJ577335O6775YlS5ZImzZt1OnPPPOMqpRlz1giIiIiqimsjCUiIiKimPLpp5+qIHbSpElOp3fr1k1eeuklGTZsmBQXF0t8fHyt7SMRERERRSeGsUREREQUU7BgV/fu3T2el5aWpnrJZmZmSvPmzX3aHi47f/58OXjwoNrumDFjxGw2e718Xl6eCoR37NghrVq1ksmTJ0udOnUC3h4RERERRQ62KSAiIiKimIKQ9ccff/R43qZNmyQnJ0caNWrk07b27t2rwtINGzZI06ZN5cUXX5TrrrvO6+UPHz4sEydOlIULF0rr1q3l+++/V78joA1ke0REREQUWVgZS0REREQxBeHnrbfeKrm5uTJ69Gix2WzqZwSjs2bNkpEjR/rcouD5559X7Q2effZZ9TuC1OHDh8vSpUvlpJNOcrv8c889pxYJe+utt9RtnHfeeaotwrx58+Siiy7ye3tEREREFFlYGUtEREREMWXUqFFy2WWXyWuvvSZjx46VPXv2yIQJE+Taa6+VJk2ayD333OPztrAAGMJSQ7NmzaRfv34q2HWl67p89dVXMm3atPKwF98fffRROe644/zeHhERERFFHlbGEhEREVHMmTFjhowbN05++uknSU9Pl+TkZOnVq5cMGTJENE3zaRuHDh2S7Oxsadu2rdPpaD+wfft2t8vv27dPXb5nz56qTcHq1aulZcuWqlK3Xr16fm+PiIiIiCIPw1giIiIiiimlpaVisVikffv26itQR48eVd8R5DpKSUkpP89RVlaW+v7YY4+pRcL69Okjixcvlrfffls+/vhjv7fnK1/D5erATRhfIjV/e0Q1icczRRMezxRNtCgZbzCMJSIiIqKYMmXKFNUWAC0K+vfvX+2QE+0HHOF3hL2u0JsW0tLSVCALF154oYwfP171kr344ov92p5v+yiSkBCaIb/FYhaXXSeKWDyeKZrweKZoYgnReKMmP8tmGEtEREREMQULZs2dO1c++ugjadOmjQpl8YV2AP5o2LCh+o7Fvxzl5ORI/fr13S6PVgTG7RtMJpNqjfDbb7/5vT1f4M1KUVGp1DSjSqW4uJSBLEU8Hs8UTXg8UzTRQjjeSE72bTHXQDCMJSIiIqKYct1118k111wjK1askM8//1zefPNNef7551WVLPrIjhgxQurUqVPldhCQYoGtbdu2yaBBg8pPR39XLLrlCmEvWhC4thzIz89XC3n5uz1fuVba1gxNvSmyf7E8liIdj2eKJjyeKZpoUTHeMNX2DhARERERhRoqUhF4zp49W3799Vd5+umnJTU1VR588EE58cQTZf/+/T5t56yzzlIVtnl5eer3VatWydq1a2X06NFul0WrAZz+/vvvS0FBgToNi3YtWrRIhg8f7vf2iIiIiCjysDKWiIiIiGLawYMHZceOHbJnzx4pKipSrQvi4uJ8uu7VV18ty5cvV20OjjnmGNVu4IYbbpBjjz1WnY+g96uvvpJ7771XEhMT5dZbb5WrrrpKhau9evVS1bm9e/eWadOm+bQ9IiIiIopsmh7Jdb0hYLXaJCvLXplQk7AABBZXQE8vPiUU6Xg8UzTh8UzRJJTHc2pqipjN4TsJKyMjQxYuXChffvmlrFu3TrUlGDlypGpT4O+iXqWlpSpAPXz4sFoYrEOHDuXnbdmyRdasWaPCVbQiADz2qHhF+Nu+fXsVyvq6PX9xLEvkP772UzTh8UzRRIuSsSzD2CpwAEsUwD8WfrhAUYTHM0WTaBnAVtdNN92kWgPA4MGDZfz48XL66aerytVow7Eskf/42k/RhMczRRMtSsayEdemAJUC3p4Qs9kc8v0hIiIiosiCBbNmzJihqlWbNm1a27tDRERERDEkLMLYOXPmyCuvvCLp6elqKtb9998v3bp1c7scFjg4+eST3U63Wq1q+pZR4eDr9oiIiIgo9vzf//1fbe8CEREREcWoWg9jv/32W3n88cfl+eefl+7du8sLL7wgl156qXzzzTdSr149p8umpaXJxo0bnU5Dj6/zzjtPbr75Zr+3R0RERESx4ZNPPpEzzjhD6tatq37Oycmp9PITJ05UlyUiIiIiiqow9o033pApU6bIoEGD1O+33XabCk4XLFggF154YaXXLS4uVivSYqEF9Pmq7vaIiIiIKDq99NJL0q9fPxWw4uddu3ZVevmhQ4cyjCUiIiKi6Apji4qKZP369apy1WAymdSKsn/88UeV4ekHH3wgmZmZahGGYGyPiIiIiKLTp59+KsnJyeU/22y2Si9fp06dEO0ZEREREcWSWg1jEaRiQa7GjRs7nY7f165dW2VV7KuvvqpaFKSmplZ7e5XB4mA1DTdhfInU/O0R1SQezxRNeDxTNInl49kxXDV+3rFjh/z0009qnYHLL79ctb8aOHCgJCQk1OKeEhEREVE0q9UwtqCgQH2Pj493Oj0uLk5VuVZm4cKFcuTIEZk2bVpQtucN3qwkJITmYbJYzKLrIbkpohrH45miCY9niiahOp5D8Fl2tTzxxBPqg3297MGYOnWqzJw5U40b0faqWbNmtb2LRERERBSFajWMTUxMVN9LSkrcql6TkpIqve4XX3whQ4YMcaqCrc72vMH4vKioVGqaUaVSXFzKQJYiHo9niiY8nimahPJ4Tk52/nA8nGAtgffee0/uvvtuGTZsmFx00UXq9GeeeUbuv/9+eeCBB1RfWSIiIiKiqApjEaRaLBbJyMhwOh2/V1aNkJubKytWrJCHHnooKNurilExUbM09abI/sXyWIp0PJ4pmvB4pmjC49noGYsgdtKkSU6PTrdu3VQIi4AWH+a7zrYiIiIiIqouk9QiDHB79Oghq1atKj/NarXKmjVrpH///l6vt2HDBlX9esIJJwRle0REREQUO/BBfffu3T2el5aWJnXr1lVrERARERERRVUYC5gW9uGHH8p3330nhw4dkocfflgFqOPGjVPno0oUi3I52rRpk9SvX19atGjh9/aIiIiIKLY1b95cfvzxR4/nYZyZk5MjjRo1Cvl+EREREVH0q9U2BTBixAjJysqSRx55RA4fPqyqFN58883yVW7fffdddR7aEqBKAVCp0LJly4C2R0RERESxbeLEiXLrrbeq1lejR48Wm82mfv7+++9l1qxZMnLkSLYoICIiIqIaoelsUFopq9UmWVl5Nf9EaJokJFjUYmF8SijS8XimaMLjmaJJKI/n1NQUMZtrfRKWV0899ZS8/PLLbo9Dnz595JVXXpF69epJNOBYlsh/fO2naMLjmaKJFiVj2VqvjCUiIiIiCrUZM2aoNlY//fSTpKenS3JysvTq1UuGDBmiBvpERERERDWBYSwRERERxaT27durL0NhYSGDWCIiIiKqUeE7d4yIiIiIqIYsXrxYxo8fL7t27So/bdKkSXLfffdJcXExH3ciIiIiqhEMY4mIiIgopvz6669y3XXXSdu2baVBgwblp1988cWybNkyeeyxx2p1/4iIiIgoejGMJSIiIqKY8s4778gtt9wiTz/9tNNCXRMnTpS33npLPv74Y7FarbW6j0REREQUnRjGEhEREVFM2bt3rwwePNjjeW3atJE6depIRkZGyPeLiIiIiKIfw1giIiIiiilNmjSRlStXejxv9+7dkp2d7dS+gIiIiIgoWCx8KImIiIgolowdO7Z8oa7hw4dL48aNpaioSNauXSuPPPKIOi0xMbG2d5OIiIiIohDDWCIiIiKKKWPGjJF//vlHnnjiCXn88cedzuvXr5/cf//9tbZvRERERBTdGMYSERERUcy59dZb5dxzz5Vff/1V0tPTJSkpSXr27CnHH398be8aEREREUUx9owlIiIiophUUlIi+fn56mvChAnqO9oVEBERERHVFFbGEhEREVHMQYuCV199VXRdV79PnTpVZs6cKXFxcfLGG29Is2bNansXiYiIiCgKsTKWiIiIiGLKggUL5L333pO7775blixZIm3atFGnP/PMM5KSkiIPPPBAbe8iEREREUUpVsYSERERUUz59NNPVRA7adIkp9O7desmL730kgwbNkyKi4slPj6+1vaRiIiIiKITK2OJiIiIKKZkZGRI9+7dPZ6XlpYmdevWlczMzJDvFxERERFFP4axRERERBRTmjdvLj/++KPH8zZt2iQ5OTnSqFGjkO8XEREREUU/tikgIiIiopgyceJEufXWWyU3N1dGjx4tNptN/fz999/LrFmzZOTIkWxRQEREREQ1QtONJWTJI6vVJllZeTX+6GiaJgkJFikqKi1f1ZcoUvF4pmjC45miSSiP59TUFDGbw3cS1lNPPSUvv/yy2+PQp08feeWVV6RevXoSDTiWJfIfX/spmvB4pmiiRclYlpWxRERERBRzZsyYIePGjZOffvpJ0tPTJTk5WXr16iVDhgxRA30iIiIioprAMJaIiIiIYlL79u3Vl6v3339fhg0bpnrLEhEREREFE8NYIiIiIooJ69evl1dffVW2bt0qzZo1kwsuuECFrobMzEy566671OJeqJAlIiIiIgq28G3kRUREREQUJGvWrJFzzz1XtSUwm83y119/ydVXXy2LFi1S5+/du1fGjh2rgthJkyaxKpaIiIiIagQrY4mIiIgo6r377rvSvXt3eemll6Rhw4ZSUlIis2bNkqefflp69uwp06dPV6e98MILcvrpp/u17Xnz5qlFvw4ePKhu47777pOuXbt6vGxpaan07t1b3ZajO++8Uy666KIqzyciIiKiyMYwloiIiIii3o4dO9SiXQhiIS4uTm677TY5/vjj5ZJLLpEmTZqoXrFNmzb1a7vff/+9zJ49W5555hkVxCLMxfa++eYbqVu3rsf9QNC6YsUKadCggd/nExEREVFkY5sCIiIiIop6eXl50qpVK6fTkpKSpHHjxurrzTff9DuIhddee02mTJkiJ510kgp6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)

```
<Figure size 1400x500 with 2 Axes>
```

```
Saved: 04_routing_comparison.png

At T4 (most features available):
  Direct routing     Macro F1 = 0.6603
  Confidence routing Macro F1 = 0.6600
  Winner: Direct routing
```


## 8b. Uncertainty-Based Router — Model E as Tiebreaker

The previous router evaluation showed direct routing outperforms confidence routing.
However, Model E (SBERT) still has a role: when **Model D is genuinely uncertain**
(predict_proba close to 0.5), the game description may provide a useful tiebreaker.

**Design:**
- If Model D confidence ≥ threshold → use Model D prediction directly
- If Model D confidence < threshold → combine Model D and Model E probability
  vectors by averaging, then predict from the combined vector

**Threshold tuning:** We search across candidate thresholds on the training set
(using cross-validation) and select the value that maximises macro F1.
This avoids using the test set for threshold selection.


`In [9]`

```python
from sklearn.metrics import f1_score as _f1

# ── Load Model E and PCA transformer (needed for uncertainty router) ──────────
import joblib as _jl
from pathlib import Path as _Path

_models_dir = _Path.cwd().parent / 'models'
_data_dir   = _Path.cwd().parent / 'data' / 'processed'

# Detect PCA component count from saved filename
_pca_files = list(_data_dir.glob('sbert_embeddings_pca*.npy'))
if _pca_files:
    _pca_path = _pca_files[0]
    _PCA_COMPONENTS = int(_pca_path.stem.replace('sbert_embeddings_pca', ''))
    print(f'Found SBERT embeddings: {_pca_path.name}  ({_PCA_COMPONENTS} components)')
else:
    print('WARNING: No SBERT embeddings found in data/processed/')
    print('  Run notebook 05 first and download the output files.')
    _PCA_COMPONENTS = None

_model_e_path = _models_dir / 'model_e.pkl'
_pca_tf_path  = _models_dir / 'pca_transformer.pkl'

if _model_e_path.exists() and _pca_tf_path.exists() and _PCA_COMPONENTS:
    model_e   = _jl.load(_model_e_path)
    pca_tf    = _jl.load(_pca_tf_path)
    emb_pca   = __import__('numpy').load(_pca_path)  # full (20383, PCA_COMPONENTS)
    MODEL_E_AVAILABLE = True
    print(f'Model E loaded: {_model_e_path.name}')
    print(f'PCA transformer loaded: {_pca_tf_path.name}')
else:
    MODEL_E_AVAILABLE = False
    print('Model E or PCA transformer not found — uncertainty router will be skipped.')
    print('Run notebook 05 and copy model_e.pkl and pca_transformer.pkl to models/')

# ── Build T5 test matrix (T4 structured + SBERT PCA) ─────────────────────────
if MODEL_E_AVAILABLE:
    _emb_test = emb_pca[test_idx]
    X_test_E  = __import__('numpy').hstack([
        df.iloc[test_idx][TIER_FEATURES[4]].values,
        _emb_test
    ])
    print(f'T5 test matrix: {X_test_E.shape}')
```

**Output:**

```
Found SBERT embeddings: sbert_embeddings_pca50.npy  (50 components)
Model E loaded: model_e.pkl
PCA transformer loaded: pca_transformer.pkl
T5 test matrix: (4077, 103)
```


`In [10]`

```python
if MODEL_E_AVAILABLE:
    import numpy as _np
    from sklearn.model_selection import StratifiedKFold as _SKF
    from sklearn.metrics import f1_score as _f1

    # ── Uncertainty router function ───────────────────────────────────────────
    def route_uncertainty(game_t4_features, game_t5_features,
                          model_d, model_e, threshold=0.55):
        """
        Route prediction using Model D, falling back to Model E average
        when Model D confidence is below the threshold.

        Parameters
        ----------
        game_t4_features : 1-D array of T4 structured features (53 dims)
        game_t5_features : 1-D array of T5 features (53 + PCA dims)
        model_d          : fitted T4 specialist
        model_e          : fitted T5 SBERT fusion model
        threshold        : confidence cutoff (0–1)

        Returns
        -------
        prediction (int), confidence (float), model_used (str)
        """
        prob_d     = model_d.predict_proba(game_t4_features.reshape(1, -1))[0]
        confidence = float(_np.max(prob_d))

        if confidence >= threshold:
            # Model D is confident — use its prediction directly
            return int(_np.argmax(prob_d)), confidence, 'Model D (confident)'
        else:
            # Model D is uncertain — average with Model E
            prob_e    = model_e.predict_proba(game_t5_features.reshape(1, -1))[0]
            combined  = (prob_d + prob_e) / 2
            pred      = int(_np.argmax(combined))
            conf_out  = float(_np.max(combined))
            return pred, conf_out, 'Model E (uncertainty resolver)'

    # ── Threshold tuning on training set (3-fold CV) ─────────────────────────
    # We search candidate thresholds and pick the one that maximises macro F1
    # IMPORTANT: we tune on training data only — test set stays held out
    print('Tuning uncertainty threshold on training set (3-fold CV)...')
    print()

    candidate_thresholds = [0.50, 0.52, 0.55, 0.58, 0.60, 0.63, 0.65, 0.70]
    _cv3    = _SKF(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    _X_t4_tr = df.iloc[train_idx][TIER_FEATURES[4]].values
    _emb_tr  = emb_pca[train_idx]
    _X_t5_tr = _np.hstack([_X_t4_tr, _emb_tr])

    threshold_results = {}

    for t in candidate_thresholds:
        fold_f1s = []
        for tr_idx, val_idx in _cv3.split(_X_t4_tr, y_train):
            # Fit fresh models on fold training data
            _md = build_catboost()
            _me = build_catboost()
            _md.fit(_X_t4_tr[tr_idx], y_train[tr_idx])
            _me.fit(_X_t5_tr[tr_idx], y_train[tr_idx])

            # Predict on fold validation data
            preds = []
            for i in val_idx:
                pred, _, _ = route_uncertainty(
                    _X_t4_tr[i], _X_t5_tr[i], _md, _me, threshold=t
                )
                preds.append(pred)

            fold_f1 = _f1(y_train[val_idx], preds, average='macro')
            fold_f1s.append(fold_f1)

        mean_f1 = _np.mean(fold_f1s)
        threshold_results[t] = mean_f1
        print(f'  threshold={t:.2f}  CV Macro F1={mean_f1:.4f}')

    BEST_THRESHOLD = max(threshold_results, key=threshold_results.get)
    print(f'\nSelected threshold: {BEST_THRESHOLD:.2f}  '
          f'(CV Macro F1={threshold_results[BEST_THRESHOLD]:.4f})')
else:
    print('Skipped — Model E not available.')
    BEST_THRESHOLD = 0.55
```

**Output:**

```
Tuning uncertainty threshold on training set (3-fold CV)...

  threshold=0.50  CV Macro F1=0.6616
  threshold=0.52  CV Macro F1=0.6645
  threshold=0.55  CV Macro F1=0.6680
  threshold=0.58  CV Macro F1=0.6698
  threshold=0.60  CV Macro F1=0.6691
  threshold=0.63  CV Macro F1=0.6702
  threshold=0.65  CV Macro F1=0.6692
  threshold=0.70  CV Macro F1=0.6675

Selected threshold: 0.63  (CV Macro F1=0.6702)
```


`In [11]`

```python
if MODEL_E_AVAILABLE:
    import numpy as _np
    from sklearn.metrics import f1_score, classification_report

    # ── Evaluate uncertainty router on held-out test set ─────────────────────
    print(f'Evaluating uncertainty router (threshold={BEST_THRESHOLD:.2f}) on test set...')

    _X_t4_te = df.iloc[test_idx][TIER_FEATURES[4]].values

    preds_uncertainty = []
    confs_uncertainty  = []   # the router's OWN returned confidence per game —
                               # needed so avg_confidence means the same thing here
                               # as it does for every other row in routing_ablation.csv
    models_used        = []

    for i in range(len(test_idx)):
        pred, conf, used = route_uncertainty(
            _X_t4_te[i], X_test_E[i],
            fitted_models[4], model_e,
            threshold=BEST_THRESHOLD
        )
        preds_uncertainty.append(pred)
        confs_uncertainty.append(conf)
        models_used.append(used)

    preds_uncertainty = _np.array(preds_uncertainty)

    unc_macro = f1_score(y_test, preds_uncertainty, average='macro')
    unc_minor = f1_score(y_test, preds_uncertainty, pos_label=0)

    # Count how often Model E was invoked
    n_e_used = sum(1 for m in models_used if 'Model E' in m)
    pct_e    = n_e_used / len(models_used) * 100

    print(f'\n=== UNCERTAINTY ROUTER RESULTS (threshold={BEST_THRESHOLD:.2f}) ===')
    print(f'  Model E invoked for   : {n_e_used:,} games ({pct_e:.1f}% of test set)')
    print(f'  Model D used directly : {len(models_used)-n_e_used:,} games ({100-pct_e:.1f}%)')
    print()

    # Compare all routing strategies
    direct_d_macro = f1_score(y_test, fitted_models[4].predict(_X_t4_te), average='macro')
    direct_d_minor = f1_score(y_test, fitted_models[4].predict(_X_t4_te), pos_label=0)

    print(f'  {"Strategy":<35} {"Macro F1":>10} {"Minority F1":>12}')
    print('  ' + '-' * 60)
    print(f'  {"Direct routing (Model D)":<35} {direct_d_macro:>10.4f} {direct_d_minor:>12.4f}')
    print(f'  {"Uncertainty router (D + E)":<35} {unc_macro:>10.4f} {unc_minor:>12.4f}')

    gain_macro = unc_macro - direct_d_macro
    gain_minor = unc_minor - direct_d_minor
    print(f'\n  Gain from uncertainty router:  '
          f'Macro F1 {gain_macro:+.4f}   Minority F1 {gain_minor:+.4f}')

    print()
    print('Full classification report (uncertainty router):')
    print(classification_report(y_test, preds_uncertainty,
                                target_names=['Not Well Received', 'Well Received']))

    # ── Append uncertainty router result to routing_ablation.csv ─────────────
    # FIX: this used to append a fresh "T4+E" row every run without checking for
    # an existing one, so re-running the notebook duplicated (and could
    # contradict) the row. Now any existing T4+E row is dropped first, so the
    # table always holds exactly one — this run's — uncertainty-router result.
    import pandas as pd
    _results_dir = _Path.cwd().parent / 'outputs' / 'results'
    _rab_path    = _results_dir / 'routing_ablation.csv'
    if _rab_path.exists():
        _rab = pd.read_csv(_rab_path)
        _rab = _rab[_rab['available_tier'] != 'T4+E']  # drop any prior run's row
    else:
        _rab = pd.DataFrame(columns=['available_tier', 'strategy', 'macro_f1',
                                      'minority_f1', 'avg_confidence'])

    # avg_confidence: mean of the ROUTER's own returned confidence across the full
    # test set — same definition Section 8 uses for every other row (previously
    # this was Model D's raw confidence on only the first 100 games).
    _new_row = pd.DataFrame([{
        'available_tier':  'T4+E',
        'strategy':        f'Uncertainty (threshold={BEST_THRESHOLD:.2f})',
        'macro_f1':        round(unc_macro, 4),
        'minority_f1':     round(unc_minor, 4),
        'avg_confidence':  round(float(_np.mean(confs_uncertainty)), 4),
    }])
    _rab = pd.concat([_rab, _new_row], ignore_index=True)
    _rab.to_csv(_rab_path, index=False)
    print(f'Updated: {_rab_path.name}  (1 uncertainty-router row, no duplicates)')
else:
    print('Skipped — Model E not available.')
    unc_macro = None
    unc_minor = None
```

**Output:**

```
Evaluating uncertainty router (threshold=0.63) on test set...

=== UNCERTAINTY ROUTER RESULTS (threshold=0.63) ===
  Model E invoked for   : 1,252 games (30.7% of test set)
  Model D used directly : 2,825 games (69.3%)

  Strategy                              Macro F1  Minority F1
  ------------------------------------------------------------
  Direct routing (Model D)                0.6603       0.5214
  Uncertainty router (D + E)              0.6735       0.5337

  Gain from uncertainty router:  Macro F1 +0.0132   Minority F1 +0.0123

Full classification report (uncertainty router):
                   precision    recall  f1-score   support

Not Well Received       0.53      0.54      0.53      1151
    Well Received       0.82      0.81      0.81      2926

         accuracy                           0.73      4077
        macro avg       0.67      0.67      0.67      4077
     weighted avg       0.74      0.73      0.73      4077

Updated: routing_ablation.csv  (1 uncertainty-router row, no duplicates)
```


## 9. Save Models & Ablation Table

Models are saved as `.pkl` files using joblib. The tier ablation table is saved as
a CSV to `outputs/results/` — this is a primary research artefact referenced in
the thesis results chapter.


`In [12]`

```python
# ── Save specialist models to disk ────────────────────────────────────────────
model_paths = {}
for tier, clf in fitted_models.items():
    path = MODELS_DIR / f'model_{model_names[tier].lower()}.pkl'
    joblib.dump(clf, path)
    model_paths[tier] = path
    print(f'Saved: {path}')

# ── Build and save tier ablation table ────────────────────────────────────────
rows = []
for tier in [1, 2, 3, 4]:
    cv = cv_results[tier]
    ts = test_results[tier]
    rows.append({
        'model':                  f'Model {model_names[tier]}',
        'tier':                   f'T{tier}',
        'n_features':             len(TIER_FEATURES[tier]),
        'cv_macro_f1_mean':       round(cv['f1_macro_mean'], 4),
        'cv_macro_f1_std':        round(cv['f1_macro_std'], 4),
        'cv_minority_f1_mean':    round(cv['f1_minority_mean'], 4),
        'cv_majority_f1_mean':    round(cv['f1_majority_mean'], 4),
        'cv_auc_mean':            round(cv['auc_mean'], 4),
        'test_macro_f1':          round(ts['test_macro_f1'], 4),
        'test_minority_f1':       round(ts['test_minor_f1'], 4),
        'test_majority_f1':       round(ts['test_major_f1'], 4),
        'test_auc':               round(ts['test_auc'], 4),
        'cv_accuracy_mean':        round(cv['accuracy_mean'], 4),
        'cv_accuracy_std':         round(cv['accuracy_std'], 4),
        'test_accuracy':           round(ts['test_accuracy'], 4),
    })

ablation_df = pd.DataFrame(rows)
ablation_path = RESULTS_DIR / 'tier_ablation.csv'
ablation_df.to_csv(ablation_path, index=False)
print(f'\nSaved: {ablation_path}')
print()
print('=== TIER ABLATION TABLE ===')
print(ablation_df.to_string(index=False))

# ── Save routing ablation table ────────────────────────────────────────────────
routing_rows = []
for (avail_tier, strategy), r in router_results.items():
    routing_rows.append({
        'available_tier': f'T{avail_tier}',
        'strategy':       strategy,
        'macro_f1':       round(r['macro_f1'], 4),
        'minority_f1':    round(r['minority_f1'], 4),
        'avg_confidence': round(r['avg_confidence'], 4),
    })
# FIX (v4): this used to overwrite routing_ablation.csv using ONLY router_results
# (T1-T4 Direct/Confidence), which silently deleted the uncertainty-router 'T4+E'
# row that the previous cell had just appended and saved -- because this cell
# runs AFTER it. Now the uncertainty-router row is folded back in before saving,
# so the file is correct regardless of cell run order.
if MODEL_E_AVAILABLE and unc_macro is not None:
    routing_rows.append({
        'available_tier': 'T4+E',
        'strategy':       f'Uncertainty (threshold={BEST_THRESHOLD:.2f})',
        'macro_f1':       round(unc_macro, 4),
        'minority_f1':    round(unc_minor, 4),
        'avg_confidence':  round(float(_np.mean(confs_uncertainty)), 4),
    })

routing_df = pd.DataFrame(routing_rows)
routing_df.to_csv(RESULTS_DIR / 'routing_ablation.csv', index=False)
print(f'Saved: {RESULTS_DIR / "routing_ablation.csv"}  ({len(routing_df)} rows)')
```

**Output:**

```
Saved: C:\Users\3214h\Documents\fyp-steam-reception\models\model_a.pkl
Saved: C:\Users\3214h\Documents\fyp-steam-reception\models\model_b.pkl
Saved: C:\Users\3214h\Documents\fyp-steam-reception\models\model_c.pkl
Saved: C:\Users\3214h\Documents\fyp-steam-reception\models\model_d.pkl

Saved: C:\Users\3214h\Documents\fyp-steam-reception\outputs\results\tier_ablation.csv

=== TIER ABLATION TABLE ===
  model tier  n_features  cv_macro_f1_mean  cv_macro_f1_std  cv_minority_f1_mean  cv_majority_f1_mean  cv_auc_mean  test_macro_f1  test_minority_f1  test_majority_f1  test_auc  cv_accuracy_mean  cv_accuracy_std  test_accuracy
Model A   T1          13            0.6009           0.0077               0.4233               0.7784       0.6448         0.5944            0.4123            0.7766    0.6330            0.6799           0.0053         0.6762
Model B   T2          15            0.5966           0.0065               0.4191               0.7740       0.6490         0.5967            0.4209            0.7725    0.6453            0.6747           0.0047         0.6733
Model C   T3          47            0.6566           0.0068               0.5152               0.7981       0.7265         0.6538            0.5146            0.7931    0.7281            0.7149           0.0061         0.7098
Model D   T4          53            0.6695           0.0063               0.5313               0.8077       0.7382         0.6603            0.5214            0.7993    0.7383            0.7273           0.0078         0.7172
Saved: C:\Users\3214h\Documents\fyp-steam-reception\outputs\results\routing_ablation.csv  (9 rows)
```


## 10. Summary


`In [13]`

```python

print('=' * 65)
print('NOTEBOOK 04 — SPECIALIST MODELS & ROUTER SUMMARY')
print('=' * 65)

print(f'\nCLASSIFIER: CatBoost (tuned params from notebook 03)')
print(f'  depth={BEST_DEPTH}, learning_rate={BEST_LEARNING_RATE}, iterations={BEST_ITERATIONS}')
print(f'  l2_leaf_reg={BEST_L2_LEAF_REG}, scale_pos_weight={BEST_SCALE_POS_WEIGHT}')

print(f'\nSPECIALIST MODEL RESULTS (test set):')
print(f'  {"Model":<10} {"Tier":<5} {"Features":>10} {"Macro F1":>10} '
      f'{"Minority F1":>12} {"AUC":>8} {"Accuracy":>10}')
print('  ' + '-' * 72)
for tier in [1, 2, 3, 4]:
    ts = test_results[tier]
    print(f'  Model {model_names[tier]:<5} T{tier:<4} '
          f'{len(TIER_FEATURES[tier]):>10} '
          f'{ts["test_macro_f1"]:>10.4f} '
          f'{ts["test_minor_f1"]:>12.4f} '
          f'{ts["test_auc"]:>8.4f} '
          f'{ts["test_accuracy"]:>10.4f}')

print(f'\nTIER TRANSITIONS:')
for t_from, t_to, label in [(1,2,'T1→T2'),(2,3,'T2→T3'),(3,4,'T3→T4')]:
    d = test_results[t_to]['test_macro_f1'] - test_results[t_from]['test_macro_f1']
    n = len(TIER_FEATURES[t_to]) - len(TIER_FEATURES[t_from])
    print(f'  {label} (+{n} features): Macro F1 {d:+.4f}')

print(f'\nROUTING STRATEGY: {BEST_ROUTING} routing performs best (direct vs confidence)')

if MODEL_E_AVAILABLE and unc_macro is not None:
    direct_d = test_results[4]['test_macro_f1']
    print(f'\nUNCERTAINTY ROUTER (Model D + Model E):')
    print(f'  Threshold              : {BEST_THRESHOLD:.2f}')
    print(f'  Macro F1               : {unc_macro:.4f}  (Direct D: {direct_d:.4f}  '
          f'Gain: {unc_macro - direct_d:+.4f})')
    print(f'  Minority F1            : {unc_minor:.4f}')
    if unc_macro > direct_d:
        print(f'  → Uncertainty routing IMPROVES over direct routing')
    else:
        print(f'  → Uncertainty routing does not improve over direct routing')
        print(f'  → Model E is better used for explainability (see notebook 06)')

print(f'\nNEXT STEP: Notebook 05 → 06 → 07')
print('=' * 65)
```

**Output:**

```
=================================================================
NOTEBOOK 04 — SPECIALIST MODELS & ROUTER SUMMARY
=================================================================

CLASSIFIER: CatBoost (tuned params from notebook 03)
  depth=4, learning_rate=0.1, iterations=1000
  l2_leaf_reg=5, scale_pos_weight=0.5

SPECIALIST MODEL RESULTS (test set):
  Model      Tier    Features   Macro F1  Minority F1      AUC   Accuracy
  ------------------------------------------------------------------------
  Model A     T1            13     0.5944       0.4123   0.6330     0.6762
  Model B     T2            15     0.5967       0.4209   0.6453     0.6733
  Model C     T3            47     0.6538       0.5146   0.7281     0.7098
  Model D     T4            53     0.6603       0.5214   0.7383     0.7172

TIER TRANSITIONS:
  T1→T2 (+2 features): Macro F1 +0.0022
  T2→T3 (+32 features): Macro F1 +0.0572
  T3→T4 (+6 features): Macro F1 +0.0065

ROUTING STRATEGY: Direct routing performs best (direct vs confidence)

UNCERTAINTY ROUTER (Model D + Model E):
  Threshold              : 0.63
  Macro F1               : 0.6735  (Direct D: 0.6603  Gain: +0.0132)
  Minority F1            : 0.5337
  → Uncertainty routing IMPROVES over direct routing

NEXT STEP: Notebook 05 → 06 → 07
=================================================================
```

