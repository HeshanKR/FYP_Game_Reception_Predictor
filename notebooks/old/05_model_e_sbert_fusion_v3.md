# Notebook 05 — Model E: SBERT Text Fusion
## FYP: Adaptive Explainable Ensemble for Pre-Launch Steam Game Reception Prediction
### Heshan Ratnaweera | IIT Sri Lanka | W2082289 | 2026

> ⚠️ **Run this notebook on Google Colab with GPU enabled.**
> Runtime → Change runtime type → T4 GPU
> SBERT encoding 20,383 descriptions takes ~2 min on GPU vs ~35 min on CPU.

**Purpose:** Extend the T4 structured feature set with 50-dimensional SBERT text
embeddings derived from developer-written game descriptions, train Model E on the
combined 103-feature vector, and compare against Model D (structured only).

**Inputs:** `games_features_t4.csv`, `03_winner_hyperparameters.json` (from notebook 03 — both uploaded to your Google Drive)
**Outputs (download back to local machine):**
- `sbert_embeddings_raw.npy` → `data/processed/`
- `sbert_embeddings_pca{N}.npy` → `data/processed/`  *(N = selected component count)*
- `pca_transformer.pkl` → `models/`
- `model_e.pkl` → `models/`

> **Revision note (v2):** Fixed a hyperparameter-provenance bug — the same class of bug
> found and fixed in notebook 04. This notebook previously hardcoded
> `depth=8, learning_rate=0.05, l2_leaf_reg=3` (and a hand-typed `BEST_ITERATIONS = 1000`)
> as "best params from notebook 03" in three places (the PCA component search, Model E's
> `build_catboost()`, and the Model D / TF-IDF comparison baselines) — but notebook 03's
> actual `RandomizedSearchCV` winner is `depth=4, learning_rate=0.1, l2_leaf_reg=5`. Since
> Model D is rebuilt from scratch in this notebook (for the three-way comparison), it was
> silently trained on the wrong hyperparameters here too, even though notebook 04 already
> loads the correct ones. Fixed: this notebook now loads
> `03_winner_hyperparameters.json` (notebook 03's export) the same way notebook 04 does,
> so Model D, Model E, and the TF-IDF baseline are all trained with the actual winning
> hyperparameters and can't drift from notebook 03 again. Also removed a redundant duplicate
> `drive.mount()` cell.

---
## Contents
1. Colab Setup & GPU Check
2. Mount Google Drive & Load Data
3. Train-Test Split (identical to notebooks 03 & 04)
4. Prepare Descriptions — Strip HTML
5. SBERT Encoding
6. PCA Dimensionality Reduction (no leakage)
7. Build T5 Feature Matrix
8. Train Model E
9. Three-Way Comparison: Model D vs TF-IDF vs Model E (SBERT)
10. Ablation — Description Coverage Impact
11. Save All Outputs
12. Summary & Download Instructions


`In [1]`

```python
from google.colab import drive
drive.mount('/content/drive')
```

**Output:**

```
Mounted at /content/drive
```


## 1. Colab Setup & GPU Check


`In [2]`

```python
# ── Install required packages ─────────────────────────────────────────────────
# sentence-transformers is not pre-installed on Colab
# catboost and joblib are pre-installed on Colab but we confirm
import subprocess
subprocess.run(['pip', 'install', 'sentence-transformers', '-q'])
subprocess.run(['pip', 'install', 'catboost', '-q'])

print('Packages installed.')

# ── GPU check ─────────────────────────────────────────────────────────────────
import torch
if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    print(f'GPU available: {gpu_name}')
    print(f'CUDA version : {torch.version.cuda}')
    DEVICE = 'cuda'
else:
    print('WARNING: No GPU detected. Encoding will be slow (~35 min).')
    print('Go to Runtime → Change runtime type → T4 GPU and reconnect.')
    DEVICE = 'cpu'

print(f'Using device: {DEVICE}')
```

**Output:**

```
Packages installed.
GPU available: Tesla T4
CUDA version : 12.8
Using device: cuda
```


## 2. Mount Google Drive & Load Data

Upload `games_features_t4.csv` to your Google Drive before running this cell.
Recommended path: `My Drive/fyp_pprs/games_features_t4.csv`

If you used a different path, update `CSV_PATH` below.


`In [3]`

```python
from google.colab import drive
drive.mount('/content/drive')

import pandas as pd
import numpy as np
import warnings
import time
warnings.filterwarnings('ignore')

# ── Update this path if you saved the CSV elsewhere in Google Drive ───────────
CSV_PATH = '/content/drive/MyDrive/fyp_pprs/games_features_t4.csv'

df = pd.read_csv(CSV_PATH)
print(f'Loaded: {df.shape[0]:,} rows × {df.shape[1]} columns')

# ── Constants (must match notebooks 03 and 04) ────────────────────────────────
TARGET_COL    = 'reception_label'
DESC_COL      = 'short_description'
RANDOM_STATE  = 42
TEST_SIZE     = 0.2
CV_FOLDS      = 5
PCA_COMPONENTS = 50
SBERT_MODEL   = 'all-MiniLM-L6-v2'

# NOTE: CatBoost hyperparameters (iterations, depth, learning_rate, l2_leaf_reg,
# scale_pos_weight) are NOT hand-typed here. They're loaded from notebook 03's
# winning-model export in the next cell, the same "load, don't retype" fix used
# in notebook 04 — see the v2 revision note above.

# ── T4 feature columns (53 structured features — same as notebook 04) ─────────
EXCLUDE_COLS  = [TARGET_COL, DESC_COL, 'dlc_count']
T4_FEATURES   = [c for c in df.columns if c not in EXCLUDE_COLS]

print(f'T4 structured features: {len(T4_FEATURES)}')
print(f'Class balance: {df[TARGET_COL].mean()*100:.1f}% positive')
print(f'Description column: {DESC_COL}')
```

**Output:**

```
Drive already mounted at /content/drive; to attempt to forcibly remount, call drive.mount("/content/drive", force_remount=True).
Loaded: 20,383 rows × 55 columns
T4 structured features: 53
Class balance: 71.8% positive
Description column: short_description
```


`In [4]`

```python
# ── CatBoost hyperparameters — loaded from notebook 03's winning-model export ─
# Upload outputs/results/03_winner_hyperparameters.json (created by notebook 03)
# to the same Google Drive folder as games_features_t4.csv before running this.
# Same "load, don't retype" principle used in notebook 04 — closes the exact
# hyperparameter-provenance gap this notebook had in v1 (see revision note above).
import json as _json

HP_PATH = '/content/drive/MyDrive/fyp_pprs/03_winner_hyperparameters.json'
import os as _os
assert _os.path.exists(HP_PATH), (
    f'{HP_PATH} not found — upload 03_winner_hyperparameters.json '
    f'(from notebook 03, outputs/results/) to your Drive fyp_pprs folder first.'
)
with open(HP_PATH) as f:
    _hp = _json.load(f)

assert _hp['classifier_type'] == 'CatBoostClassifier', (
    f'Notebook 03 selected {_hp["classifier_type"]} ("{_hp["winner_label"]}"), not '
    f'CatBoost — this notebook assumes CatBoost for Model D/E. '
    f'If notebook 03\'s winner has changed, this notebook needs updating too.'
)

_params = _hp['hyperparameters']
BEST_ITERATIONS      = _params['iterations']
BEST_LEARNING_RATE   = _params['learning_rate']
BEST_DEPTH           = _params['depth']
BEST_L2_LEAF_REG     = _params['l2_leaf_reg']
BEST_SCALE_POS_WEIGHT = _params['scale_pos_weight']

print(f'Hyperparameters loaded from {HP_PATH.split("/")[-1]}')
print(f'  Winner in NB03 : {_hp["winner_label"]}  (CV Macro F1={_hp["cv_macro_f1"]})')
print(f'  iterations={BEST_ITERATIONS}, depth={BEST_DEPTH}, learning_rate={BEST_LEARNING_RATE}')
print(f'  l2_leaf_reg={BEST_L2_LEAF_REG}, scale_pos_weight={BEST_SCALE_POS_WEIGHT}')
```

**Output:**

```
Hyperparameters loaded from 03_winner_hyperparameters.json
  Winner in NB03 : CB tuned  (CV Macro F1=0.6695)
  iterations=1000, depth=4, learning_rate=0.1
  l2_leaf_reg=5, scale_pos_weight=0.5
```


## 3. Train-Test Split (Identical to Notebooks 03 & 04)

**Critical:** Same `RANDOM_STATE=42` and parameters as all previous notebooks.
This ensures the test set contains exactly the same games, making cross-notebook
comparisons valid.


`In [5]`

```python
from sklearn.model_selection import train_test_split

# Split indices — used to slice all arrays (features, descriptions, embeddings)
all_indices = np.arange(len(df))
train_idx, test_idx = train_test_split(
    all_indices,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,   # MUST match notebooks 03 and 04
    stratify=df[TARGET_COL].values
)

y       = df[TARGET_COL].values
y_train = y[train_idx]
y_test  = y[test_idx]

X_t4_train = df.iloc[train_idx][T4_FEATURES].values
X_t4_test  = df.iloc[test_idx][T4_FEATURES].values

print(f'Train set: {len(train_idx):,} games  ({y_train.mean()*100:.1f}% positive)')
print(f'Test set : {len(test_idx):,} games   ({y_test.mean()*100:.1f}% positive)')
print(f'T4 feature matrix: train={X_t4_train.shape}  test={X_t4_test.shape}')
```

**Output:**

```
Train set: 16,306 games  (71.8% positive)
Test set : 4,077 games   (71.8% positive)
T4 feature matrix: train=(16306, 53)  test=(4077, 53)
```


## 4. Prepare Descriptions — Strip HTML

Steam descriptions often contain HTML tags (`<br>`, `<b>`, `<i>`, etc.).
We strip these to get clean plain text before encoding with SBERT.

A small number of games have no description after stripping (the exact count is computed and printed below) — these will be handled in section 10.


`In [6]`

```python
try:
    from bs4 import BeautifulSoup
except ImportError:
    subprocess.run(['pip', 'install', 'beautifulsoup4', '-q'])
    from bs4 import BeautifulSoup

def strip_html(text):
    """Remove HTML tags and return clean plain text. Returns '' for null/empty."""
    if pd.isna(text) or str(text).strip() == '':
        return ''
    return BeautifulSoup(str(text), 'html.parser').get_text().strip()

print('Stripping HTML from descriptions...')
descriptions = df[DESC_COL].apply(strip_html).values

# Coverage check
n_empty   = (descriptions == '').sum()
n_total   = len(descriptions)
coverage  = (n_total - n_empty) / n_total * 100

print(f'Total games            : {n_total:,}')
print(f'With description       : {n_total - n_empty:,}  ({coverage:.1f}%)')
print(f'Without description    : {n_empty:,}  ({100-coverage:.1f}%) → fall back to Model D')
print()

# Sample descriptions to verify
print('Sample descriptions (first 3 non-empty):')
samples = [(i, d) for i, d in enumerate(descriptions) if d][:3]
for i, d in samples:
    print(f'  Game {i}: {d[:100]}...')
```

**Output:**

```
Stripping HTML from descriptions...
Total games            : 20,383
With description       : 20,346  (99.8%)
Without description    : 37  (0.2%) → fall back to Model D

Sample descriptions (first 3 non-empty):
  Game 0: For over two decades, Counter-Strike has offered an elite competitive experience, one shaped by mill...
  Game 1: Play PUBG: BATTLEGROUNDS for free. Land on strategic locations, loot weapons and supplies, and survi...
  Game 2: Every day, millions of players worldwide enter battle as one of over a hundred Dota heroes. And no m...
```


## 5. SBERT Encoding

`all-MiniLM-L6-v2` encodes each description into a 384-dimensional vector.
This model was chosen because it:
- Is optimised for semantic similarity tasks
- Produces strong sentence-level representations
- Is fast and lightweight (22M parameters)
- Achieves excellent performance on the SBERT benchmark

Games with no description receive a zero vector — these are handled explicitly
in section 10.


`In [7]`

```python
from sentence_transformers import SentenceTransformer

print(f'Loading SBERT model: {SBERT_MODEL}')
sbert_model = SentenceTransformer(SBERT_MODEL, device=DEVICE)
print(f'Model loaded. Embedding dimension: {sbert_model.get_sentence_embedding_dimension()}')
print()

# ── Encode all descriptions ────────────────────────────────────────────────────
# Games with no description get a zero vector
# The zero vector is semantically neutral — it adds no signal for missing games
print(f'Encoding {n_total:,} descriptions on {DEVICE.upper()}...')
start = time.time()

# Replace empty descriptions with a neutral placeholder for encoding
# We will zero these out afterward
desc_for_encoding = ['No description available' if d == '' else d
                     for d in descriptions]

embeddings_raw = sbert_model.encode(
    desc_for_encoding,
    batch_size=256,          # 256 per GPU batch — adjust down to 128 if memory error
    show_progress_bar=True,
    convert_to_numpy=True,
    device=DEVICE,
    normalize_embeddings=False
)

elapsed = time.time() - start
print(f'\nEncoding complete in {elapsed:.1f}s')
print(f'Embedding matrix shape: {embeddings_raw.shape}')  # should be (20383, 384)

# Zero out embeddings for games with no description
empty_mask = (descriptions == '')
embeddings_raw[empty_mask] = 0.0
print(f'Zeroed out {empty_mask.sum()} embeddings for games with no description')

# Save raw embeddings immediately — this took time to compute
np.save('/content/sbert_embeddings_raw.npy', embeddings_raw)
print('Saved: /content/sbert_embeddings_raw.npy')
```

**Output:**

```
Loading SBERT model: all-MiniLM-L6-v2
```

```
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
WARNING:huggingface_hub.utils._http:Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
```

```
modules.json:   0%|          | 0.00/349 [00:00<?, ?B/s]
```

```
config_sentence_transformers.json:   0%|          | 0.00/116 [00:00<?, ?B/s]
```

```
README.md:   0%|          | 0.00/10.5k [00:00<?, ?B/s]
```

```
sentence_bert_config.json:   0%|          | 0.00/53.0 [00:00<?, ?B/s]
```

```
config.json:   0%|          | 0.00/612 [00:00<?, ?B/s]
```

```
model.safetensors: reconstructing file:   0%|          |  0.00B / 90.9MB
```

```
model.safetensors: downloading bytes:           |  0.00B
```

```
Loading weights:   0%|          | 0/103 [00:00<?, ?it/s]
```

```
tokenizer_config.json:   0%|          | 0.00/350 [00:00<?, ?B/s]
```

```
vocab.txt:   0%|          | 0.00/232k [00:00<?, ?B/s]
```

```
tokenizer.json:   0%|          | 0.00/466k [00:00<?, ?B/s]
```

```
special_tokens_map.json:   0%|          | 0.00/112 [00:00<?, ?B/s]
```

```
config.json:   0%|          | 0.00/190 [00:00<?, ?B/s]
```

```
Model loaded. Embedding dimension: 384

Encoding 20,383 descriptions on CUDA...
```

```
Batches:   0%|          | 0/80 [00:00<?, ?it/s]
```

```

Encoding complete in 24.3s
Embedding matrix shape: (20383, 384)
Zeroed out 37 embeddings for games with no description
Saved: /content/sbert_embeddings_raw.npy
```


## 6a. PCA Component Search — Empirical Selection by Model Performance

Instead of choosing PCA components based on variance alone, we test each
candidate value empirically — training a mini Model E for each and measuring
CV macro F1 on the training set.

**Why empirical selection?**
Variance retained tells us how much SBERT information survives PCA compression.
But more variance does not always mean better model performance. More PCA
dimensions can introduce noise that hurts CatBoost. We search for the component
count that actually maximises macro F1, not just variance.

**Two-stage process:**
1. Variance scan — confirm each candidate retains meaningful information
2. Model performance scan — train Model E for each and pick the best macro F1

The winning `PCA_COMPONENTS` value is used throughout the rest of the notebook.


`In [8]`

```python
from sklearn.decomposition import PCA as _PCA
from catboost import CatBoostClassifier as _CB
from sklearn.model_selection import cross_val_score, StratifiedKFold as _SKF
from sklearn.metrics import make_scorer, f1_score
import time as _time

# ── Stage 1: Variance scan ────────────────────────────────────────────────────
CANDIDATE_COMPONENTS = [50, 100, 150, 200, 250, 300]
VARIANCE_TARGET = 90.0

print('STAGE 1 — Variance scan')
print(f'  Target: ≥{VARIANCE_TARGET}% variance retained')
print()

variance_results = {}
for n in CANDIDATE_COMPONENTS:
    p = _PCA(n_components=n, random_state=42)
    p.fit(embeddings_raw[train_idx])
    var = p.explained_variance_ratio_.sum() * 100
    variance_results[n] = var
    meets = '✓' if var >= VARIANCE_TARGET else '✗'
    print(f'  PCA({n:>3}): variance = {var:.1f}%  {meets}')

print()

# ── Stage 2: Empirical model performance scan ─────────────────────────────────
# For each candidate, build the T5 matrix and measure CV macro F1
# We use 3-fold CV here (not 5) to keep the search fast
# The final model uses 5-fold CV in section 8

print('STAGE 2 — Model performance scan (3-fold CV on training set)')
print('  This trains a CatBoost for each PCA component count...')
print()

_cv3 = _SKF(n_splits=3, shuffle=True, random_state=42)
_f1_macro = make_scorer(f1_score, average='macro')

def _build_quick_catboost():
    # Uses the ACTUAL winning depth/learning_rate/l2_leaf_reg/scale_pos_weight
    # loaded from notebook 03 (previous cell) — only `iterations` is deliberately
    # cut down from BEST_ITERATIONS for speed during this component search. The
    # final Model E in section 8 uses BEST_ITERATIONS in full.
    return _CB(
        iterations=100,          # deliberately fewer than BEST_ITERATIONS — speed only
        learning_rate=BEST_LEARNING_RATE,
        depth=BEST_DEPTH,
        l2_leaf_reg=BEST_L2_LEAF_REG,
        scale_pos_weight=BEST_SCALE_POS_WEIGHT,
        random_seed=42,
        verbose=0,
        task_type='GPU' if DEVICE == 'cuda' else 'CPU'
    )

performance_results = {}
print(f'  {"PCA(n)":>8}  {"Variance":>10}  {"CV Macro F1":>12}  {"Time":>8}')
print('  ' + '-' * 46)

for n in CANDIDATE_COMPONENTS:
    _start = _time.time()

    # Fit PCA on train only
    _pca_tmp = _PCA(n_components=n, random_state=42)
    _emb_train_n = _pca_tmp.fit_transform(embeddings_raw[train_idx])

    # Build T5 matrix for this component count
    _X_t5_n = __import__('numpy').hstack([X_t4_train, _emb_train_n])

    # 3-fold CV macro F1
    _scores = cross_val_score(
        _build_quick_catboost(), _X_t5_n, y_train,
        cv=_cv3, scoring=_f1_macro, n_jobs=1
    )
    _macro = _scores.mean()
    _elapsed = _time.time() - _start

    performance_results[n] = _macro
    var = variance_results[n]
    print(f'  PCA({n:>3}):  var={var:>6.1f}%  macro_f1={_macro:.4f}  time={_elapsed:.1f}s')

# ── Select best component count ───────────────────────────────────────────────
print()
PCA_COMPONENTS = max(performance_results, key=performance_results.get)
best_macro     = performance_results[PCA_COMPONENTS]
best_variance  = variance_results[PCA_COMPONENTS]

print('SELECTION SUMMARY:')
print(f'  {"n":>6}  {"Variance":>10}  {"CV Macro F1":>12}')
print('  ' + '-' * 34)
for n in CANDIDATE_COMPONENTS:
    marker = ' ← SELECTED' if n == PCA_COMPONENTS else ''
    print(f'  {n:>6}  {variance_results[n]:>9.1f}%  {performance_results[n]:>12.4f}{marker}')

print()
print(f'Selected PCA_COMPONENTS = {PCA_COMPONENTS}')
print(f'  Variance retained : {best_variance:.1f}%')
print(f'  CV Macro F1 (3-fold): {best_macro:.4f}')
print(f'  T5 feature vector : 53 structured + {PCA_COMPONENTS} text = {53 + PCA_COMPONENTS} total')
```

**Output:**

```
STAGE 1 — Variance scan
  Target: ≥90.0% variance retained

  PCA( 50): variance = 51.1%  ✗
  PCA(100): variance = 70.8%  ✗
  PCA(150): variance = 83.2%  ✗
  PCA(200): variance = 91.4%  ✓
  PCA(250): variance = 96.5%  ✓
  PCA(300): variance = 98.9%  ✓

STAGE 2 — Model performance scan (3-fold CV on training set)
  This trains a CatBoost for each PCA component count...

    PCA(n)    Variance   CV Macro F1      Time
  ----------------------------------------------
  PCA( 50):  var=  51.1%  macro_f1=0.6547  time=2.7s
  PCA(100):  var=  70.8%  macro_f1=0.6540  time=6.1s
  PCA(150):  var=  83.2%  macro_f1=0.6501  time=3.4s
  PCA(200):  var=  91.4%  macro_f1=0.6515  time=3.4s
  PCA(250):  var=  96.5%  macro_f1=0.6492  time=26.9s
  PCA(300):  var=  98.9%  macro_f1=0.6479  time=17.3s

SELECTION SUMMARY:
       n    Variance   CV Macro F1
  ----------------------------------
      50       51.1%        0.6547 ← SELECTED
     100       70.8%        0.6540
     150       83.2%        0.6501
     200       91.4%        0.6515
     250       96.5%        0.6492
     300       98.9%        0.6479

Selected PCA_COMPONENTS = 50
  Variance retained : 51.1%
  CV Macro F1 (3-fold): 0.6547
  T5 feature vector : 53 structured + 50 text = 103 total
```


## 6. PCA Dimensionality Reduction — No Leakage

We reduce 384 SBERT dimensions to a smaller number using PCA, with the exact
component count determined automatically in section 6a above.

**Critical — no data leakage:** PCA must be fit on the **training set only**.
Fitting on the full dataset would allow information from the test set to influence
the transformation, giving an optimistic performance estimate.

The fitted PCA transformer is saved — it will be used at inference time in the
Streamlit app to transform new game descriptions before prediction.

The component count is selected to retain ≥90% of the embedding variance.
An initial run with 50 components retained only 51.1% variance, causing Model E
to underperform Model D. The automated search in section 6a identified 200
components (91.4% variance) as the optimal value for this dataset.


`In [9]`

```python
import joblib
from sklearn.decomposition import PCA

# ── PCA_COMPONENTS was selected empirically in section 6a ─────────────────────
print(f'Using PCA_COMPONENTS = {PCA_COMPONENTS}  ({53 + PCA_COMPONENTS} total T5 features)')
print()

# ── Split embeddings into train and test ──────────────────────────────────────
embeddings_train = embeddings_raw[train_idx]
embeddings_test  = embeddings_raw[test_idx]

# ── Fit PCA on TRAIN SPLIT ONLY — prevents data leakage ──────────────────────
print(f'Fitting PCA({PCA_COMPONENTS}) on training split only ({len(train_idx):,} games)...')
pca = PCA(n_components=PCA_COMPONENTS, random_state=RANDOM_STATE)
pca.fit(embeddings_train)

variance_retained = pca.explained_variance_ratio_.sum() * 100
print(f'Variance retained by {PCA_COMPONENTS} components: {variance_retained:.1f}%')
print()

# Plot explained variance curve
import matplotlib.pyplot as plt
cumvar = __import__('numpy').cumsum(pca.explained_variance_ratio_) * 100
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(range(1, PCA_COMPONENTS + 1), cumvar, '-', color='#3b82f6', linewidth=1.5)
ax.axhline(90, color='orange', linestyle='--', linewidth=1, label='90% variance')
ax.axhline(95, color='red',    linestyle='--', linewidth=1, label='95% variance')
ax.axvline(PCA_COMPONENTS, color='gray', linestyle='--', linewidth=1,
           label=f'{PCA_COMPONENTS} components ({variance_retained:.1f}%)')
ax.set_xlabel('Number of PCA Components')
ax.set_ylabel('Cumulative Explained Variance (%)')
ax.set_title(f'PCA Explained Variance — SBERT Embeddings (fit on training set only)')
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig('/content/05_pca_variance.png', dpi=150, bbox_inches='tight')
plt.show()
print('Saved: /content/05_pca_variance.png')

# ── Transform both splits ─────────────────────────────────────────────────────
embeddings_pca_train = pca.transform(embeddings_train)
embeddings_pca_test  = pca.transform(embeddings_test)

print(f'\nPCA output shapes:')
print(f'  Train: {embeddings_pca_train.shape}')
print(f'  Test : {embeddings_pca_test.shape}')

# ── Save PCA-reduced matrix for all games ─────────────────────────────────────
# Filename includes component count to avoid confusion with earlier runs
embeddings_pca_full = pca.transform(embeddings_raw)
PCA_NPY_FILENAME = f'sbert_embeddings_pca{PCA_COMPONENTS}.npy'
__import__('numpy').save(f'/content/{PCA_NPY_FILENAME}', embeddings_pca_full)
print(f'Saved: /content/{PCA_NPY_FILENAME}  shape={embeddings_pca_full.shape}')

# Save fitted PCA transformer for inference
joblib.dump(pca, '/content/pca_transformer.pkl')
print('Saved: /content/pca_transformer.pkl')
```

**Output:**

```
Using PCA_COMPONENTS = 50  (103 total T5 features)

Fitting PCA(50) on training split only (16,306 games)...
Variance retained by 50 components: 51.1%
```

![cell 17 output](data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAA90AAAGGCAYAAABmGOKbAAAAOnRFWHRTb2Z0d2FyZQBNYXRwbG90bGliIHZlcnNpb24zLjEwLjAsIGh0dHBzOi8vbWF0cGxvdGxpYi5vcmcvlHJYcgAAAAlwSFlzAAAPYQAAD2EBqD+naQAAoVZJREFUeJzs3Xd4U2UbBvA7SfdIF110UcreBWQvWWXIRvYUAZkyVEBkClRUEGUJqCxBRFDGpwwZgmxk79nB6KQj3SM53x+nSZumhaSkdN2/68rV9LxnPDlJTvucd0kEQRBAREREREREREYnLeoAiIiIiIiIiEorJt1EREREREREhYRJNxEREREREVEhYdJNREREREREVEiYdBMREREREREVEibdRERERERERIWESTcRERERERFRIWHSTURERERERFRImHQTERERERERFRIm3URULG3atAkSiQTBwcEGbztixAhUqFDB6DHp43XiLizFMSYq3SQSCSZOnFjox/nnn38gkUjwzz//vHLdNm3aoE2bNprfg4ODIZFIsGnTpkKLzxjGjx+PDh06aC2LiIhA37594eTkBIlEghUrVhh0Lkqz+fPnQyKRFGhbXiuN43W+WwMGDEC/fv2MHxRREWPSTVQMqP/Qqx8WFhaoUqUKJk6ciIiICJ31IyIi8NFHH6FatWqwsrKCtbU1GjRogEWLFiEuLi7PYzRq1AgSiQRr167VOy71H878Hl988UVBX3KZVqdOHXh7e0MQhHzXad68OVxdXZGZmfkGIyu79u/fj9atW8PFxQVWVlaoWLEi+vXrh4MHD2rWyev7IJfLUa9ePaxatQpKpVJrn23atMn3u1OtWjXNerm//yYmJvDw8MCIESPw7NkzAOKNpJd9F9WPESNG5Psa1clIfo/w8HDjnlR6bUFBQfjhhx/w6aefai2fOnUqDh06hFmzZmHr1q3o1KlTnttv374dK1aseAOR6i85ORnz588v8zcHCtNff/2F+fPnF3UYBTJjxgzs3r0b165dK+pQiIzKpKgDIKJsCxcuhK+vL1JTU3Hq1CmsXbsWf/31F27evAkrKysAwMWLF9GlSxckJiZiyJAhaNCgAQDgv//+wxdffIGTJ0/i8OHDWvt98OABLl68iAoVKmDbtm0YN26cQXENHDgQXbp00Vnu7+9fwFdauDZs2ACVSlXUYeRr8ODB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S4wdCxEREREREVGpUqCkOy4uDhcuXEBkZCRUKpVW2bBhw4wSGBEREREREVFJZ/CUYfv378fgwYORmJgIuVyuNXeaRCJBTEyM0YN8HZwyjIiIiIiIqORITU1FSEgIfHx8YGFhUdTh5EvfXNPgpLtKlSro0qULlixZAisrq9cOtLAx6SYiIiIiIiJjK7R5up89e4bJkyeXiISbiIiIiIiISpbExET8+++/SExMLOpQjMLgpDsgIAD//fdfYcRCREREREREZVxCQgKOHTuGhISEog7FKAweSK1r1674+OOPcfv2bdSuXRumpqZa5d27dzdacEREREREREQlmcFJ9+jRowEACxcu1CmTSCRQKpWvHxURERERERFRKWBw0p17ijAiIiIiIiIiypvBfbqJiIiIiIiICouFhQVq1KhRrKcLM4TBNd0AkJSUhBMnTiA0NBTp6elaZZMnTzZKYERERERERFT2ODg44N133y3qMIzG4KT7ypUr6NKlC5KTk5GUlARHR0dER0fDysoKLi4uTLqJiIiIiIiowJRKJZKSkmBtbQ2ZTFbU4bw2g5uXT506Fd26dUNsbCwsLS1x7tw5hISEoEGDBvj6668LI0YiIiIiIiIqIyIjI/HNN98gMjKyqEMxCoOT7qtXr2L69OmQSqWQyWRIS0uDl5cXvvzyS3z66aeFESMRERERERFRiWRw0m1qagqpVNzMxcUFoaGhAAA7Ozs8efLEuNERERERERERlWAG9+n29/fHxYsXUblyZbRu3Rpz585FdHQ0tm7dilq1ahVGjEREREREREQlksE13UuWLIG7uzsAYPHixXBwcMC4ceMQFRWF9evXGz1AIiIiIiIiopJKIgiCUNRBFCaFQgE7OzvEx8dDLpcXdThERERERET0EoIgQKlUQiaTQSKRFHU4+dI31yzQPN1EREREREREhUEikcDEpPSkqnq9kvr16+Po0aNwcHCAv7//S+82XL582WjBERERERERUdny4sUL7N+/H926dYOTk1NRh/Pa9Eq6e/ToAXNzcwBAz549CzMeIiIiIiIiKsPS09MREhKC9PT0og7FKPRKuufNmwcAUCqVePvtt1GnTh3Y29sXZlxEREREREREJZ5Bo5fLZDJ07NgRsbGxhRUPERERERERUalh8JRhtWrVwuPHjwsjFiIiIiIiIqJSxeCke9GiRfjoo4/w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v4709HQ4OTnleXwvLy+0aNECo0aNgpmZGd5++21NmUKhgL29PaytrXHnzh2sXbvWoNemUChgYWEBBwcHJCYm4tNPPzVo+7Fjx2LBggW4evUqBEFAaGioZrC0CRMmYO7cubh3757mWHv37tXUkhMREREREb0JBifdFy9exNixY3WWe3h4lJqO7sXJzp074e3tDQcHB3z99dfYs2cP6tSpoylftWoV7Ozs4OnpiebNm2PUqFE686jfu3cP+/fvx0cffQQAkMlkWLt2LTp37ozOnTtj3bp1Ws2wcxs2bBgOHTqEIUOGaDVBX7duHb7++mvY2Njggw8+wIABAwx6bdOmTYNMJoOrqytq1aqVZ431y0yePBnjxo1Dv379YGtri/bt2yM0NBSA2Kx+xIgR6N27N+RyOapXr65VS09ERERERMVTuXLlMGbMGJQrV66oQzEKiWBg73QXFxccOnQI/v7+sLW1xbVr11CxYkX8/fffeO+99/DkyZPCirVAFAoF7OzsEB8fD7lcrlmempqKoKAg+Pr6cn5xKvP4fSAiIiIiMkx+uWZuBtd0d+/eHQsXLkRGRgYAcXCr0NBQzJgxA3369Cl4xERERERERFTmxcfH488//0R8fHxRh2IUBifdy5YtQ2JiIlxcXJCSkoLWrVujUqVKsLW1xeLFiwsjRiIiIiIiIiojkpOT8d9//yE5ObmoQzEKg0cvt7Ozw99//41Tp07h+vXrSExMRP369dG+ffvCiI+IiIiIiIioxCrQPN0A0KJFC7Ro0cKYsRARERERERGVKgVKuo8ePYqjR48iMjISKpVKq+ynn34ySmBEREREREREJZ3BSfeCBQuwcOFCNGzYEO7u7lpTSBERERERERG9DmtrazRp0gTW1tZFHYpRGJx0f//999i0aROGDh1aGPEQERERERFRGSaXyxEQEFDUYRiNwaOXp6eno1mzZoURCxEREREREZVx6enpePLkCdLT04s6FKMwOOl+//33sX379sKIhcqAzp07Y82aNUUdBhERERERFVMvXrzATz/9hBcvXhR1KEZhcPPy1NRUrF+/HkeOHEGdOnVgamqqVb58+XKjBUfAo0ePMHHiRJw7dw5WVlb48MMP8cknn2jK27Rpg7Nnz2q9D/fv30f58uUBAB9//DF+/PFHeHl54ZdffkGNGjUAAI8fP0bv3r1x7tw5WFhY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)

```
<Figure size 1000x400 with 1 Axes>
```

```
Saved: /content/05_pca_variance.png

PCA output shapes:
  Train: (16306, 50)
  Test : (4077, 50)
Saved: /content/sbert_embeddings_pca50.npy  shape=(20383, 50)
Saved: /content/pca_transformer.pkl
```


## 7. Build T5 Feature Matrix

The T5 matrix concatenates:
- **53 structured features** from T4 (price, genre one-hots, tags, categories, etc.)
- **50 SBERT PCA dimensions** from the text embeddings

Result: 103-dimensional feature vector per game.

Column naming: `text_dim_0` through `text_dim_49` for the PCA dimensions.


`In [10]`

```python
# ── Concatenate structured + text features ────────────────────────────────────
# T5 = T4 structured features + PCA-reduced SBERT embeddings
# PCA_COMPONENTS was selected automatically in section 6a
X_t5_train = np.hstack([X_t4_train, embeddings_pca_train])
X_t5_test  = np.hstack([X_t4_test,  embeddings_pca_test])

print(f'T5 feature matrix (structured + SBERT PCA):')
print(f'  Train: {X_t5_train.shape}  ({X_t4_train.shape[1]} structured + {PCA_COMPONENTS} text dims)')
print(f'  Test : {X_t5_test.shape}')

# ── Verify no NaN or Inf values ───────────────────────────────────────────────
for name, arr in [('T5 train', X_t5_train), ('T5 test', X_t5_test)]:
    n_nan = np.isnan(arr).sum()
    n_inf = np.isinf(arr).sum()
    print(f'{name}: NaN={n_nan}, Inf={n_inf}  {"✓ clean" if n_nan == 0 and n_inf == 0 else "✗ PROBLEM"}')

# ── Feature column names for reference ────────────────────────────────────────
text_dim_names   = [f'text_dim_{i}' for i in range(PCA_COMPONENTS)]
T5_FEATURE_NAMES = T4_FEATURES + text_dim_names
print(f'\nTotal T5 feature names : {len(T5_FEATURE_NAMES)}')
print(f'  Structured ({len(T4_FEATURES)}): {T4_FEATURES[:3]} ...')
print(f'  Text dims  ({PCA_COMPONENTS}): {text_dim_names[:3]} ...')
```

**Output:**

```
T5 feature matrix (structured + SBERT PCA):
  Train: (16306, 103)  (53 structured + 50 text dims)
  Test : (4077, 103)
T5 train: NaN=0, Inf=0  ✓ clean
T5 test: NaN=0, Inf=0  ✓ clean

Total T5 feature names : 103
  Structured (53): ['price', 'required_age', 'is_free'] ...
  Text dims  (50): ['text_dim_0', 'text_dim_1', 'text_dim_2'] ...
```


## 8. Train Model E

Model E uses the same CatBoost hyperparameters as Models A–D for consistency.
This ensures performance differences between Model D and Model E reflect the
contribution of SBERT features, not algorithmic differences.

Hyperparameters (`BEST_DEPTH`, `BEST_LEARNING_RATE`, `BEST_L2_LEAF_REG`,
`BEST_SCALE_POS_WEIGHT`, `BEST_ITERATIONS`) are loaded from notebook 03's winning-model
export (see the cell after Section 2) — never hand-typed here, so they can't drift from
notebook 03's actual `RandomizedSearchCV` result.


`In [11]`

```python
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import f1_score, roc_auc_score, make_scorer, classification_report, accuracy_score

f1_minority_scorer = make_scorer(f1_score, pos_label=0)
f1_majority_scorer = make_scorer(f1_score, pos_label=1)

cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

def build_catboost():
    """Same winning hyperparameters as notebook 04 — loaded from notebook 03's export."""
    return CatBoostClassifier(
        iterations=BEST_ITERATIONS,
        learning_rate=BEST_LEARNING_RATE,
        depth=BEST_DEPTH,
        l2_leaf_reg=BEST_L2_LEAF_REG,
        scale_pos_weight=BEST_SCALE_POS_WEIGHT,
        random_seed=RANDOM_STATE,
        verbose=0,
        task_type='GPU' if DEVICE == 'cuda' else 'CPU'
        # task_type='GPU' uses the Colab GPU for CatBoost training too
    )

# ── 5-fold CV on training set ─────────────────────────────────────────────────
print('Training Model E (T5 — 103 features) with 5-fold CV...')
start = time.time()

clf_e = build_catboost()
scores_e = cross_validate(
    clf_e, X_t5_train, y_train,
    cv=cv,
    scoring={
        'f1_macro':    'f1_macro',
        'f1_minority': f1_minority_scorer,
        'f1_majority': f1_majority_scorer,
        'roc_auc':     'roc_auc',
        'accuracy':    'accuracy',   # NEW
    },
    n_jobs=1,
    return_train_score=False
)

elapsed = time.time() - start
print(f'CV complete in {elapsed:.1f}s')
print()
print(f'Model E CV Results:')
print(f'  Macro F1    : {scores_e["test_f1_macro"].mean():.4f} ± {scores_e["test_f1_macro"].std():.4f}')
print(f'  Minority F1 : {scores_e["test_f1_minority"].mean():.4f}')
print(f'  Majority F1 : {scores_e["test_f1_majority"].mean():.4f}')
print(f'  AUC-ROC     : {scores_e["test_roc_auc"].mean():.4f}')
print(f'  Accuracy    : {scores_e["test_accuracy"].mean():.4f} ± {scores_e["test_accuracy"].std():.4f}')

# ── Final fit on full training set ────────────────────────────────────────────
print()
print('Fitting Model E on full training set...')
clf_e_final = build_catboost()
clf_e_final.fit(X_t5_train, y_train)
print('Done.')

# ── Test set evaluation ───────────────────────────────────────────────────────
y_pred_e = clf_e_final.predict(X_t5_test)
y_prob_e = clf_e_final.predict_proba(X_t5_test)[:, 1]

test_macro_e = f1_score(y_test, y_pred_e, average='macro')
test_minor_e = f1_score(y_test, y_pred_e, pos_label=0)
test_major_e = f1_score(y_test, y_pred_e, pos_label=1)
test_auc_e      = roc_auc_score(y_test, y_prob_e)
test_accuracy_e = accuracy_score(y_test, y_pred_e)

print()
print(f'Model E Test Results:')
print(f'  Macro F1    : {test_macro_e:.4f}')
print(f'  Minority F1 : {test_minor_e:.4f}')
print(f'  Majority F1 : {test_major_e:.4f}')
print(f'  AUC-ROC     : {test_auc_e:.4f}')
print(f'  Accuracy    : {test_accuracy_e:.4f}')
```

**Output:**

```
Training Model E (T5 — 103 features) with 5-fold CV...
CV complete in 108.0s

Model E CV Results:
  Macro F1    : 0.6545 ± 0.0038
  Minority F1 : 0.5032
  Majority F1 : 0.8059
  AUC-ROC     : 0.7260
  Accuracy    : 0.7209 ± 0.0035

Fitting Model E on full training set...
Done.

Model E Test Results:
  Macro F1    : 0.6485
  Minority F1 : 0.4936
  Majority F1 : 0.8033
  AUC-ROC     : 0.7218
  Accuracy    : 0.7167
```


## 9. Three-Way Comparison: Model D vs TF-IDF vs Model E

This ablation answers: **does SBERT specifically add value, or does any text
representation help?**

We compare three approaches:
1. **Model D** — T4 structured features only (no text)
2. **TF-IDF fusion** — T4 + TF-IDF text features (bag-of-words baseline)
3. **Model E** — T4 + SBERT PCA50 (semantic embeddings)

If Model E outperforms TF-IDF, it confirms that semantic understanding
(not just word frequency) is what drives the improvement.


`In [12]`

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

# ── Model D baseline (structured only — no text) ──────────────────────────────
print('Evaluating Model D baseline (structured only)...')
clf_d = build_catboost()
clf_d.fit(X_t4_train, y_train)
y_pred_d = clf_d.predict(X_t4_test)
y_prob_d = clf_d.predict_proba(X_t4_test)[:, 1]

test_macro_d = f1_score(y_test, y_pred_d, average='macro')
test_minor_d = f1_score(y_test, y_pred_d, pos_label=0)
test_auc_d      = roc_auc_score(y_test, y_prob_d)
test_accuracy_d = accuracy_score(y_test, y_pred_d)
print(f'  Model D: Macro F1={test_macro_d:.4f}  Minority F1={test_minor_d:.4f}  AUC={test_auc_d:.4f}  Accuracy={test_accuracy_d:.4f}')

# ── TF-IDF fusion ─────────────────────────────────────────────────────────────
# TF-IDF: counts word frequencies, no semantic understanding
# We reduce to 50 dims with TruncatedSVD (LSA) to match SBERT PCA50 dimensionality
print('Building TF-IDF + LSA text features...')

desc_train = descriptions[train_idx]
desc_test  = descriptions[test_idx]

# Replace empty descriptions with empty string for TF-IDF
desc_train_clean = [d if d else '' for d in desc_train]
desc_test_clean  = [d if d else '' for d in desc_test]

tfidf = TfidfVectorizer(max_features=5000, stop_words='english', ngram_range=(1, 2))
tfidf_train = tfidf.fit_transform(desc_train_clean)  # fit on train only
tfidf_test  = tfidf.transform(desc_test_clean)

# Reduce TF-IDF to 50 dims with LSA (Latent Semantic Analysis)
lsa = TruncatedSVD(n_components=PCA_COMPONENTS, random_state=RANDOM_STATE)
tfidf_train_50 = lsa.fit_transform(tfidf_train)  # fit on train only
tfidf_test_50  = lsa.transform(tfidf_test)

# Concatenate structured + TF-IDF
X_tfidf_train = np.hstack([X_t4_train, tfidf_train_50])
X_tfidf_test  = np.hstack([X_t4_test,  tfidf_test_50])

print('Training CatBoost on T4 + TF-IDF...')
clf_tfidf = build_catboost()
clf_tfidf.fit(X_tfidf_train, y_train)
y_pred_tfidf = clf_tfidf.predict(X_tfidf_test)
y_prob_tfidf = clf_tfidf.predict_proba(X_tfidf_test)[:, 1]

test_macro_tfidf = f1_score(y_test, y_pred_tfidf, average='macro')
test_minor_tfidf = f1_score(y_test, y_pred_tfidf, pos_label=0)
test_auc_tfidf      = roc_auc_score(y_test, y_prob_tfidf)
test_accuracy_tfidf = accuracy_score(y_test, y_pred_tfidf)
print(f'  TF-IDF: Macro F1={test_macro_tfidf:.4f}  Minority F1={test_minor_tfidf:.4f}  AUC={test_auc_tfidf:.4f}  Accuracy={test_accuracy_tfidf:.4f}')

# ── Three-way comparison table ─────────────────────────────────────────────────
print()
print('=== THREE-WAY COMPARISON ===')
print(f'  {"Approach":<30} {"Macro F1":>10} {"Minority F1":>12} {"AUC-ROC":>10} {"Accuracy":>10}')
print('  ' + '-' * 78)
for label, macro, minor, auc, acc in [
    ('Model D (structured only)',    test_macro_d,     test_minor_d,     test_auc_d,     test_accuracy_d),
    ('TF-IDF + LSA (50 dims)',       test_macro_tfidf, test_minor_tfidf, test_auc_tfidf, test_accuracy_tfidf),
    ('Model E (SBERT PCA50)',        test_macro_e,     test_minor_e,     test_auc_e,     test_accuracy_e),
]:
    print(f'  {label:<30} {macro:>10.4f} {minor:>12.4f} {auc:>10.4f} {acc:>10.4f}')

print()
sbert_vs_d     = test_macro_e - test_macro_d
sbert_vs_tfidf = test_macro_e - test_macro_tfidf
print(f'SBERT gain over Model D    : Macro F1 {sbert_vs_d:+.4f}')
print(f'SBERT gain over TF-IDF     : Macro F1 {sbert_vs_tfidf:+.4f}')

# ── Visualise comparison ───────────────────────────────────────────────────────
labels    = ['Model D\n(no text)', 'TF-IDF\n+LSA', 'Model E\n(SBERT PCA50)']
macros    = [test_macro_d,     test_macro_tfidf,    test_macro_e]
minors    = [test_minor_d,     test_minor_tfidf,    test_minor_e]
aucs_cmp  = [test_auc_d,       test_auc_tfidf,      test_auc_e]
accs_cmp  = [test_accuracy_d,  test_accuracy_tfidf, test_accuracy_e]
colors    = ['#94a3b8', '#f59e0b', '#3b82f6']

fig, axes = plt.subplots(1, 4, figsize=(18, 5))
fig.suptitle('Three-Way Comparison: Text Encoding Strategies (Test Set)', fontsize=13)

axes[0].bar(labels, macros, color=colors, edgecolor='white')
axes[0].set_title('Macro F1 (PRIMARY)')
axes[0].set_ylim(0.55, 0.85)
for i, v in enumerate(macros):
    axes[0].text(i, v + 0.003, f'{v:.4f}', ha='center', fontsize=9)

axes[1].bar(labels, minors, color=colors, edgecolor='white')
axes[1].set_title('Minority F1 (Not Well Received)')
axes[1].set_ylim(0.4, 0.75)
for i, v in enumerate(minors):
    axes[1].text(i, v + 0.003, f'{v:.4f}', ha='center', fontsize=9)

axes[2].bar(labels, aucs_cmp, color=colors, edgecolor='white')
axes[2].set_title('AUC-ROC')
axes[2].set_ylim(0.65, 0.85)
for i, v in enumerate(aucs_cmp):
    axes[2].text(i, v + 0.003, f'{v:.4f}', ha='center', fontsize=9)

axes[3].bar(labels, accs_cmp, color=colors, edgecolor='white')
axes[3].set_title('Accuracy')
axes[3].set_ylim(0.55, 0.85)
for i, v in enumerate(accs_cmp):
    axes[3].text(i, v + 0.003, f'{v:.4f}', ha='center', fontsize=9)

plt.tight_layout()
plt.savefig('/content/05_three_way_comparison.png', dpi=150, bbox_inches='tight')
plt.show()
print('Saved: /content/05_three_way_comparison.png')
```

**Output:**

```
Evaluating Model D baseline (structured only)...
  Model D: Macro F1=0.6586  Minority F1=0.5197  AUC=0.7430  Accuracy=0.7152
Building TF-IDF + LSA text features...
Training CatBoost on T4 + TF-IDF...
  TF-IDF: Macro F1=0.6471  Minority F1=0.4959  AUC=0.7224  Accuracy=0.7118

=== THREE-WAY COMPARISON ===
  Approach                         Macro F1  Minority F1    AUC-ROC   Accuracy
  ------------------------------------------------------------------------------
  Model D (structured only)          0.6586       0.5197     0.7430     0.7152
  TF-IDF + LSA (50 dims)             0.6471       0.4959     0.7224     0.7118
  Model E (SBERT PCA50)              0.6485       0.4936     0.7218     0.7167

SBERT gain over Model D    : Macro F1 -0.0102
SBERT gain over TF-IDF     : Macro F1 +0.0014
```

![cell 23 output](data:image/png;base64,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5OHhIW9vb7Vo0UIbN27MsA6bN29WaGio8ufPryJFiqh///52D9IvXbqkPXv26PDhw3bl3KisvOdXrVolJycn9evXz+bYc+fOqUKFCvL391dcXJzmzZtnDYCHh4fflulEr14DNCvfD5L066+/qnPnzvL395ebm5uCgoLUvXt37d+/3yZfVl+ztLQ0RUZGqnTp0nJ3d1eVKlW0cOFCh+e+3rp/sbGxevnll61TJlavXl2rV6+2K+P8+fOKiIhQYGCgPDw8VK9ePa1fv9762cjM3r17JUkPPfSQw/0BAQHW/2/atKnmz58vSQ6nmLz68/jEE0/I399f+fPn17///ispa5+/9O8GSZo/f77Nea62bt06tWjRQoUKFZK7u7uqVaumqKgoh22YOXOmKlSoIDc3N91333167733HH6GM1rjLzk5WZMmTdL9998vd3d3FSpUSG3bttWvv/5qky8tLU3Tpk2zTovs5eWlChUqqF+/frp06ZLDul1t2bJlCggIUM2aNTPN60hWr8mmTZv08MMPKyAgQO7u7ipevLhat26tLVu2SLryOk6YMEGSVLp0aev1v94ozwMHDigtLU1NmjSxC/pJUoECBVSgQAGbtKxc16x8b1gsFrVs2VJr1qy5rQFGAAAA3Dl3/88GAQAAcMtFRUUpPj5e/fr1U6FChbRgwQK99NJLKlGihHr06GGT9/Dhw2rWrJk6d+6sjh07Wh8Mbt++Xc2aNVOhQoX05JNPqnjx4vrtt9/0zjvv6Mcff9R3331nfYB5+PBh1a9fXykpKerXr5/Kli2rffv2aebMmdqwYYN+/vlneXt7X7fODz74oBYuXKi9e/fqvvvuk3QlUFGhQgWVK1dODzzwgGJiYjRgwABJ/zcasF27dnJyuvJ7tzfffFP16tXTM888Ix8fH+3atUsffPCBvv32W/3+++8qUqSIXF1d1adPH7311luKjY1VhQoVbOoxZ84clS9fXk2aNMmwrhcvXtSqVasUFBSkVq1aZfl1efzxx7V06VI1b95cgwcPVlxcnGbMmKH69evrhx9+sHug/eWXXyoqKkpPPfWUfHx8FB0drSeeeEKurq56+eWX1axZM02aNEk//fST5syZI3d3d33wwQd2523VqpV8fHw0fvx4xcXF6b333lNoaKg2b96sKlWqWPNl5fpd7eeff9ann36qAQMGqE+fPtdt+5AhQzRnzhz17t1bERERunz5svbu3atvv/3WJl/6dHh169bVpEmTdPbsWc2aNUsPPvigVqxYYTdt6o4dO/TII48oPDxcPXr0UExMjKKjo+Xk5KRZs2ZZ8x05ckSVKlVSaGioXeDiRmT1Pd+mTRvraLHmzZurW7dukqSnnnpKe/fu1erVqxUQEKAmTZro5Zdf1qRJk2ym8s3qdKJnz551uEaYh4eH8ufPb5OW1e+HL7/8Uh07dlT+/PnVv39/lStXTnFxcfr666+1a9culS1bVlL2XrOIiAhNnz5dTZo00bBhw3T8+HENGTLEbpRlZvr06aN8+fLphRdeUEpKiqZNm6b27dvrr7/+UnBwsDVf586dtXr1arVv315hYWE6ePCgOnTooNKlS2fpPOltXLBggR566CF5eHhkmHfUqFFKS0vTDz/8YDMt7LVTTDZv3lwBAQEaM2aMkpKSrAGfrHz+/Pz89NFHH6lXr14Op7OUpFmzZmnQoEGqV6+eRo0apfz582vt2rUaPHiw9u/frylTpljzTp48WSNGjNADDzygyMhInT9/XlOmTJGfn1+Wrs+lS5fUqlUrbdq0Sb169dLQoUOVkJCg2bNnq2HDhvr+++9Vu3ZtSVemzB07dqzatm2rQYMGydnZWQcPHtTKlSuVnJzsMCCWLjU1VT/++KPNDymyI6vXJDY21vr6PPvss/L391d8fLw2btyo3377TfXq1dOTTz6pxMREffbZZ3r77bet03Ne/aOZa6W/v7/88ktFRESoWLFi161vVq9rVr836tevr//973/auHFjtvosAAAA3KUMAAAAco25c+caSWbu3LkO92/YsMFIMoGBgebMmTPW9KSkJOPr62vq1atnk79UqVJGkpk9e7ZdWdWqVTMVKlQwiYmJNunLly+3q8Ojjz5q/Pz8zD///GOT96effjLOzs5m3Lhxmbbtgw8+MJLM//73P2ta+fLlzZNPPmmMMebFF180xYoVs+5btGiRkWTefvtta9q5c+fsyl23bp2RZCZPnmxNi42NNZLM8OHDbfJu3LjRLq8jO3fuNJJM27ZtM21Xum+++cZIMl26dDFpaWnW9B07dhhnZ2fTqFEja9rBgweNJOPp6WkOHTpkTT9+/Lhxc3MzFovFvPXWWzbld+jQweTLl8+cPXvWmtanTx8jyXTo0MHmnD///LOxWCymZcuWNmVk9foZY4wkI8msXbvW7pj09+mGDRusaYULFzYPP/xwRpfHGGPMnj17jMViMQ0bNjTJycnW9CNHjhhvb29TqlQpc/nyZZs6WCwWs2XLFptyWrdubVxcXGyuRfo1DQ0NvW4dHAkNDTXX3lpl5z2fnJxsatWqZby8vMz+/fvNhx9+aCSZ559/3ubY9M9vRp9vR9KvdUbbkCFD7MrPyvdDepqfn5/5999/7c6bmppqjMnea5aet1mzZjav4/bt243FYjGSzMGDB63p48aNyzCtTZs2Nu/pbdu2GUlmxIgR1rRVq1YZSaZ///42dU9Pz8rtcnJysnnggQeMJOPt7W3atGljJkyYYNauXWtSUlLs8qd/5hxJ3/f444873J/dz1+fPn3s8h89etS4ubmZ7t272+175plnjJOTk9m/f78xxphTp04Zd3d3U7VqVXPhwgVrvmPHjhkvLy+7z7Cjz/XUqVONJLNmzRqbcyUkJJigoCCbz1vNmjVNpUqVHLY9MwcOHDCSzLBhw66bL/1zfvW1yc41mT59upFktm7det3zOHpvZmbo0KFGknF1dTWNGzc2w4cPN8uWLTOnT5+2y5ud65qV740ffvjBSDJvvvlmlusLAACAuxdTfQIAAORB4eHhNiPsPD09Va9ePeu0dVfz8fFReHi4Tdrvv/+unTt3qkePHkpOTtbJkyetW6NGjZQ/f3598803kqSEhAR9+eWXevTRR+Xu7m6TNzg4WOXKlbPmvZ6r1/mT/m9EX2hoqCQpNDRUR48e1V9//WWTL/04SdaRTWlpaUpISNDJkydVvXp1eXt7a+vWrdZ85cuXV2hoqD788ENdvnzZmh4dHS0XF5dMR68lJiZKkry8vDJtV7rPPvtM0pVRQVdPy1e9enW1bdtWGzdu1IkTJ2yOad++vUqVKmX928/PTxUqVJCTk5OGDBlik7dx48a6dOmSw2k5X3zxRZtz1qpVS82bN9e6detspn7L6vW7uu5hYWFZar+3t7f++OMP7dq1K8M8K1askDFGL774olxdXa3pxYoVU3h4uP7++2+76QPr16+vkJAQm7RmzZrp8uXLNtciODhYxphbMtovu+95V1dXLVmyRMYYdejQQU899ZRq166tyMjIm65LurFjx2rt2rV229NPP22XNyvfD19//bVOnjyp559/XsWLF7crI32UbXZes/S8ERERNmvFPfDAA3ZrtWXm2WeftXlP16lTRwUKFLBpwxdffCHpyijDq7Vu3drh9LyOuLq66rvvvtPEiRNVqlQprV69WuPGjVPz5s1VokSJDKcpvZ4XXnjBYXp2P3+OfPLJJ0pOTla/fv1s3pcnT55U27ZtlZaWpnXr1kmS1q5dq4sXL2rw4ME2a5EGBATo8ccfz9L5FixYoIoVK6pWrVo250pJSVHz5s21ceNGXbhwQdKV74AjR444nAI2M+nfjT4+Ptk+NjvXJP1zsWLFCl28eDHb57qed955Rx9++KEaNGigbdu2acqUKercubMCAwP10ksvKTU11Zo3O9c1K9JHa2dl6m0AAADc/Qj8AQAA5EGOps0rUqSITp06ZZdetmxZm4fwkrR7925J0rhx4+Tn52ezFS1aVElJSYqPj5d0ZWq0tLQ0RUdH2+X18/NTbGysNW9KSori4uJstvTAU5kyZVSyZElrYCb9v+mBv0aNGsnZ2dm6zl9MTIx8fHxsplf79ttv1bRpU+XPn1+FChWy1iEhIUH//fefTRsHDhyo+Ph4ffnll5KuTJW4dOlSPfLII5lOr5ge8Lt2Tb3rOXjwoJycnBwGHO6//35rnqs5eh0LFy6swMBAubm52aVLcvgaOzpn5cqVlZqaqr///tualp3rJ10JoGbVtGnT9N9//6lq1aoqW7as+vfvrxUrVigtLc2aJ7396dfjaulpBw4csEnP6L0uOb4Wt0J23vPpypYtq6lTp2rnzp1KTU3Vxx9/fN2pDbOratWqCgsLs9uuncpWytr3Q3oALbP11LLzmqX/t2LFinZ5K1eufN3zXCsrbUj/zJUrV84ur6PrkpECBQpo1KhR+u2333TmzBmtXbtWQ4YM0X///afevXvrxx9/zFbdM/rcZPfz50j6d3dYWJjd+zI9uJr+3kx/7Rxdi6xen927d2vPnj0OPwdz5sxRamqqdQraSZMmyd3dXY0bN1bx4sX1+OOPa9GiRUpJScn0POlBXmNMlup1bR2lrF2Tbt26KSwsTJMmTZKPj4+aNWumyZMn23xP3iiLxaJevXppw4YNSkxM1E8//aTXXntNXl5eeuONN2zW2czOdc2K9OuWlXUtAQAAcPdjjT8AAIA86NpA3vV4enrapaU/JHz++eczXA8oPdCUnrdnz54ZjpRLXxdr06ZNNiP0pCvBxfHjx0u6Mnpv/vz5io2NVUxMjMqVK2ddC8nLy0s1atRQTEyMHn30Uf3111/q0KGD9UHmTz/9pBYtWqhcuXJ6/fXXVbp0aXl4eMhisahbt242ASZJ6tixo5555hlFR0erffv2WrJkiZKSktS/f/9Mr9l9990nNzc37dixI9O8NyOj1/F6r++NPBiXsn/9JMfvnYy0a9dOhw4d0urVq/Xdd99p3bp1io6OVuPGjbVu3Tqb0WLZcTuuRWay856/WvoItAsXLig2NtZhQOpOyM73w90qozY4es1vZbDDy8vLGlStXr26Bg4cqLlz56phw4ZZLsPR5+ZGPn+OpLf/ww8/VGBgoMM82V1PMbPzVa1aVVOnTs0wT/p6gfXr19f+/fv19ddfa8OGDdqwYYMWLVqkiRMnauPGjdcdzZdexunTp2+ojlLWrombm5vWrl2rbdu26euvv9b333+vsWPHavz48Vq0aJE6dOiQ7fM74urqqtq1a6t27drq2LGjKlWqpOjoaI0cOdJa56xe16xIv27ZOQYAAAB3LwJ/AAAAyLb77rtP0pWH65lN5ViuXDlZLBalpKRkmrd69epau3atTdrVD6HTA38bNmxQTEyMdbRfutDQUC1atMjhNJ+LFi1SamqqvvrqK5UuXdqanpSU5HC0jJubm3r37q133nlHR48eVXR0tIoXL55hoPNq7u7uat26tT777DN98803atGiRabHlClTRmlpadq9e7fNKEVJ+vPPPyXJpt630u7du1WvXj27czo7O1unEs3u9bsRPj4+6tmzp3r27CljjEaMGKE33nhDK1asUOfOna3vhT/++ENly5a1q690a4MWNyo77/l07777rlauXKkRI0Zo+fLl6tu3r3bu3GkTiLibRuOkj0rbsWPHdd/f2XnN0v+7Z8+eDPPeSsHBwUpLS9PevXvtRr3GxsbedPnpn6kjR45Y0270NbxVn7/0725fX99M35vBwcGSrlyLZs2a2ezL6vW57777dOLECTVr1sw6/ev1FChQQB07dlTHjh0lSe+//76GDBmi6OhoDR8+PMPjgoKC5OXl5XC66qzUUcraNUlXt25d1a1bV5L0zz//qGbNmho9erQ18HcrP6sVKlRQ4cKFbd5H2bmuWanLvn37JElVqlS5ucoCAADgrsBUnwAAAMi2mjVrqkqVKoqKirKbWlGSLl++bB1BUKRIEbVu3VrLly/Xli1b7PIaY6zrMxUuXNhuKsJrA3+S9PHHH9us75cuNDRUcXFxioqKkiQ1bdrUui99BNC1I34mTZqU4WiZAQMGKDU1VS+99JK2bNmivn37Znk01CuvvCIPDw/1798/w4fkixYt0rfffivpynp9khQZGWlTx127dmnlypVq1KjRbRuN8cYbb9ic85dfftG6dev00EMPqUCBApJu7PplVWpqqs6cOWOTZrFYrNNIpr+XHn30UVksFk2ZMkWXLl2y5j127Jjmzp2rUqVKZTr1ZEYuXbqkPXv26PDhwzfWiKtk5z0vSb/99puGDx+uBx98UK+99poWL16sxMRE9erVy+bapr8WNzKq6VZr0aKFfH199dZbb+nYsWN2+9PfJ9l5zdLzTp061WY9s/T3463Wtm1bSdLbb79tk7569Wrr9I+Z2bFjh8P2S9Lnn38uyXaa0ht9DbP7+StQoIDDc3Tp0kVubm4aN26cwzXgEhISlJycLElq3ry53NzcNHPmTJv17OLi4rK8dmHv3r0VFxeX4ci0q6e8dTQ15QMPPCAp8+vl7Oysxo0bZ3mtw6tl55o4qmOJEiXk5+dnU8fsvs5xcXEZjhD/4YcfdPr0aZv3UXaua1bqsmXLFrm4uGRrZCoAAADuXoz4AwAAQLZZLBZ99NFHatasmapVq6YnnnhC999/v86fP699+/Zp+fLlioyMVN++fSVJM2fOVKNGjdSkSRP17t1bNWvWVFpamg4cOKAVK1aod+/e1uk8r6dkyZIqU6aMvv/+e0myC/w1btxYTk5O+v777+Xr62szeqFDhw56++231bp1aw0cOFCurq5au3atdu7cKV9fX4fnq1Spkho1aqQFCxbIYrHoiSeeyPI1qlKlipYtW6bu3burevXq6tKli0JCQuTh4aG///5bK1as0G+//aavvvpK0pWH7F26dNHixYv133//6ZFHHlFcXJxmzJghd3d3vfPOO1k+d3b9/fffatmypR599FEdO3ZM7733njw8PDRlyhRrnhu5fll19uxZBQYG6tFHH1XNmjVVtGhRHTx4UDNnzlThwoWtAZoKFSpo+PDheuONN9SkSRN17dpVZ8+e1axZs3Tu3DktXLjwhqepPHLkiCpVqqTQ0FDriNGbkdX3fFJSkrp16yYvLy8tWLBATk5OqlmzpiZPnqxhw4Zp8uTJ1un9KleurIIFC+r999+Xp6enChUqpKJFi9qNxnLkhx9+sAneXO3xxx/P9gglT09PRUdHq1OnTqpSpYr69++vcuXK6cSJE/r6668VERGhdu3aZes1q1ixooYMGaL33ntPzZo1U8eOHXX8+HG99957ql69un799dds1TEzrVu3VsuWLTV79mydPHlSYWFhOnjwoGbNmqVq1app586dmZaxbt06vfzyy2rRooUaNmyogIAAJSQkKCYmRitXrlRgYKAiIiKs+evVq6f33ntPTz31lNq0aaN8+fIpJCQk09G82f381atXT+vWrdPkyZNVsmRJ65SgJUqU0MyZM9W/f39VqlRJvXr1UqlSpXTixAn9/vvv+vzzz/Xnn38qODhYRYoU0bhx4/Tyyy+rYcOG6tmzp86fP69Zs2apfPny+vnnnzN93zz77LNau3athg8frm+//VbNmjWTl5eXDh8+rPXr18vd3d26LmulSpVUr149hYSEqFixYjp27JhmzZolV1dXdevWLdPXonPnzlq1apW2bdtmHY2XFdm5JhMnTtQ333yjRx55RKVLl5YxRl988YX27NmjF1980eb6S9JLL72kxx9/XO7u7qpSpUqGI+r+/fdf1alTRyEhIXrooYdUpkwZJScn67ffftPChQuVL18+TZo06Yaua2bfG8YYrVmzRq1atbIGCQEAAHCPMwAAAMg15s6daySZuXPnOty/YcOGDPf36dPHXPvPw1KlSpnQ0NAMz3fo0CHz5JNPmlKlSpl8+fIZHx8f88ADD5gRI0aYw4cP2+Q9ceKEeeGFF8x9991n3NzcjLe3t6lSpYp55plnzB9//JHlNvbr189IMsHBwQ73V69e3UgyHTt2tNv32WefmQceeMB4enqaIkWKmK5du5q///77uu388MMPjSTTrFmzLNfxav/++6954YUXTJUqVUz+/PmNq6urCQ4ONj179jQbNmywyXvp0iXz+uuvm4oVKxpXV1dTuHBh065dO7Nz506bfAcPHjSSzLhx4+zOFxoaakqVKmWXnv7euPqc6a/58ePHTc+ePY2Pj4/x8PAwDz74oPn555/tysjO9ZNk+vTp4/CaXFuX5ORkM2LECFOnTh3j4+NjXF1dTalSpUx4eLj566+/7I6fNWuWqVGjhnFzczMFCxY0YWFh5vvvv7fLl1EdHF2L9Gt6vfd7RkJDQ+0+O8Zk7T0fHh5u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ejbXqlKlSqpSpYrmzZtH4A+4R91IH3L1w6875eq+5U7+oMXFxeW6/ZB0JUiaPtrv6hF7WTV37lw1bNhQxYsXt9t3//33KzY2Vq+//rreeeedbJd9s2rXri13d3dt3LjRZuThjz/+qCJFiqh27drauHGjzTVKH0F6pwN/jRs3VqdOnax/V6hQQYMHD9aHH35o17feaek/WLpbdOnSRZ07d9aBAwdUpkyZnK4OgDzi4MGD2rRpk5YvX64nn3xSCxcu1Lhx426qzLfeekvz5s3Tc889p6lTp8pisVj3jRo1Sh999FGWf6z08MMPq3bt2pKk/v37y9fXV5MnT9bKlSvVpUsXa7433nhDS5cu1QsvvKApU6ZY0wcOHKguXbqoffv26tu3r7766qvbUk8AwL3ndvSBt0NSUpLy58+f09UAchxTfeKu0L17d506dUpr1661pqWkpOiTTz7JcJqtN998Uw0aNFCRIkXk4eGhWrVqZThd2IIFC1S3bl15enqqcOHCatKkic0v14ODg/XII4/o66+/Vu3ateXh4WENih04cECdO3eWj4+PPD09Va9ePYdTYN4oNze3m/oV/8aNG3Xy5EmFhYVlKX96cOvaac2uValSJfn6+mr//v1ZrkuPHj20Y8cO7dmzx5oWFxenb7/99rrTpf344486dOiQunXrpm7duun777/Xv//+m6Vzuru7q06dOjp79qyOHz8uSdbg3ptvvqk///xTkjR69GgdP35cs2bNshllI10Z7fjFF1/IGJPltgK4e9xIH3LtGn/pUxbv27dPffv2VaFCheTt7a3w8HCdP3/e5tjLly/r1VdfVdmyZeXm5qbg4GC9/PLLSk5Otsl3vb7l6jX+5s2bp86dO0uSHnzwQes0XTExMerTp498fX116dIluza0aNFCFSpUyPb1cqRUqVI2D/Cy4+LFi1qzZk2G/VBwcLB69+6t2bNn6+jRo5mW9+uvv+rhhx+Wl5eXChQooIceekhbtmyx7r/e9XLE1dVVderU0Y8//miT/uOPP6p+/fpq2LChw32FChVSlSpVJElpaWmaNm2a7r//frm7u8vf319PPvmk/vvvv0zbczMaN24sSXZ98ZEjR/TEE0/I399fbm5uuv/++zVnzhy74y9evKjx48erfPnycnd3V2BgoB577DGb8rLatqvX+IuPj5eLi4smTJhgd87Y2FhZLBa999571rQzZ87oueeeU1BQkNzc3FSuXDlNnjzZOk331fn69u0rb29vFSpUSH369Mlw+u/099uKFSsyuHoAcOstXLhQhQsXVps2bdSpUyctXLjwpsq7cOGCIiMjVbFiRes0oNfq1auX6tate0PlO+pHLly4oClTpqh8+fLWmVSu1rZtW/Xp00dr1qyx9r+3u54AgLtfVvrAM2fOaNiwYQoODpabm5tKlCih3r172/wYN7N7lPRlEK69v3O09nffvn1VoEAB7d+/X61bt1bBggX1+OOPS5J++OEH63IWbm5uCgoK0rBhw3ThwgW7eu/Zs0ddunSRn5+fPDw8VKFCBY0aNUqStGHDBlksFn322Wd2xy1atEgWi0WbN2/O9vUEbjcCf7grBAcHq379+vr444+taV999ZUSEhLUrVs3h8dMnz5dNWvW1CuvvKJJkybJxcVFnTt3tgvKTZgwQb169VK+fPn0yiuvaMKECQoKCrJbgyA2Nlbdu3dX8+bNNX36dNWoUUPx8fFq0KCBvv76az311FN67bXXdPHiRT366KMOv/AduXTpkk6ePGmzXfsQ+WZs2rRJFovFZvqy60nvSIsUKXLdfAkJCfrvv/9UuHDhLNelSZMmKlGihBYtWmRNW7JkiQoUKKA2bdpkeNzChQtVtmxZ1alTR23btpWnp6fNeyEz6Z1/oUKFrGmRkZHy8/PTk08+qe3bt2vGjBl64YUXVLVqVbvja9WqpTNnzuiPP/7I8jkB3D1upA/JSJcuXXT27FlFRkaqS5cumjdvnl1wo3///ho7dqweeOABvf322woNDVVkZKTDcznqW67VpEkTPfPMM5Kkl19+WR999JE++ugjVapUSb169dKpU6fs1i1N/1FFZiP50l3bDyUkJGTximRu+/btSklJ0QMPPJBhnlGjRuny5ct6/fXXr1vWH3/8ocaNG+u3337Tiy++qDFjxujgwYNq2rSptm7dKun61ysjjRo10pEjR2zWVEqfjqxBgwbWaT+lKyMzN23apPr161t/KPLkk09q+PDhatiwoaZPn67w8HAtXLhQLVu2dBiUvVXS63t1XxwfH6969epp3bp1Gjp0qKZPn65y5cqpX79+mjZtmjVfamqqHnnkEU2YMEG1atXSW2+9pWeffVYJCQnatWuXNd+NtM3f31+hoaFaunSp3b4lS5bI2dnZGpw9f/68QkNDtWDBAvXu3VvvvPOOGjZsqJEjRyoiIsJ6nDFG7dq100cffaSePXtq4sSJ+vfff9WnTx+HdfD29lbZsmXtgrYAcDstXLhQjz32mFxdXdW9e3ft3btXP/300w2Xt3HjRp0+fVo9evSQs7PzLazpFY76kY0bN+q///5Tjx49Mhyh17t3b0nSl19+eUfqCQC4+2XWB547d06NGzfWu+++qxYtWmj69OkaNGiQ9uzZY/1xf1bvUbLj8uXLatmypYoWLao333xTHTt2lHRluZ/z589r8ODBevfdd9WyZUu9++671j4u3c6dOxUSEqJvv/1WAwYM0PTp09W+fXt98cUXkq78ADIoKMhhoDP9eWb9+vVvqO7AbWWAHDR37lwjyfz000/mvffeMwULFjTnz583xhjTuXNn8+CDDxpjjClVqpRp06aNzbHp+dKlpKSYKlWqmGbNmlnT9u7da5ycnEyHDh1MamqqTf60tDTr/5cqVcpIMmvWrLHJ89xzzxlJ5ocffrCmnT171pQuXdoEBwfblXmt9HKv3caNG+cw/08//WQkmblz51633Kv17NnTFClSxC794MGDRpKZMGGCOXHihImLizMxMTGmZs2aRpL59NNPrXklmX79+pkTJ06Y48ePm59//tm0atXKSDJTpkyxKffq1yzduHHjjCRz4sQJ88ILL5hy5cpZ99WpU8eEh4dbzzNkyBCb8lJSUkyRIkXMqFGjrGk9evQw1atXt2tTaGioqVixojlx4oQ5ceKE2bNnjxk+fLiRZPf+MMaYTz75xEgyPj4+pkyZMnbvmXSbNm0yksySJUsc7gdwd7qZPuTa7+L077EnnnjCJl+HDh1svmN37NhhJJn+/fvb5HvhhReMJPPtt99a0zLqW9L39enTx/r3smXLjCSzYcMGm3ypqammRIkSpmvXrjbpU6dONRaLxRw4cCCDq3NFnz59HPZDoaGhGR6TP39+m7pl5oMPPjCSzO+//2637+prHx4ebtzd3c3Ro0eNMcZs2LDBSDLLli2z5m/fvr1xdXU1+/fvt6YdPXrUFCxY0DRp0sSaltH1ysiqVauMJPPRRx8ZY4w5duyYkWS+++47c/bsWePs7GxWrVpljDFm165dRpJ57bXXjDHG/PDDD0aSWbhwoU2Za9assUsPDQ21ubbpfXFm/Xr6tZgzZ445ceKEOXr0qFmzZo0pV66csVgsZtu2bda8/fr1M4GBgebkyZM2ZXTr1s14e3tbPwNz5swxkszUqVPtzpf+b6Cbadv//vc/h6975cqVbf4t9uqrr5r8+fObv/76yybfiBEjjLOzszl8+LAxxpjPP//cSDJvvPGGNc/ly5dN48aNM7yGLVq0MJUqVbJLB4Db4eeffzaSzNq1a40xV75LS5QoYZ599llrnvTv/WvvodJNmTLFSDIHDx40xhgzffp0I8l89tlnN1W39H8TrVu3zpw4ccL8888/5pNPPjF+fn7Gzc3N/PPPP9a806ZNy/Scp0+fNpLMY489dkvrCQC4N2WlDxw7dqyRZJYvX253fPr9R1buUdLvja6913N0b5V+vztixAi78hw9A4yMjDQWi8X8/fff1rQmTZqYggUL2qRdXR9jjBk5cqRxc3MzZ86csaYdP37cuLi4ZPiMF8hpjPjDXaNLly66cOGCvvzyS509e1ZffvnldaeHvHr9vf/++08JCQlq3LixfvnlF2v6559/rrS0NI0dO9ZuesdrpycpXbq03Vp2q1evVt26dW3W+ClQoIAGDhyoQ4cOWaeRvJ6QkBCtXbvWZrv21yU349SpU9cdlTdu3Dj5+fkpICBATZs21f79+zV58mQ99thjNvmio6Pl5+enokWLqnbt2lq/fr1efPFFm1/jZ0WPHj20b98+/fTTT9b/Xu91/Oqrr3Tq1Cl1797dmta9e3f99ttvDkfg7dmzR35+fvLz81PFihU1ZcoUPfroozZD/dN17NhRrVu31unTpzVjxowM12xMv353ei1JALdOdvuQjFy7Xmrjxo116tQpJSYmSrrSL0iy+258/vnnJclu1LmjviU7nJyc9Pjjj2vlypU6e/asNX3hwoVq0KCBSpcunWkZ7u7udv3QW2+9dcN1utapU6ckKdMR4qNHj77uqL/U1FR98803at++vc2abYGBgerRo4c2btxofR2yq0GDBnJycrKu3ffjjz8qX758qlOnjgoUKKBq1apZR46l/ze971+2bJm8vb3VvHlzm1GTtWrVUoECBbRhw4YbqpMjTzzxhPz8/FSsWDG1atVKCQkJ+uijj6zr/xpj9Omnn6pt27YyxtjUp2XLlkpISLD+O+jTTz+Vr6+vzbqG6dL/DXQzbXvsscfk4uKiJUuWWNN27dqlP//8U127drWmLVu2TI0bN1bhwoVtzhEWFqbU1FR9//33kq58tlxcXDR48GDrsc7Ozg7rny69TAC4ExYuXCh/f389+OCDkq58l3bt2lWLFy9WamrqDZWZ3q8VLFjwltQxLCxMfn5+CgoKUqdOnZQ/f36tXLlSJUqUsOZJ//fE9c6Zvi+9fre6ngCAe0tW+sBPP/1U1atXV4cOHeyOT7//yMo9yo24+h4i3dXPAJOSknTy5Ek1aNBAxhj9+uuvkqQTJ07o+++/1xNPPKGSJUtmWJ/evXsrOTnZZompJUuW6PLly1mehQe401h5GXcNPz8/hYWFadGiRTp//rxSU1PVqVOnDPN/+eWXmjhxonbs2GGzrtLVX8z79++Xk5OTKleunOn5HT08/fvvvxUSEmKXnj6d2N9//21d/ycjvr6+WV5/70aZ66xNN3DgQHXu3FlOTk4qVKiQ7r//frm5udnla9eunYYOHaqUlBT99NNPmjRpks6fP28XMM1MzZo1VbFiRS1atEiFChVSQECAdV1BRxYsWKDSpUvLzc1N+/btkySVLVtWnp6eWrhwoSZNmmSTPzg4WLNnz1ZaWpr279+v1157TSdOnJC7u7vD8uvUqaPVq1dbF7l3JP363cw/MgDkrOz2IRm59h/76cGs//77T15eXvr777/l5OSkcuXK2eQLCAhQoUKF9Pfff9ukZyUwl5nevXtr8uTJ+uyzz9S7d2/FxsZq+/btioqKytLxzs7Ot70fkq7fF0lSmTJl1KtXL82aNUsjRoyw23/ixAmdP3/e4bqFlSpVUlpamv755x/df//92a5bev93dXCvZs2a1pvBBg0a2OxzdXW1rlO0d+9eJSQkqGjRog7LTl9f9lYYO3asGjdurHPnzumzzz7T4sWLbfrhEydO6MyZM5o1a5ZmzZp13frs379fFSpUyHAaN+nm2ubr66uHHnpIS5cu1auvvirpys2vi4uLzY+L9u7dq507d8rPz++65/j7778VGBioAgUK2Oy/3jqWxhj6bgB3RGpqqhYvXqwHH3zQZq30kJAQvfXWW1q/fr1atGiR5fLSv7u8vLwkyebHPderw4kTJ2zSfHx85Orqav17xowZKl++vBISEjRnzhx9//33dvd+6cG7653z2uBgduoJAMhdstoH7t+/3zrNZkayco+SXS4uLjY/cEl3+PBhjR07VitXrrRbvzx96YsDBw5IUqbPditWrKg6depo4cKF6tevn6QrwdB69erZPRsA7hYE/nBX6dGjhwYMGKC4uDg9/PDDNmu2Xe2HH37Qo48+qiZNmuj9999XYGCg8uXLp7lz59qsL5cdGY0Gu9sVKVLErgO72n333ZelB74lSpSw5mvdurV8fX01dOhQPfjgg3ajAzPTo0cPzZw5UwULFlTXrl0zDB4mJibqiy++0MWLF3XffffZ7V+0aJFee+01m4d6+fPnt2lPw4YN9cADD+jll1/WO++8k616pku/fr6+vjd0PIC7Q1b7kOvJaN2aa4NaWQ023Iq+pXLlyqpVq5Z1jbQFCxbI1dVVXbp0uemyb4X0NWP/++8/hzdcVxs1apQ++ugjTZ48We3bt78Dtfs/jRo1UlRUlM6cOWNd3y9dgwYNNGfOHF26dEkbN25UrVq1rD8oSUtLU9GiRR2u6SApw4DWjahataq1j2vfvr3Onz+vAQMGqFGjRgoKClJaWpokqWfPnhmufVetWrUsn+9m29atWzeFh4drx44dqlGjhpYuXaqHHnrIpj9NS0tT8+bN9eKLLzoso3z58lmu77X+++8/+m4Ad8S3336rY8eOafHixVq8eLHd/oULF6pFixbWvuPChQsOy0lf6z09X8WKFSVJv//+e6b94j///GP3g6INGzaoadOm1r/r1q1r/cFj+/bt1ahRI/Xo0UOxsbHWH1ak/4h1586dGZ5z586dkmT9AW126gkAyF2y2gfeKhnda2c0ut7Nzc3uuWNqaqqaN2+u06dP66WXXlLFihWVP39+HTlyRH379rXeV2VH79699eyzz+rff/9VcnKytmzZovfeey/b5QB3CoE/3FU6dOigJ598Ulu2bLGZOupan376qdzd3fX111/b/IJx7ty5NvnKli2rtLQ0/fnnn6pRo0a261OqVCnFxsbape/Zs8e6P6dVrFhRCxcuVEJCgry9vW9ZuU8++aTefvttjR49Wh06dMjWL+p79OihsWPH6tixY/roo48yzLd8+XJdvHhRM2fOtHtwFxsbq9GjR+vHH3+0mWr1WtWqVVPPnj31v//9Ty+88ILdaJ2sSP/FUvpNMIB7U1b7kJtRqlQppaWlae/evTbfGfHx8Tpz5swN9wuZfcf27t1bEREROnbsmBYtWqQ2bdpkOrXmnZL+MPDgwYOqWrXqdfOWLVvW+p197Yh6Pz8/eXp6ZtjvOjk5KSgoSNKNjdBu1KiRZs6cqXXr1unXX3/V8OHDrfsaNGigCxcuaNWqVTpw4IDNL1XLli2rdevWqWHDhnf8R0Kvv/66PvvsM7322muKioqSn5+fChYsqNTU1Ex/1FO2bFlt3bpVly5dUr58+TLMczNta9++vZ588knr5+2vv/7SyJEj7c5x7ty5TOtbqlQprV+/XufOnbMZ9efo/ZDu4MGDql69erbrDQDZtXDhQhUtWlQzZsyw27d8+XJ99tln1u/pjPoy6cp3mqenp/Xep1GjRipcuLA+/vhjvfzyyxn+AEm6MrvA2rVrbdKu9x3o7OysyMhIPfjgg3rvvfeso+0bNWqkQoUKadGiRRo1apTDc3744YeSpEceeSTb9QQA5C5Z7QPLli2rXbt2XbesrNyjpN/nnjlzxib92tl1ruf333/XX3/9pfnz59sst3RtP5q+xERm9Zau/OgxIiJCH3/8sS5cuKB8+fLZLHEA3G1Y4w93lQIFCmjmzJkaP3682rZtm2E+Z2dnWSwWm197HDp0SJ9//rlNvvbt28vJyUmvvPKK3a85MpuSTLoy8m3btm3avHmzNS0pKUmzZs1ScHBwlqYQvd3q168vY4y2b99+S8t1cXHR888/r927d2vFihXZOrZs2bKaNm2aIiMjrVOlObJgwQKVKVNGgwYNUqdOnWy2F154QQUKFMhwFMLVXnzxRV26dElTp07NVj3Tbd++Xd7e3jc0fRyAu0dW+5Cb0bp1a0nStGnTbNLTv3/atGlzQ+Xmz59fkv3NTbru3bvLYrHo2Wef1YEDB+6qdQRq1aolV1dX/fzzz1nKP3r0aF26dElvvPGGTbqzs7NatGihFStW6NChQ9b0+Ph4LVq0SI0aNbJONZbZ9XIk/UckU6dO1aVLl2xG/AUHByswMNBap6t/cNKlSxelpqZap7O82uXLl7NVh+wqW7asOnbsqHnz5ikuLk7Ozs7q2LGjPv30U4c3p1dPAdexY0edPHnS4a9Q0/8NdLNtK1SokFq2bKmlS5dq8eLFcnV1tRsJ0qVLF23evFlff/213fFnzpzR5cuXJV35bF2+fFkzZ8607k9NTdW7777r8NwJCQnav3+/zesIALfDhQsXtHz5cj3yyCN29yydOnXS0KFDdfbsWa1cudLal33xxRc6fPiwTTmHDx/WF198oRYtWlgDZ56ennrppZe0e/duvfTSSw7vURcsWKBt27bJ3d1dYWFhNltmPwJq2rSp6tatq2nTpunixYvWc77wwguKjY3VqFGj7I5ZtWqV5s2bp5YtW6pevXrZricAIPfITh/YsWNH/fbbb/rss8/syknvN7Jyj1KqVCk5Oztb1wJP9/7772e53un97NX9lTFG06dPt8nn5+enJk2aaM6cOXb99rV9na+vrx5++GEtWLBACxcuVKtWrZh9BHc1RvzhrpPR1FVXa9OmjaZOnapWrVqpR48eOn78uGbMmKFy5cpZpyWRpHLlymnUqFF69dVX1bhxYz322GNyc3PTTz/9pGLFiikyMvK65xkxYoQ+/vhjPfzww3rmmWfk4+Oj+fPn6+DBg/r000+zvf5dRt577z2dOXNGR48elSR98cUX+vfffyVJTz/99HVH8jVq1EhFihTRunXrrruW3o3o27evxo4de0NTsj377LPX3X/06FFt2LBBzzzzjMP9bm5uatmypZYtW6Z33nknw18CSVemoGndurU++OADjRkzxjrtXFatXbtWbdu2ZZ0gIBfISh9yM6pXr64+ffpo1qxZOnPmjEJDQ7Vt2zbNnz9f7du3ty52nl01atSQs7OzJk+erISEBLm5ualZs2bWtdf8/PzUqlUrLVu2TIUKFbrhAGNGvvjiC/3222+SpEuXLmnnzp2aOHGiJOnRRx+97vSR7u7uatGihdatW6dXXnkl03Olj/qbP3++3b6JEydq7dq1atSokZ566im5uLjof//7n5KTk20ChZldL0dKliypoKAgbd68WcHBwSpWrJjN/gYNGujTTz+VxWJRw4YNremhoaF68sknFRkZqR07dqhFixbKly+f9u7dq2XLlmn69Ok3tJ5kVg0fPlxLly7VtGnT9Prrr+v111/Xhg0bFBISogEDBqhy5co6ffq0fvnlF61bt06nT5+WdGWU6IcffqiIiAht27ZNjRs3VlJSktatW6ennnpK7dq1uyVt69q1q3r27Kn3339fLVu2tJtid/jw4Vq5cqUeeeQR9e3bV7Vq1VJSUpJ+//13ffLJJzp06JB8fX3Vtm1bNWzYUCNGjNChQ4dUuXJlLV++3Lr+xrXWrVsnY4zatWt3S64zAGRk5cqVOnv2rB599FGH++vVqyc/Pz8tXLhQXbt21aRJk1SvXj098MADGjhwoIKDg3Xo0CHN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2eQdOnSovvzyS23YsEElSpS4bl1CQkIkSfv27XO4383NTV5eXjYbAAAAAMAegT8AALJgyZIlioiI0Lhx4/TLL7+oevXqatmypY4fP+4w//Lly3Xs2DHrtmvXLjk7O6tz587WPG+88YbeeecdRUVFaevWrcqfP79atmypixcv3qlmAQDyMFdXV9WqVUvr16+3pqWlpWn9+vWqX7++w2POnz8vJyfb20hnZ2dJV37Qkv7foUOH6rPPPtO3336r0qVLZ1qXHTt2SJICAwNvpCkAAAAAgP+PwB8AAFkwdepUDRgwQOHh4apcubKioqLk6empOXPmOMzv4+OjgIAA67Z27Vp5enpaA3/GGE2bNk2jR49Wu3btVK1aNX344Yc6evSoPv/88zvYMgBAXhYREaHZs2dr/vz52r17twYPHqykpCSFh4dLknr37q2RI0da87dt21YzZ87U4sWLdfDgQa1du1ZjxoxR27ZtrQHAIUOGaMGCBVq0aJEKFiyouLg4xcXF6cKFC5Kk/fv369VXX9X27dt16NAhrVy5Ur1791aTJk1UrVq1O38RAAAAACAXYY0/AAAykZKSou3bt9s8+HRyclJYWJg2b96cpTKio6PVrVs35c+fX5J08OBBxcXFKSwszJrH29tbISEh2rx5s7p163ZrGwEAgANdu3bViRMnNHbsWMXFxalGjRpas2aN/P39JUmHDx+2GeE3evRoWSwWjR49WkeOHJGfn5/atm2r1157zZpn5syZkq5Me321uXPnqm/fvnJ1ddW6des0bdo0JSUlKSgoSB07dtTo0aNvf4MBAAAAIJcj8AcAQCZOnjyp1NRU60PQdP7+/tqzZ0+mx2/btk27du1SdHS0NS0uLs5axrVlpu9zJDk5WcnJyda/ExMTs9QGAAAyMnToUA0dOtThvpiYGJu/XVxcNG7cOI0bNy7D8tKn/MxIUFCQvvvuu2zXEwAAAACQOab6BADgNouOjlbVqlVVt27dmy4rMjJS3t7e1i0oKOgW1BAAAAAAAABAbkDgDwCATPj6+srZ2Vnx8fE26fHx8QoICLjusUlJSVq8eLH69etnk55+XHbLHDlypBISEqzbP//8k52mAAAAAAAAAMjFCPwBAJAJV1dX1apVS+vXr7empaWlaf369apfv/51j122bJmSk5PVs2dPm/TSpUsrICDApszExERt3br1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)

```
<Figure size 1800x500 with 4 Axes>
```

```
Saved: /content/05_three_way_comparison.png
```


## 10. Ablation — Description Coverage Impact

A small number of games have no description (the exact count, computed in Section 4, is re-checked below). These receive a zero vector.
This section verifies that the zero-vector approach does not harm Model E's
performance for games that DO have descriptions.

We also confirm the routing rule: games with no description → Model D fallback.


`In [13]`

```python
# ── Check: are the 37 missing-description games in train or test? ─────────────
empty_mask_train = (descriptions[train_idx] == '')
empty_mask_test  = (descriptions[test_idx]  == '')

print(f'Missing descriptions in train: {empty_mask_train.sum()}')
print(f'Missing descriptions in test : {empty_mask_test.sum()}')

# ── Evaluate Model E on test games WITH descriptions only ─────────────────────
has_desc_test = ~empty_mask_test
y_test_with   = y_test[has_desc_test]
X_t5_test_with = X_t5_test[has_desc_test]

y_pred_e_with   = clf_e_final.predict(X_t5_test_with)
test_macro_with = f1_score(y_test_with, y_pred_e_with, average='macro')
test_minor_with = f1_score(y_test_with, y_pred_e_with, pos_label=0)

print()
print(f'Model E performance on games WITH descriptions ({has_desc_test.sum():,} games):')
print(f'  Macro F1    : {test_macro_with:.4f}')
print(f'  Minority F1 : {test_minor_with:.4f}')
print()
print(f'Model E performance on ALL test games ({len(y_test):,} games, incl. zero-vector):')
print(f'  Macro F1    : {test_macro_e:.4f}')
print(f'  Minority F1 : {test_minor_e:.4f}')
print()
print('Router rule confirmed:')
print(f'  Games with description    ({has_desc_test.sum():,}): route to Model E')
print(f'  Games without description ({empty_mask_test.sum():,}): route to Model D')

# ── Model D performance on the 37 no-description test games (if any) ─────────
if empty_mask_test.sum() > 0:
    y_test_empty   = y_test[empty_mask_test]
    X_t4_test_empty = X_t4_test[empty_mask_test]
    y_pred_d_empty  = clf_d.predict(X_t4_test_empty)
    if len(np.unique(y_test_empty)) > 1:
        macro_empty = f1_score(y_test_empty, y_pred_d_empty, average='macro')
        print(f'  Model D on no-description games: Macro F1={macro_empty:.4f}')
    else:
        print(f'  No-description test games all same class — F1 not meaningful')
```

**Output:**

```
Missing descriptions in train: 31
Missing descriptions in test : 6

Model E performance on games WITH descriptions (4,071 games):
  Macro F1    : 0.6496
  Minority F1 : 0.4949

Model E performance on ALL test games (4,077 games, incl. zero-vector):
  Macro F1    : 0.6485
  Minority F1 : 0.4936

Router rule confirmed:
  Games with description    (4,071): route to Model E
  Games without description (6): route to Model D
  No-description test games all same class — F1 not meaningful
```


## 11. Save All Outputs

Save the four output files to `/content/` then copy them to Google Drive.
After the notebook completes, download them to your local machine.

**Local placement:**
- `sbert_embeddings_raw.npy` → `data/processed/`
- `sbert_embeddings_pca{N}.npy` → `data/processed/`  *(N = PCA_COMPONENTS selected in 6a)*
- `pca_transformer.pkl` → `models/`
- `model_e.pkl` → `models/`


`In [14]`

```python
import os, shutil

# ── Save Model E ───────────────────────────────────────────────────────────────
joblib.dump(clf_e_final, '/content/model_e.pkl')
print('Saved: /content/model_e.pkl')

# ── Save ablation results ──────────────────────────────────────────────────────
import pandas as pd

# PCA component search results
pca_search_rows = []
for n in sorted(performance_results.keys()):
    pca_search_rows.append({
        'pca_components': n,
        'variance_retained': round(variance_results[n], 2),
        'cv_macro_f1_3fold': round(performance_results[n], 4),
        'selected': n == PCA_COMPONENTS
    })
pd.DataFrame(pca_search_rows).to_csv('/content/pca_search_results.csv', index=False)
print('Saved: /content/pca_search_results.csv')

# Three-way text ablation
ablation_rows = [
    {'approach': 'Model D (structured only)', 'text_features': 'none',
     'pca_components': 0,
     'test_macro_f1': round(test_macro_d, 4),
     'test_minority_f1': round(test_minor_d, 4),
     'test_auc': round(test_auc_d, 4),
     'test_accuracy': round(test_accuracy_d, 4)},
    {'approach': 'TF-IDF + LSA (50 dims)', 'text_features': 'TF-IDF',
     'pca_components': 50,
     'test_macro_f1': round(test_macro_tfidf, 4),
     'test_minority_f1': round(test_minor_tfidf, 4),
     'test_auc': round(test_auc_tfidf, 4),
     'test_accuracy': round(test_accuracy_tfidf, 4)},
    {'approach': f'Model E (SBERT PCA{PCA_COMPONENTS})', 'text_features': 'SBERT',
     'pca_components': PCA_COMPONENTS,
     'test_macro_f1': round(test_macro_e, 4),
     'test_minority_f1': round(test_minor_e, 4),
     'test_auc': round(test_auc_e, 4),
     'test_accuracy': round(test_accuracy_e, 4)},
]
pd.DataFrame(ablation_rows).to_csv('/content/sbert_ablation.csv', index=False)
print('Saved: /content/sbert_ablation.csv')

# ── Copy everything to Google Drive ───────────────────────────────────────────
DRIVE_OUTPUT = '/content/drive/MyDrive/fyp_pprs/outputs'
os.makedirs(DRIVE_OUTPUT, exist_ok=True)

# Dynamic filenames based on selected PCA_COMPONENTS
files_to_copy = [
    '/content/sbert_embeddings_raw.npy',
    f'/content/{PCA_NPY_FILENAME}',           # e.g. sbert_embeddings_pca100.npy
    '/content/pca_transformer.pkl',
    '/content/model_e.pkl',
    '/content/sbert_ablation.csv',
    '/content/pca_search_results.csv',        # new — PCA search results
    '/content/05_pca_variance.png',
    '/content/05_three_way_comparison.png',
]

print()
print('Copying files to Google Drive...')
for src in files_to_copy:
    if os.path.exists(src):
        dst = os.path.join(DRIVE_OUTPUT, os.path.basename(src))
        shutil.copy2(src, dst)
        size_mb = os.path.getsize(dst) / 1e6
        print(f'  Copied: {os.path.basename(src)}  ({size_mb:.1f} MB)')
    else:
        print(f'  MISSING: {src}')

print()
print(f'All files saved to: {DRIVE_OUTPUT}')
print(f'Embedding file saved as: {PCA_NPY_FILENAME}')
print(f'Update config.py: SBERT_PCA_NPY = DATA_PROCESSED / "{PCA_NPY_FILENAME}"')
```

**Output:**

```
Saved: /content/model_e.pkl
Saved: /content/pca_search_results.csv
Saved: /content/sbert_ablation.csv

Copying files to Google Drive...
  Copied: sbert_embeddings_raw.npy  (31.3 MB)
  Copied: sbert_embeddings_pca50.npy  (4.1 MB)
  Copied: pca_transformer.pkl  (0.1 MB)
  Copied: model_e.pkl  (0.3 MB)
  Copied: sbert_ablation.csv  (0.0 MB)
  Copied: pca_search_results.csv  (0.0 MB)
  Copied: 05_pca_variance.png  (0.1 MB)
  Copied: 05_three_way_comparison.png  (0.1 MB)

All files saved to: /content/drive/MyDrive/fyp_pprs/outputs
Embedding file saved as: sbert_embeddings_pca50.npy
Update config.py: SBERT_PCA_NPY = DATA_PROCESSED / "sbert_embeddings_pca50.npy"
```


## 12. Summary & Download Instructions


`In [15]`

```python
print('=' * 65)
print('NOTEBOOK 05 — MODEL E SBERT FUSION SUMMARY')
print('=' * 65)

print(f'\nSBERT ENCODING')
print(f'  Model              : {SBERT_MODEL}')
print(f'  Input dim          : 384')
print(f'  PCA selection      : empirical (best CV macro F1 across candidates)')
print(f'  PCA_COMPONENTS     : {PCA_COMPONENTS}  (variance={variance_retained:.1f}%)')
print(f'  Encoding device    : {DEVICE.upper()}')

print(f'\nPCA COMPONENT SEARCH RESULTS:')
print(f'  {"n":>6}  {"Variance":>10}  {"CV Macro F1":>12}')
print('  ' + '-' * 34)
for n in sorted(performance_results.keys()):
    marker = ' ← selected' if n == PCA_COMPONENTS else ''
    print(f'  {n:>6}  {variance_results[n]:>9.1f}%  {performance_results[n]:>12.4f}{marker}')

print(f'\nT5 FEATURE MATRIX')
print(f'  Structured (T4)    : {X_t4_train.shape[1]} features')
print(f'  SBERT PCA dims     : {PCA_COMPONENTS} features')
print(f'  Total T5           : {X_t5_train.shape[1]} features')

print(f'\nMODEL E RESULTS (5-fold CV + test set)')
print(f'  CV  Macro F1       : {scores_e["test_f1_macro"].mean():.4f} ± {scores_e["test_f1_macro"].std():.4f}')
print(f'  CV  Minority F1    : {scores_e["test_f1_minority"].mean():.4f}')
print(f'  CV  Accuracy       : {scores_e["test_accuracy"].mean():.4f} ± {scores_e["test_accuracy"].std():.4f}')
print(f'  Test Macro F1      : {test_macro_e:.4f}')
print(f'  Test Minority F1   : {test_minor_e:.4f}')
print(f'  Test Accuracy      : {test_accuracy_e:.4f}')
print(f'  Test AUC-ROC       : {test_auc_e:.4f}')

print(f'\nTHREE-WAY COMPARISON (test set):')
print(f'  {"Approach":<30} {"Macro F1":>10} {"Minority F1":>12} {"AUC":>8} {"Accuracy":>10}')
print('  ' + '-' * 76)
print(f'  {"Model D (structured only)":<30} {test_macro_d:>10.4f} {test_minor_d:>12.4f} {test_auc_d:>8.4f} {test_accuracy_d:>10.4f}')
print(f'  {"TF-IDF + LSA (50 dims)":<30} {test_macro_tfidf:>10.4f} {test_minor_tfidf:>12.4f} {test_auc_tfidf:>8.4f} {test_accuracy_tfidf:>10.4f}')
print(f'  {f"Model E (SBERT PCA{PCA_COMPONENTS})":<30} {test_macro_e:>10.4f} {test_minor_e:>12.4f} {test_auc_e:>8.4f} {test_accuracy_e:>10.4f}')
print(f'\n  SBERT gain over Model D    : Macro F1 {test_macro_e - test_macro_d:+.4f}')
print(f'  SBERT gain over TF-IDF     : Macro F1 {test_macro_e - test_macro_tfidf:+.4f}')

print(f'\nDESCRIPTION COVERAGE')
print(f'  With description   : {(~empty_mask_test).sum() + (~empty_mask_train).sum():,} ({coverage:.1f}%)')
print(f'  Without (→ Model D): {empty_mask_test.sum() + empty_mask_train.sum():,}')

print(f'\n{"="*65}')
print('DOWNLOAD FROM GOOGLE DRIVE')
print(f'{"="*65}')
print(f'Drive path: /content/drive/MyDrive/fyp_pprs/outputs')
print()
print(f'  sbert_embeddings_raw.npy    → data/processed/')
print(f'  {PCA_NPY_FILENAME:<35} → data/processed/')
print(f'  pca_transformer.pkl         → models/')
print(f'  model_e.pkl                 → models/')
print(f'  sbert_ablation.csv          → outputs/results/')
print(f'  pca_search_results.csv      → outputs/results/')
print(f'  05_pca_variance.png         → outputs/figures/')
print(f'  05_three_way_comparison.png → outputs/figures/')
print()
print(f'UPDATE config.py:')
print(f'  SBERT_PCA_NPY = DATA_PROCESSED / "{PCA_NPY_FILENAME}"')
print()
print('NEXT STEP: Notebook 06 — SHAP + LIME Explainability (run locally)')
print('  All 5 models must be in models/ before running notebook 06')
print('=' * 65)
```

**Output:**

```
=================================================================
NOTEBOOK 05 — MODEL E SBERT FUSION SUMMARY
=================================================================

SBERT ENCODING
  Model              : all-MiniLM-L6-v2
  Input dim          : 384
  PCA selection      : empirical (best CV macro F1 across candidates)
  PCA_COMPONENTS     : 50  (variance=51.1%)
  Encoding device    : CUDA

PCA COMPONENT SEARCH RESULTS:
       n    Variance   CV Macro F1
  ----------------------------------
      50       51.1%        0.6547 ← selected
     100       70.8%        0.6540
     150       83.2%        0.6501
     200       91.4%        0.6515
     250       96.5%        0.6492
     300       98.9%        0.6479

T5 FEATURE MATRIX
  Structured (T4)    : 53 features
  SBERT PCA dims     : 50 features
  Total T5           : 103 features

MODEL E RESULTS (5-fold CV + test set)
  CV  Macro F1       : 0.6545 ± 0.0038
  CV  Minority F1    : 0.5032
  CV  Accuracy       : 0.7209 ± 0.0035
  Test Macro F1      : 0.6485
  Test Minority F1   : 0.4936
  Test Accuracy      : 0.7167
  Test AUC-ROC       : 0.7218

THREE-WAY COMPARISON (test set):
  Approach                         Macro F1  Minority F1      AUC   Accuracy
  ----------------------------------------------------------------------------
  Model D (structured only)          0.6586       0.5197   0.7430     0.7152
  TF-IDF + LSA (50 dims)             0.6471       0.4959   0.7224     0.7118
  Model E (SBERT PCA50)              0.6485       0.4936   0.7218     0.7167

  SBERT gain over Model D    : Macro F1 -0.0102
  SBERT gain over TF-IDF     : Macro F1 +0.0014

DESCRIPTION COVERAGE
  With description   : 20,346 (99.8%)
  Without (→ Model D): 37

=================================================================
DOWNLOAD FROM GOOGLE DRIVE
=================================================================
Drive path: /content/drive/MyDrive/fyp_pprs/outputs

  sbert_embeddings_raw.npy    → data/processed/
  sbert_embeddings_pca50.npy          → data/processed/
  pca_transformer.pkl         → models/
  model_e.pkl                 → models/
  sbert_ablation.csv          → outputs/results/
  pca_search_results.csv      → outputs/results/
  05_pca_variance.png         → outputs/figures/
  05_three_way_comparison.png → outputs/figures/

UPDATE config.py:
  SBERT_PCA_NPY = DATA_PROCESSED / "sbert_embeddings_pca50.npy"

NEXT STEP: Notebook 06 — SHAP + LIME Explainability (run locally)
  All 5 models must be in models/ before running notebook 06
=================================================================
```

