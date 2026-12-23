# Notebook 02 — Data Preparation
## FYP: Adaptive Explainable Ensemble for Pre-Launch Steam Game Reception Prediction
### Heshan Ratnaweera | IIT Sri Lanka | W2082289 | 2026

**Purpose:** Transform the raw Steam dataset into a clean, fully-encoded feature matrix ready for modelling.
This is the only notebook that writes to `data/processed/`. All subsequent notebooks read from its output.

**Inputs:** `data/raw/Dataset-2.csv`, `outputs/tables/01_selected_categorical_features.json` (from notebook 01)
**Outputs:** `data/processed/games_features_t4.csv`
**Key results:** *(fill in after running — e.g. "20,383 games × 53 features, 0 nulls")*

> **Revision note (v2):** Fixed a contradiction with notebook 01's own decision matrix.
> `dlc_count` was previously kept as a 54th standalone raw feature; notebook 01's
> `DECISIONS` dict explicitly marks it **"derived only"** (r=0.005, p=0.477 — not
> significant on its own; only feeds `price_to_dlc_ratio`). This notebook now drops
> `dlc_count` after deriving the ratio, matching NB01 and producing the true
> **53**-feature T4 matrix. `TOP_10_GENRES`/`TOP_20_TAGS` are now loaded directly from
> notebook 01's exported `01_selected_categorical_features.json` instead of being
> retyped in `config.py`, so the two notebooks can't silently drift apart again.
> (`KEY_CATEGORIES` remains a notebook-02-owned feature-engineering decision — see
> Section 9 — since notebook 01 never selected a "key" subset, only printed frequencies.)

---
## Contents
1. Setup & Imports
2. Load & Filter Raw Dataset
3. Drop Unwanted Columns
4. Fix Sentinel Values & Cap Outliers
5. Derive Simple Features
6. Parse String Columns to Counts
7. One-Hot Encode Genres (Top 10)
8. One-Hot Encode Tags (Top 20)
9. One-Hot Encode Categories (Key 12)
10. Drop Raw Source Columns
11. Final Verification & Save
12. Feature Summary


## 1. Setup & Imports


`In [1]`

```python
import sys
import ast
import json
import warnings
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

warnings.filterwarnings('ignore')
pd.set_option('display.max_columns', 80)
pd.set_option('display.float_format', '{:.4f}'.format)

# ── Add project root to path so we can import src/config.py ───────────────────
# __file__ is not defined in Jupyter — use Path.cwd() instead
# Navigate from notebooks/ up to the project root
PROJECT_ROOT = Path.cwd().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    RAW_CSV, FEATURES_T4_CSV, FILTERED_CSV,
    MIN_REVIEW_COUNT, POSITIVE_THRESHOLD, TARGET_COL,
    COL_LABEL, COL_FILTER, COL_PRICE, COL_AGE, COL_DLC,
    COL_GENRES, COL_TAGS, COL_CATS, COL_MAC, COL_LINUX,
    COL_LANGS, COL_SCREENSHOTS, COL_MOVIES,
    COL_ACHIEVEMENTS, COL_WEBSITE, COL_DESC,
    DLC_CAP, AGE_SENTINEL, SCREENSHOT_CAP, MOVIE_CAP, LANG_COUNT_CAP,
    KEY_CATEGORIES,
    RANDOM_STATE
)

# ── Load top genres/tags from notebook 01's exported decision artifact ────────
# Previously these came from config.py, which meant NB01 and NB02 could silently
# drift apart (config.py is hand-edited, NB01's export is the actual decision
# record). Loading directly from the export closes that gap — same principle
# used for the correlation/decision CSVs.
TABLES_DIR = Path('../outputs/tables')
CAT_FEATURES_PATH = TABLES_DIR / '01_selected_categorical_features.json'
assert CAT_FEATURES_PATH.exists(), (
    f'{CAT_FEATURES_PATH} not found — run notebook 01 (Section 18 export) first.'
)
with open(CAT_FEATURES_PATH) as f:
    _cat_features = json.load(f)

TOP_10_GENRES = _cat_features['top_10_genres']
TOP_20_TAGS = _cat_features['top_20_tags']

assert len(TOP_10_GENRES) == 10, f'Expected 10 genres, got {len(TOP_10_GENRES)}'
assert len(TOP_20_TAGS) == 20, f'Expected 20 tags, got {len(TOP_20_TAGS)}'

# Ensure processed output directory exists
FEATURES_T4_CSV.parent.mkdir(parents=True, exist_ok=True)

print('Imports OK')
print(f'Project root      : {PROJECT_ROOT}')
print(f'Raw CSV            : {RAW_CSV}')
print(f'Output CSV         : {FEATURES_T4_CSV}')
print(f'Top genres (NB01)  : {len(TOP_10_GENRES)} loaded from {CAT_FEATURES_PATH.name}')
print(f'Top tags (NB01)    : {len(TOP_20_TAGS)} loaded from {CAT_FEATURES_PATH.name}')
```

**Output:**

```
Imports OK
Project root      : C:\Users\3214h\Documents\fyp-steam-reception
Raw CSV            : C:\Users\3214h\Documents\fyp-steam-reception\data\raw\Dataset-2.csv
Output CSV         : C:\Users\3214h\Documents\fyp-steam-reception\data\processed\games_features_t4.csv
Top genres (NB01)  : 10 loaded from 01_selected_categorical_features.json
Top tags (NB01)    : 20 loaded from 01_selected_categorical_features.json
```


## 2. Load & Filter Raw Dataset

Three steps in sequence:
1. Load the raw CSV
2. Remove rows where `num_reviews_total == -1` (sentinel for "no review data")
3. Keep only games with ≥100 reviews (ensures statistically reliable labels)

The ≥100 threshold is defined in the proposal. `num_reviews_total` is a filter gate only —
it is never used as a model feature (post-launch data).


`In [2]`

```python
# ── Load raw CSV ──────────────────────────────────────────────────────────────
assert RAW_CSV.exists(), f'Dataset not found at {RAW_CSV}. Download from Kaggle.'
df_raw = pd.read_csv(RAW_CSV, low_memory=False)
print(f'Raw dataset loaded : {len(df_raw):,} rows × {df_raw.shape[1]} columns')

# ── Step 1: Remove -1 sentinel rows ───────────────────────────────────────────
# num_reviews_total uses -1 to mean "no review data available for this game"
# These rows cannot be labelled reliably — remove them first
df_raw[COL_FILTER] = pd.to_numeric(df_raw[COL_FILTER], errors='coerce')
df = df_raw[df_raw[COL_FILTER] > 0].copy()
print(f'After -1 sentinel removal : {len(df):,} games')

# ── Step 2: Apply ≥100 review filter ──────────────────────────────────────────
# A game with 3 reviews at 100% positive is not comparable to one with 50,000 at 75%.
# The 100-review threshold ensures all labels are statistically meaningful.
df = df[df[COL_FILTER] >= MIN_REVIEW_COUNT].copy()
print(f'After ≥{MIN_REVIEW_COUNT} review filter : {len(df):,} games  ({len(df)/len(df_raw)*100:.1f}% of raw)')

# ── Step 3: Create binary label ────────────────────────────────────────────────
# pct_pos_total is stored as 0–100 integer (e.g. 86 means 86% positive)
# Normalise to 0.0–1.0 ratio, then apply the 75% threshold
df[COL_LABEL] = pd.to_numeric(df[COL_LABEL], errors='coerce')
df['positive_ratio'] = df[COL_LABEL] / 100.0
df[TARGET_COL] = (df['positive_ratio'] >= POSITIVE_THRESHOLD).astype(int)

# ── Confirm class balance ──────────────────────────────────────────────────────
counts = df[TARGET_COL].value_counts()
print(f'\nClass distribution:')
print(f'  Well Received   (label=1): {counts.get(1,0):>6,}  ({counts.get(1,0)/len(df)*100:.1f}%)')
print(f'  Not Well Received (label=0): {counts.get(0,0):>6,}  ({counts.get(0,0)/len(df)*100:.1f}%)')
print(f'\nExpected: ~14,631 / 71.8% and ~5,752 / 28.2%')
```

**Output:**

```
Raw dataset loaded : 89,618 rows × 47 columns
After -1 sentinel removal : 53,199 games
After ≥100 review filter : 20,383 games  (22.7% of raw)

Class distribution:
  Well Received   (label=1): 14,631  (71.8%)
  Not Well Received (label=0):  5,752  (28.2%)

Expected: ~14,631 / 71.8% and ~5,752 / 28.2%
```


## 3. Drop Unwanted Columns

31 columns are dropped based on decisions made in notebook 01:
- **Post-launch data** — would be data leakage as features
- **Metadata / URLs** — not structured features
- **Zero variance** — `windows` (100% of games support it)
- **Redundant text** — `detailed_description` and `about_the_game` duplicate `short_description`
- **Not significant** — `full_audio_languages` (r=0.008, p=0.277)

We keep only the 15 columns that will become features or are needed for label/filter.


`In [3]`

```python
# ── Columns to keep (confirmed in notebook 01 DECISIONS dict) ────────────────
# This is an explicit keep-list — safer than a drop-list because it prevents
# accidentally keeping new columns if the dataset is updated
KEEP_COLS = [
    TARGET_COL,         # reception_label (already created above)
    'positive_ratio',   # kept temporarily for verification; dropped at end
    COL_PRICE,          # price
    COL_AGE,            # required_age   (has -1 sentinel — fixed in step 4)
    COL_DLC,            # dlc_count      (NB01: "derived only", r=0.005 insignificant —
                         #                consumed by price_to_dlc_ratio, then DROPPED
                         #                in step 10; never a standalone feature)
    COL_GENRES,         # genres         (parsed to one-hot in step 7)
    COL_TAGS,           # tags           (parsed to one-hot in step 8)
    COL_CATS,           # categories     (parsed to one-hot in step 9)
    COL_MAC,            # mac            (feeds platform_coverage)
    COL_LINUX,          # linux          (feeds platform_coverage)
    COL_LANGS,          # supported_languages (parsed to count in step 6)
    COL_SCREENSHOTS,    # screenshots    (parsed to count in step 6)
    COL_MOVIES,         # movies         (parsed to count in step 6)
    COL_ACHIEVEMENTS,   # achievements   (converted to binary in step 5)
    COL_WEBSITE,        # website        (converted to binary in step 5)
    COL_DESC,           # short_description (kept for Model E in notebook 05)
]

# Confirm all expected columns exist before dropping
missing = [c for c in KEEP_COLS if c not in df.columns]
if missing:
    print(f'WARNING — columns not found in DataFrame: {missing}')
else:
    print('All expected columns present ✓')

df = df[KEEP_COLS].copy()

print(f'\nAfter column drop: {df.shape[1]} columns remaining')
print(f'Columns kept: {df.columns.tolist()}')
```

**Output:**

```
All expected columns present ✓

After column drop: 16 columns remaining
Columns kept: ['reception_label', 'positive_ratio', 'price', 'required_age', 'dlc_count', 'genres', 'tags', 'categories', 'mac', 'linux', 'supported_languages', 'screenshots', 'movies', 'achievements', 'website', 'short_description']
```


## 4. Fix Sentinel Values & Cap Outliers

**Sentinel fix:**
- `required_age` uses -1 to mean "no age restriction set" — replace with 0

**Outlier caps** (based on actual data distributions from notebook 01):
- `dlc_count`: max is 3,427 but 75th percentile is 1 — cap at 50 to prevent
  `price_to_dlc_ratio` from collapsing to near-zero on extreme cases
- `screenshot_count`: Steam's hard limit is 20 screenshots — max of 183 in data
  is a parsing artefact; cap at 20
- `movie_count`: max is 47, 75th percentile is 2 — cap at 10
- `supported_languages_count`: max is 103, 75th percentile is 9 — cap at 30

**No cap needed for:**
- `price`: tree models are robust to outliers; only 41 games above $60 (0.2%)
- `achievements`: converted to binary flag in step 5; raw value irrelevant


`In [4]`

```python
# ── Ensure numerical columns are the right dtype ──────────────────────────────
for col in [COL_PRICE, COL_AGE, COL_DLC, COL_ACHIEVEMENTS]:
    df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

# ── Fix required_age sentinel ──────────────────────────────────────────────────
# -1 means "age restriction not set by developer" — treat as 0 (unrestricted)
n_sentinel = (df[COL_AGE] == AGE_SENTINEL).sum()
df[COL_AGE] = df[COL_AGE].replace(AGE_SENTINEL, 0)
print(f'required_age: replaced {n_sentinel} sentinel (-1) values with 0')
print(f'  New range: {df[COL_AGE].min()} to {df[COL_AGE].max()}')

# ── Cap dlc_count ──────────────────────────────────────────────────────────────
n_above_dlc = (df[COL_DLC] > DLC_CAP).sum()
df[COL_DLC] = df[COL_DLC].clip(0, DLC_CAP)
print(f'\ndlc_count: capped {n_above_dlc} games above {DLC_CAP} → new max = {df[COL_DLC].max()}')

# ── Verify price (no cap — just confirm range is sensible) ─────────────────────
print(f'\nprice: min={df[COL_PRICE].min()}, max={df[COL_PRICE].max():.2f}, '
      f'median={df[COL_PRICE].median():.2f}')
print(f'  Games above $60: {(df[COL_PRICE] > 60).sum()} (no cap applied — tree models robust)')

print('\nOutlier/sentinel fixes applied ✓')
```

**Output:**

```
required_age: replaced 1 sentinel (-1) values with 0
  New range: 0 to 18

dlc_count: capped 62 games above 50 → new max = 50

price: min=0.0, max=89.99, median=7.99
  Games above $60: 41 (no cap applied — tree models robust)

Outlier/sentinel fixes applied ✓
```


## 5. Derive Simple Features

Six derived features are created here:

| Feature | Formula | Rationale |
|---|---|---|
| `is_free` | `price == 0 → 1` | Free games have lower reception (65.5% vs 73.4%) |
| `price_to_dlc_ratio` | `price / (dlc_count + 1)` | Separates monetisation strategies |
| `platform_coverage` | `(mac + linux) / 2` | Strongest individual signal (r=0.107) |
| `has_achievements` | `achievements > 0 → 1` | 64.7% vs 74.4% well-received; raw count not significant |
| `has_website` | `website not empty → 1` | Marketing investment proxy |
| `genre_concentration` | `genres_assigned / 10` | How focused/unfocused the genre mix is |

`windows` is NOT included in `platform_coverage` — 100% of games support Windows (zero variance).


`In [5]`

```python
# ── is_free ────────────────────────────────────────────────────────────────────
# A game is free-to-play if its listed price is exactly $0.00
# This column does not exist in the raw CSV — derived from price
df['is_free'] = (df[COL_PRICE] == 0.0).astype(int)
n_free = df['is_free'].sum()
print(f'is_free: {n_free:,} games ({n_free/len(df)*100:.1f}%)')

# ── price_to_dlc_ratio ─────────────────────────────────────────────────────────
# +1 in denominator prevents division by zero when dlc_count = 0
# Captures the relationship between base game price and DLC monetisation depth
df['price_to_dlc_ratio'] = df[COL_PRICE] / (df[COL_DLC] + 1)
print(f'\nprice_to_dlc_ratio: mean={df["price_to_dlc_ratio"].mean():.2f}, '
      f'median={df["price_to_dlc_ratio"].median():.2f}, '
      f'max={df["price_to_dlc_ratio"].max():.2f}')

# ── platform_coverage ──────────────────────────────────────────────────────────
# windows is excluded — 100% of games support it, adding zero information
# mac and linux each correlate positively with reception (r≈0.097 and 0.094)
df[COL_MAC]   = df[COL_MAC].map(lambda x: 1 if str(x).strip().lower() in ('true','1','yes') else 0)
df[COL_LINUX] = df[COL_LINUX].map(lambda x: 1 if str(x).strip().lower() in ('true','1','yes') else 0)
df['platform_coverage'] = (df[COL_MAC] + df[COL_LINUX]) / 2
print(f'\nplatform_coverage distribution:')
print(df['platform_coverage'].value_counts().sort_index())

# ── has_achievements ───────────────────────────────────────────────────────────
# Raw achievement count is not significant (r=-0.006, p=0.430)
# Binary version IS significant (r=0.095, p<0.001)
# 0 achievements → 64.7% well-received vs >0 achievements → 74.4% well-received
df['has_achievements'] = (df[COL_ACHIEVEMENTS] > 0).astype(int)
n_has = df['has_achievements'].sum()
print(f'\nhas_achievements: {n_has:,} games have achievements ({n_has/len(df)*100:.1f}%)')

# ── has_website ────────────────────────────────────────────────────────────────
# Binary flag: does the game have a dedicated website?
# r=-0.021 (games with websites are slightly less well-received — larger studios, higher expectations)
df['has_website'] = df[COL_WEBSITE].apply(
    lambda x: 0 if (pd.isna(x) or str(x).strip() == '') else 1
)
n_web = df['has_website'].sum()
print(f'has_website: {n_web:,} games have a website ({n_web/len(df)*100:.1f}%)')

# ── genre_concentration ────────────────────────────────────────────────────────
# Measures how spread across genres a game is
# genres_assigned / 10 (normalised by our top-10 ceiling → 0.0 to 1.0+)
# Will be computed properly in step 7 after parsing genres
# Placeholder created here; overwritten in step 7
df['genre_concentration'] = 0.0
print(f'\ngenre_concentration: placeholder created (will be set in step 7)')

print('\nAll simple derived features created ✓')
```

**Output:**

```
is_free: 4,268 games (20.9%)

price_to_dlc_ratio: mean=7.07, median=4.99, max=89.99

platform_coverage distribution:
platform_coverage
0.0000    13793
0.5000     3135
1.0000     3455
Name: count, dtype: int64

has_achievements: 14,952 games have achievements (73.4%)
has_website: 13,036 games have a website (64.0%)

genre_concentration: placeholder created (will be set in step 7)

All simple derived features created ✓
```


## 6. Parse String Columns to Counts

Three columns contain string-encoded lists that we parse to integer counts:

- `supported_languages` → `supported_languages_count` (capped at 30)
- `screenshots` → `screenshot_count` (capped at 20 — Steam's hard limit)
- `movies` → `movie_count` (capped at 10)

These use `safe_list_len()` which handles the string-encoded list format safely.


`In [6]`

```python
def safe_list_len(val):
    """
    Safely parse a string-encoded list and return its length.
    Handles both list format ['a','b'] and dict format {'a':1,'b':2}.
    Returns 0 for null, empty, or unparseable values.
    """
    if pd.isna(val) or str(val).strip() in ('', '[]', '{}'):
        return 0
    try:
        result = ast.literal_eval(str(val))
        if isinstance(result, (list, dict)):
            return len(result)
        return 0
    except Exception:
        return 0


def count_languages(val):
    """
    Parse the supported_languages column.
    Handles both list format and comma-separated string format.
    """
    if pd.isna(val) or str(val).strip() in ('', '[]'):
        return 0
    try:
        result = ast.literal_eval(str(val))
        return len(result) if isinstance(result, list) else 1
    except Exception:
        # Fallback: count comma-separated items
        return len([x for x in str(val).split(',') if x.strip()])


# ── supported_languages_count ──────────────────────────────────────────────────
df['supported_languages_count'] = df[COL_LANGS].apply(count_languages)
n_before_cap = (df['supported_languages_count'] > LANG_COUNT_CAP).sum()
df['supported_languages_count'] = df['supported_languages_count'].clip(0, LANG_COUNT_CAP)
print(f'supported_languages_count:')
print(f'  median={df["supported_languages_count"].median():.0f}, '
      f'max={df["supported_languages_count"].max()}, '
      f'capped {n_before_cap} games above {LANG_COUNT_CAP}')

# ── screenshot_count ───────────────────────────────────────────────────────────
# Steam's hard limit is 20 screenshots per store page
# Values above 20 are parsing artefacts from the dataset collection process
df['screenshot_count'] = df[COL_SCREENSHOTS].apply(safe_list_len)
n_before_cap = (df['screenshot_count'] > SCREENSHOT_CAP).sum()
df['screenshot_count'] = df['screenshot_count'].clip(0, SCREENSHOT_CAP)
print(f'\nscreenshot_count:')
print(f'  median={df["screenshot_count"].median():.0f}, '
      f'max={df["screenshot_count"].max()}, '
      f'capped {n_before_cap} games above {SCREENSHOT_CAP}')

# ── movie_count ────────────────────────────────────────────────────────────────
df['movie_count'] = df[COL_MOVIES].apply(safe_list_len)
n_before_cap = (df['movie_count'] > MOVIE_CAP).sum()
df['movie_count'] = df['movie_count'].clip(0, MOVIE_CAP)
print(f'\nmovie_count:')
print(f'  median={df["movie_count"].median():.0f}, '
      f'max={df["movie_count"].max()}, '
      f'capped {n_before_cap} games above {MOVIE_CAP}')

print('\nAll count features parsed ✓')
```

**Output:**

```
supported_languages_count:
  median=4, max=30, capped 242 games above 30

screenshot_count:
  median=9, max=20, capped 1203 games above 20

movie_count:
  median=1, max=10, capped 80 games above 10

All count features parsed ✓
```


## 7. One-Hot Encode Genres (Top 10)

Genres are stored as string-encoded Python lists: `"['Action', 'RPG']"`

We create 10 binary columns — one per genre from `TOP_10_GENRES` in `config.py`.
We also compute `genre_concentration` here since we need the parsed genre lists.

**Column naming:** `genre_Indie`, `genre_Action`, etc. (spaces → underscores)


`In [7]`

```python
def parse_list_col(series_val):
    """
    Parse a single string-encoded list value into a Python list.
    Used for genres and categories (stored as ['Action', 'RPG'] format).
    """
    if pd.isna(series_val) or str(series_val).strip() in ('', '[]', '{}'):
        return []
    try:
        result = ast.literal_eval(str(series_val))
        if isinstance(result, list):
            return [str(x).strip() for x in result]
        elif isinstance(result, str):
            return [result.strip()]
        return []
    except Exception:
        items = [x.strip().strip("'\")") for x in str(series_val).split(',') if x.strip()]
        return items


# ── Parse genres column ────────────────────────────────────────────────────────
df['_genres_parsed'] = df[COL_GENRES].apply(parse_list_col)

# ── genre_concentration ────────────────────────────────────────────────────────
# Normalise genre count by 10 (our one-hot ceiling) → 0.0 to 1.0+
# A game with 10 genres gets 1.0, a game with 1 genre gets 0.1
# Clip at 1.0 since 11 genres would otherwise exceed the scale
df['genre_concentration'] = (df['_genres_parsed'].apply(len) / 10).clip(0, 1.0)
print(f'genre_concentration: mean={df["genre_concentration"].mean():.3f}, '
      f'median={df["genre_concentration"].median():.3f}')

# ── Create one-hot columns for top 10 genres ──────────────────────────────────
print(f'\nCreating {len(TOP_10_GENRES)} genre one-hot columns:')
genre_cols_created = []
for genre in TOP_10_GENRES:
    col_name = f'genre_{genre.replace(" ", "_").replace("-", "_")}'
    df[col_name] = df['_genres_parsed'].apply(lambda lst: 1 if genre in lst else 0)
    coverage = df[col_name].sum()
    rate = df.loc[df[col_name] == 1, TARGET_COL].mean()
    print(f'  {col_name:<35} n={coverage:>6,}  well_received={rate:.3f}')
    genre_cols_created.append(col_name)

print(f'\nGenre encoding complete: {len(genre_cols_created)} columns created ✓')
```

**Output:**

```
genre_concentration: mean=0.294, median=0.300

Creating 10 genre one-hot columns:
  genre_Indie                         n=13,600  well_received=0.748
  genre_Adventure                     n= 8,896  well_received=0.734
  genre_Action                        n= 8,392  well_received=0.686
  genre_Casual                        n= 6,771  well_received=0.759
  genre_Simulation                    n= 5,340  well_received=0.659
  genre_RPG                           n= 5,076  well_received=0.671
  genre_Strategy                      n= 4,515  well_received=0.652
  genre_Free_To_Play                  n= 3,127  well_received=0.643
  genre_Early_Access                  n= 1,653  well_received=0.619
  genre_Massively_Multiplayer         n=   898  well_received=0.362

Genre encoding complete: 10 columns created ✓
```


## 8. One-Hot Encode Tags (Top 20)

Tags are stored differently from genres — as **dicts with vote counts**:
`"{'Singleplayer': 11869, 'Indie': 10091, ...}"`

We extract only the tag names (keys) and discard the vote counts.
Then create 20 binary columns using `TOP_20_TAGS` from `config.py`.

Note: 2,639 games (12.9%) have no tags at all — documented as a limitation.


`In [8]`

```python
def parse_tags_col(val):
    """
    Parse the tags column (stored as a dict with vote counts) into a list of tag names.
    Input:  "{'FPS': 90857, 'Shooter': 65397}"
    Output: ['FPS', 'Shooter']
    """
    if pd.isna(val) or str(val).strip() in ('', '[]', '{}'):
        return []
    try:
        result = ast.literal_eval(str(val))
        if isinstance(result, dict):
            # Extract only the key names — vote counts are discarded
            return list(result.keys())
        elif isinstance(result, list):
            return [str(x).strip() for x in result]
        return []
    except Exception:
        return []


# ── Parse tags column ──────────────────────────────────────────────────────────
df['_tags_parsed'] = df[COL_TAGS].apply(parse_tags_col)

n_no_tags = (df['_tags_parsed'].apply(len) == 0).sum()
print(f'Games with no tags: {n_no_tags:,} ({n_no_tags/len(df)*100:.1f}%)')
print(f'  → These games will have 0 for all tag one-hot columns (documented limitation)')

# ── Create one-hot columns for top 20 tags ────────────────────────────────────
print(f'\nCreating {len(TOP_20_TAGS)} tag one-hot columns:')
tag_cols_created = []
for tag in TOP_20_TAGS:
    col_name = f'tag_{tag.replace(" ", "_").replace("-", "_")}'
    df[col_name] = df['_tags_parsed'].apply(lambda lst: 1 if tag in lst else 0)
    coverage = df[col_name].sum()
    rate = df.loc[df[col_name] == 1, TARGET_COL].mean()
    print(f'  {col_name:<35} n={coverage:>6,}  well_received={rate:.3f}')
    tag_cols_created.append(col_name)

print(f'\nTag encoding complete: {len(tag_cols_created)} columns created ✓')
```

**Output:**

```
Games with no tags: 2,639 (12.9%)
  → These games will have 0 for all tag one-hot columns (documented limitation)

Creating 20 tag one-hot columns:
  tag_Singleplayer                    n=11,869  well_received=0.750
  tag_Indie                           n=10,091  well_received=0.729
  tag_Adventure                       n= 8,598  well_received=0.733
  tag_Action                          n= 8,158  well_received=0.687
  tag_Casual                          n= 6,327  well_received=0.765
  tag_2D                              n= 5,302  well_received=0.831
  tag_Simulation                      n= 4,891  well_received=0.661
  tag_RPG                             n= 4,733  well_received=0.678
  tag_Atmospheric                     n= 4,651  well_received=0.759
  tag_Story_Rich                      n= 4,507  well_received=0.806
  tag_Strategy                        n= 4,493  well_received=0.657
  tag_Multiplayer                     n= 4,320  well_received=0.631
  tag_Puzzle                          n= 3,270  well_received=0.824
  tag_Exploration                     n= 3,147  well_received=0.729
  tag_First_Person                    n= 3,138  well_received=0.669
  tag_Anime                           n= 3,015  well_received=0.799
  tag_Funny                           n= 2,832  well_received=0.824
  tag_3D                              n= 2,817  well_received=0.701
  tag_Cute                            n= 2,803  well_received=0.864
  tag_Fantasy                         n= 2,799  well_received=0.742

Tag encoding complete: 20 columns created ✓
```


## 9. One-Hot Encode Categories (Key 12)

Categories are pre-launch developer-declared features (e.g. Single-player, Steam Cloud).
We encode 12 key categories, defined in `config.py` as `KEY_CATEGORIES`.

**Note on provenance:** unlike `TOP_10_GENRES`/`TOP_20_TAGS`, this selection is a
notebook-02-owned feature-engineering decision, not something notebook 01 chose —
NB01's Section 10 (Category Analysis) only printed frequency/reception-rate tables
for all categories, it did not pick a "key" subset. The 12 below were selected from
that printed analysis for being either high-coverage or high-discrimination:

Most discriminative:
- `In-App Purchases`: only 43.2% well-received (28pp below baseline)
- `Full controller support`: 78.2% well-received
- `Steam Cloud`: 78.9% well-received


`In [9]`

```python
# ── Parse categories column ───────────────────────────────────────────────────
df['_cats_parsed'] = df[COL_CATS].apply(parse_list_col)

# ── Create one-hot columns for key categories ──────────────────────────────────
print(f'Creating {len(KEY_CATEGORIES)} category one-hot columns:')
cat_cols_created = []
for cat in KEY_CATEGORIES:
    # Build a safe column name — replace spaces, hyphens, slashes with underscores
    col_name = f'cat_{cat.replace(" ", "_").replace("-", "_").replace("/", "_")}'
    df[col_name] = df['_cats_parsed'].apply(lambda lst: 1 if cat in lst else 0)
    coverage = df[col_name].sum()
    rate = df.loc[df[col_name] == 1, TARGET_COL].mean()
    print(f'  {col_name:<40} n={coverage:>6,}  well_received={rate:.3f}')
    cat_cols_created.append(col_name)

print(f'\nCategory encoding complete: {len(cat_cols_created)} columns created ✓')
```

**Output:**

```
Creating 12 category one-hot columns:
  cat_Single_player                        n=19,181  well_received=0.735
  cat_Multi_player                         n= 5,677  well_received=0.617
  cat_Co_op                                n= 3,292  well_received=0.631
  cat_Steam_Achievements                   n=13,701  well_received=0.747
  cat_Steam_Cloud                          n= 9,335  well_received=0.789
  cat_Full_controller_support              n= 6,387  well_received=0.782
  cat_Partial_Controller_Support           n= 3,147  well_received=0.710
  cat_Online_Co_op                         n= 2,320  well_received=0.598
  cat_Online_PvP                           n= 2,789  well_received=0.566
  cat_In_App_Purchases                     n= 1,359  well_received=0.432
  cat_Steam_Workshop                       n= 1,209  well_received=0.797
  cat_Remote_Play_Together                 n= 1,846  well_received=0.782

Category encoding complete: 12 columns created ✓
```


## 10. Drop Raw Source Columns

The raw columns that were parsed into features above are no longer needed.
`short_description` is kept — it will be used in notebook 05 for SBERT encoding.
`positive_ratio` is dropped — it was used only to create the label.


`In [10]`

```python
# ── Columns that have been encoded and are no longer needed ───────────────────
COLS_TO_DROP = [
    COL_GENRES,       # genres      → encoded to genre_* columns + genre_concentration
    COL_TAGS,         # tags        → encoded to tag_* columns
    COL_CATS,         # categories  → encoded to cat_* columns
    COL_MAC,          # mac         → consumed by platform_coverage
    COL_LINUX,        # linux       → consumed by platform_coverage
    COL_LANGS,        # supported_languages → supported_languages_count
    COL_SCREENSHOTS,  # screenshots → screenshot_count
    COL_MOVIES,       # movies      → movie_count
    COL_ACHIEVEMENTS, # achievements → has_achievements
    COL_WEBSITE,      # website     → has_website
    COL_DLC,          # dlc_count   → consumed by price_to_dlc_ratio only.
                       #               NB01 decision: "derived only" (r=0.005,
                       #               p=0.477 — not significant standalone).
                       #               Dropped here so it is NOT a raw T4 feature.
    # Temporary parsed list columns
    '_genres_parsed',
    '_tags_parsed',
    '_cats_parsed',
    # Ratio used only for label creation
    'positive_ratio',
]

# Drop only if they exist (safety check)
cols_present = [c for c in COLS_TO_DROP if c in df.columns]
df.drop(columns=cols_present, inplace=True)

print(f'Dropped {len(cols_present)} raw source columns')
print(f'Remaining columns ({df.shape[1]} total):')
for col in df.columns:
    print(f'  {col}')
```

**Output:**

```
Dropped 15 raw source columns
Remaining columns (55 total):
  reception_label
  price
  required_age
  short_description
  is_free
  price_to_dlc_ratio
  platform_coverage
  has_achievements
  has_website
  genre_concentration
  supported_languages_count
  screenshot_count
  movie_count
  genre_Indie
  genre_Adventure
  genre_Action
  genre_Casual
  genre_Simulation
  genre_RPG
  genre_Strategy
  genre_Free_To_Play
  genre_Early_Access
  genre_Massively_Multiplayer
  tag_Singleplayer
  tag_Indie
  tag_Adventure
  tag_Action
  tag_Casual
  tag_2D
  tag_Simulation
  tag_RPG
  tag_Atmospheric
  tag_Story_Rich
  tag_Strategy
  tag_Multiplayer
  tag_Puzzle
  tag_Exploration
  tag_First_Person
  tag_Anime
  tag_Funny
  tag_3D
  tag_Cute
  tag_Fantasy
  cat_Single_player
  cat_Multi_player
  cat_Co_op
  cat_Steam_Achievements
  cat_Steam_Cloud
  cat_Full_controller_support
  cat_Partial_Controller_Support
  cat_Online_Co_op
  cat_Online_PvP
  cat_In_App_Purchases
  cat_Steam_Workshop
  cat_Remote_Play_Together
```


## 11. Final Verification & Save

Before saving, we run four assertion checks:
1. Zero null values in any column
2. Correct row count (20,383)
3. Class balance matches notebook 01 (71.8%)
4. All expected feature columns are present

If all pass, the file is saved to `data/processed/games_features_t4.csv`.


`In [11]`

```python
# ── Build the expected complete column list ────────────────────────────────────
# This is what the saved CSV must contain
EXPECTED_STRUCTURED_COLS = (
    # Label
    [TARGET_COL]
    # Raw numerical features (dlc_count intentionally excluded — see notebook 01:
    # "derived only", r=0.005 insignificant standalone; only feeds price_to_dlc_ratio)
    + [COL_PRICE, COL_AGE]
    # Simple derived features
    + ['is_free', 'price_to_dlc_ratio', 'platform_coverage',
       'has_achievements', 'has_website', 'genre_concentration']
    # Parsed count features
    + ['supported_languages_count', 'screenshot_count', 'movie_count']
    # Genre one-hot
    + [f'genre_{g.replace(" ","_").replace("-","_")}' for g in TOP_10_GENRES]
    # Tag one-hot
    + [f'tag_{t.replace(" ","_").replace("-","_")}' for t in TOP_20_TAGS]
    # Category one-hot
    + [f'cat_{c.replace(" ","_").replace("-","_").replace("/","_")}' for c in KEY_CATEGORIES]
)

# short_description is also present but handled separately (not a numeric feature)

# ── CHECK 0: dlc_count is NOT a standalone column (NB01 consistency guard) ────
if COL_DLC in df.columns:
    print(f'✗ CHECK 0 FAILED: {COL_DLC} is still present as a raw column — '
          f'this contradicts notebook 01\'s "derived only" decision')
else:
    print(f'✓ CHECK 0 PASSED: {COL_DLC} correctly absent as a standalone feature '
          f'(matches notebook 01 decision)')

# ── CHECK 1: No null values ────────────────────────────────────────────────────
null_counts = df[EXPECTED_STRUCTURED_COLS].isnull().sum()
total_nulls = null_counts.sum()
if total_nulls == 0:
    print('✓ CHECK 1 PASSED: Zero null values in all feature columns')
else:
    print(f'✗ CHECK 1 FAILED: {total_nulls} nulls found')
    print(null_counts[null_counts > 0])

# ── CHECK 2: Row count ─────────────────────────────────────────────────────────
if len(df) == 20383:
    print(f'✓ CHECK 2 PASSED: Row count = {len(df):,}')
else:
    print(f'✗ CHECK 2 FAILED: Expected 20,383 rows, got {len(df):,}')

# ── CHECK 3: Class balance ─────────────────────────────────────────────────────
actual_pos_rate = df[TARGET_COL].mean()
if abs(actual_pos_rate - 0.718) < 0.002:
    print(f'✓ CHECK 3 PASSED: Positive class rate = {actual_pos_rate:.3f} (expected 0.718)')
else:
    print(f'✗ CHECK 3 FAILED: Positive class rate = {actual_pos_rate:.3f}, expected ~0.718')

# ── CHECK 4: All expected columns present ─────────────────────────────────────
missing_cols = [c for c in EXPECTED_STRUCTURED_COLS if c not in df.columns]
if not missing_cols:
    print(f'✓ CHECK 4 PASSED: All {len(EXPECTED_STRUCTURED_COLS)} expected feature columns present')
else:
    print(f'✗ CHECK 4 FAILED: Missing columns: {missing_cols}')

# ── Save ───────────────────────────────────────────────────────────────────────
print()
if total_nulls == 0 and len(df) == 20383 and not missing_cols and COL_DLC not in df.columns:
    df.to_csv(FEATURES_T4_CSV, index=False)
    print(f'✓ Saved: {FEATURES_T4_CSV}')
    print(f'  Shape : {df.shape[0]:,} rows × {df.shape[1]} columns')

    # Also save the filtered intermediate file
    df.to_csv(FILTERED_CSV, index=False)
    print(f'✓ Also saved: {FILTERED_CSV}')
else:
    print('✗ NOT SAVED — fix the failing checks above first')
```

**Output:**

```
✓ CHECK 0 PASSED: dlc_count correctly absent as a standalone feature (matches notebook 01 decision)
✓ CHECK 1 PASSED: Zero null values in all feature columns
✓ CHECK 2 PASSED: Row count = 20,383
✓ CHECK 3 PASSED: Positive class rate = 0.718 (expected 0.718)
✓ CHECK 4 PASSED: All 54 expected feature columns present

✓ Saved: C:\Users\3214h\Documents\fyp-steam-reception\data\processed\games_features_t4.csv
  Shape : 20,383 rows × 55 columns
✓ Also saved: C:\Users\3214h\Documents\fyp-steam-reception\data\processed\games_filtered.csv
```


## 12. Feature Summary


`In [12]`

```python
# ── Print a comprehensive summary of the final feature matrix ─────────────────
print('=' * 65)
print('NOTEBOOK 02 — DATA PREPARATION SUMMARY')
print('=' * 65)
print(f'\nOUTPUT FILE: {FEATURES_T4_CSV}')
print(f'Shape      : {df.shape[0]:,} rows × {df.shape[1]} columns')
print(f'File size  : {FEATURES_T4_CSV.stat().st_size / 1e6:.1f} MB')

print(f'\nCLASS DISTRIBUTION:')
counts = df[TARGET_COL].value_counts()
print(f'  Well Received   (1): {counts.get(1,0):>6,}  ({counts.get(1,0)/len(df)*100:.1f}%)')
print(f'  Not Received    (0): {counts.get(0,0):>6,}  ({counts.get(0,0)/len(df)*100:.1f}%)')

print(f'\nFEATURE GROUPS:')
# dlc_count intentionally excluded — NB01 decision: "derived only", r=0.005
# insignificant standalone; only feeds price_to_dlc_ratio (see Section 10).
raw_num  = [COL_PRICE, COL_AGE]
derived  = ['is_free','price_to_dlc_ratio','platform_coverage',
            'has_achievements','has_website','genre_concentration',
            'supported_languages_count','screenshot_count','movie_count']
genre_oh = [c for c in df.columns if c.startswith('genre_') and c != 'genre_concentration']
tag_oh   = [c for c in df.columns if c.startswith('tag_')]
cat_oh   = [c for c in df.columns if c.startswith('cat_')]
nlp_col  = [COL_DESC]

print(f'  Raw numerical       : {len(raw_num):>3}  {raw_num}')
print(f'  Derived features    : {len(derived):>3}  {derived}')
print(f'  Genre one-hot       : {len(genre_oh):>3}  {genre_oh}')
print(f'  Tag one-hot         : {len(tag_oh):>3}  {tag_oh}')
print(f'  Category one-hot    : {len(cat_oh):>3}  {cat_oh}')
print(f'  NLP source (kept)   : {len(nlp_col):>3}  {nlp_col}')
print(f'  Label column        :   1  [{TARGET_COL}]')

total_features = len(raw_num) + len(derived) + len(genre_oh) + len(tag_oh) + len(cat_oh)
print(f'\nTOTAL STRUCTURED FEATURES (excl. label + desc): {total_features}')
assert total_features == 53, (
    f'Expected 53 structured features (T4 baseline, dlc_count derived-only per '
    f'notebook 01), got {total_features} — check COLS_TO_DROP / EXPECTED_STRUCTURED_COLS'
)
print(f'  These form Tier 3/4 input to Models C and D')
print(f'  Models A and B use subsets defined in config.py TIER_FEATURES')
print(f'  Model E adds 50 SBERT PCA dims → built in notebook 05')

print(f'\nNEXT STEP: Notebook 03 — Base Model Benchmark')
print(f'  Load {FEATURES_T4_CSV.name}')
print(f'  Benchmark LR / RF / XGBoost / CatBoost on T4 features')
print(f'  Establish baseline F1 and choose best classifier for Models A–D')
print('=' * 65)
```

**Output:**

```
=================================================================
NOTEBOOK 02 — DATA PREPARATION SUMMARY
=================================================================

OUTPUT FILE: C:\Users\3214h\Documents\fyp-steam-reception\data\processed\games_features_t4.csv
Shape      : 20,383 rows × 55 columns
File size  : 6.9 MB

CLASS DISTRIBUTION:
  Well Received   (1): 14,631  (71.8%)
  Not Received    (0):  5,752  (28.2%)

FEATURE GROUPS:
  Raw numerical       :   2  ['price', 'required_age']
  Derived features    :   9  ['is_free', 'price_to_dlc_ratio', 'platform_coverage', 'has_achievements', 'has_website', 'genre_concentration', 'supported_languages_count', 'screenshot_count', 'movie_count']
  Genre one-hot       :  10  ['genre_Indie', 'genre_Adventure', 'genre_Action', 'genre_Casual', 'genre_Simulation', 'genre_RPG', 'genre_Strategy', 'genre_Free_To_Play', 'genre_Early_Access', 'genre_Massively_Multiplayer']
  Tag one-hot         :  20  ['tag_Singleplayer', 'tag_Indie', 'tag_Adventure', 'tag_Action', 'tag_Casual', 'tag_2D', 'tag_Simulation', 'tag_RPG', 'tag_Atmospheric', 'tag_Story_Rich', 'tag_Strategy', 'tag_Multiplayer', 'tag_Puzzle', 'tag_Exploration', 'tag_First_Person', 'tag_Anime', 'tag_Funny', 'tag_3D', 'tag_Cute', 'tag_Fantasy']
  Category one-hot    :  12  ['cat_Single_player', 'cat_Multi_player', 'cat_Co_op', 'cat_Steam_Achievements', 'cat_Steam_Cloud', 'cat_Full_controller_support', 'cat_Partial_Controller_Support', 'cat_Online_Co_op', 'cat_Online_PvP', 'cat_In_App_Purchases', 'cat_Steam_Workshop', 'cat_Remote_Play_Together']
  NLP source (kept)   :   1  ['short_description']
  Label column        :   1  [reception_label]

TOTAL STRUCTURED FEATURES (excl. label + desc): 53
  These form Tier 3/4 input to Models C and D
  Models A and B use subsets defined in config.py TIER_FEATURES
  Model E adds 50 SBERT PCA dims → built in notebook 05

NEXT STEP: Notebook 03 — Base Model Benchmark
  Load games_features_t4.csv
  Benchmark LR / RF / XGBoost / CatBoost on T4 features
  Establish baseline F1 and choose best classifier for Models A–D
=================================================================
```


`In [13]`

```python
# ── Quick distribution check on key features ──────────────────────────────────
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
fig.suptitle('Key Feature Distributions in games_features_t4.csv', fontsize=13)

features_to_plot = [
    (COL_PRICE,              'Price ($)'),
    ('price_to_dlc_ratio',   'Price/DLC Ratio'),
    ('platform_coverage',    'Platform Coverage'),
    ('supported_languages_count', 'Languages'),
    ('screenshot_count',     'Screenshots'),
    ('movie_count',          'Trailers'),
    ('genre_concentration',  'Genre Concentration'),
    ('has_achievements',     'Has Achievements'),
]

for ax, (col, label) in zip(axes.flat, features_to_plot):
    if df[col].nunique() <= 4:
        df[col].value_counts().sort_index().plot(kind='bar', ax=ax, color='#3b82f6')
    else:
        ax.hist(df[col], bins=30, color='#3b82f6', edgecolor='white', linewidth=0.3)
    ax.set_title(label, fontsize=10)
    ax.set_xlabel('')

plt.tight_layout()
plt.savefig(PROJECT_ROOT / 'outputs' / 'figures' / '02_feature_distributions.png',
            dpi=150, bbox_inches='tight')
plt.show()
print('Saved: 02_feature_distributions.png')
```

**Output:**

![cell 26 output](data:image/png;base64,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AAAAAAAAAADEBIIaAAAAAAAAAAAgJhDUAAAAAAAAAAAAMYGgBgAAAAAAAAAAiAkENQAAAAAAAAAAQEwgqAH8B88884y999576X7sjh49arfccott3rw5yW3PP/982PsMGTLEvvrqq3TfNwCIB4cOHbJrr73W/vzzz8zelZg3d+5cu+222zJ7NwAgRTfddJMtXLjwpI/SsWPH7M0337Sbb77ZunXrxlEHAADIQIkZ+WRAtJk9e7a98cYb7v/ZsmWzkiVLWpMmTaxdu3Yp3u+bb76xChUq2A033JCu+zd06FD766+/rFSpUklu+/bbb+2ee+5Jsv28885znUq//PKL5cyZM133DwCiyRNPPGHLli1z/8+VK5edeeaZ1rlzZ6tcuXKy9zly5Ih9+OGHdtddd7l6PdJ69eplvXv3turVq7t9USdYQkKC5cmTx9XtdevWtZYtW1qOHDmC7qey3bt3t4svvjjZxz58+LB9/PHH9t1339m+ffusXLlydtlll9mFF16Y7H28fZACBQpYxYoVXYdcsWLF0vS6vv76a/voo4/stdde829bu3atTZo0yYYPH56mxwKASFKdu2PHDvf/fPny2VlnneXqOf3OlwkTJlj79u2tdu3aqX5M/ea/++67rWbNmv5tL730kvut/vDDD1vhwoWj6k3cu3evjRs3zhYtWuTOczoGV155ZYrnQwBA+jt+/Lhdd9111qdPH2vYsCGHHDgJZGogS1u1apWNHz/eNWzatGnjOnjU4aMTTEr69etnN954Y7rumzqrnn76adfRFhpQUTDjp59+sieffNK2bt0adLs6x3w+n+tsAoCsFqhWIFh1+iWXXGK//fabCybMmTMn2fvkzp3bPvjgA9e5nx7nmLffftvKli3rrit4UqhQIRc4VwA9MTHR7r33XqtSpYotWbIk6L4qq/snR5kl55xzjgvknH766XbRRRe5uv++++5z56jkePugY1SnTh2bPHmyVatWzf7+++80vbY1a9a4+wZq1KiRf6AAAGQW1U2qD1XP1atXz7788kvXmZ9SnXoi+l2t80vob/KrrrrKBUwUMIgW8+bNc0EMZZXrdTdo0MAFvq+++mp76623Mnv3AMCyelBDv8c1GAjAySFTA1meRsxq6hGPRlr17dvXBQw0AkudTep4mjFjhhv1O2DAAJs/f74b7RU4WksdTO+++65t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K6+8Yu+++6717dvXduzYYQcPHkxSRkGFK664wjp06GBz5sxxAQcFQZYvX54pZQAAAABElwSfIgepNHjwYHv55ZetVatW/m158+a1YcOG+a+rYdKmTRv75Zdf7IILLrC5c+das2bNXPAje/bsES1zInv27LFChQrZ7t27rWDBgpZW3UcetJWbUz48VUol2MjuudP82ACQmU62foxXnDcAIP3qSFHTIyEhwf1ff0ePHm1dunQJKuO1NT777DP/tho1aljt2rXtrbfeyvAy0XZObTjogMWruQPzZPYuAIgg2hyZe1zo0wIQz3VkYlof+KyzznIZGsl57rnnXCDi559/thIlStgff/xh5513nrtPt27dIloGAAAAQOzwAhopUfbEY489FrRN2ROTJ0/OlDIAAAAAYnxNjX379tnHH3/sRjNt2rQpye3KpOjYsaMLREjFihXt8ssvD5qmKlJlAAAAAMSPvXv3uovXBvDo+ubNmzO8TDiHDh1yI8gCLwAAAACiOKihH/jvvfeePfPMM1auXDl7/PHH/bcdOXLEfvvtN6tevXrQfc4++2yXdRHJMuHQwAAAAABilzczbuh0s4mJiXb8+PEMLxPOkCFDXEq8dylTpsx/fLUAAAAA0j2ooVTsdevWuXTsr7/+2saPH2+PPPKITZ8+3Z/FoQZA4cKFg+5XpEgRNw9WJMuEQwMDAKKTAtV33nmntWzZ0u677z7bvn170O3Hjh2z1157za2lpAVbtYhs6JJPkSoDAIhe+fPnt9y5c9u2bduCtut68eLFM7xMOP3793dtEu+yYcOGk3zVAAAAANItqKEFu/Xj39O2bVu3zoW3sF6ePP9b2O3ff/8Nup/Sur3bIlUmHBoYABB9Zs2aZTVr1rSjR4/aHXfcYeXLl7fOnTsHlbntttvsySeftA4dOliLFi1cAERB8/QoAwCIXtmyZbM6derY3Llzg7ZrQFXdunUzvEw4uXLlcosWBl4AAAAAZJw0LxQeKm/evLZjxw73f410Kl26tK1duzaojK5rgfFIlkmugaELACA6HD582G644Qa7+eab7dVXX/Vv1zbP77//bm+99ZbL+mvevLl/6o9evXq5oETRokUjVgYAEP0UAFfwe9q0aa4+15p633//vc2ePTtTygAAAACI4UyN9evXB11ftWqVLVq0yC688EL/ttatW7uFxDUi18u2mDJlitse6TIAgOg2c+ZM27Rpk91+++1B2/PlyxdURll4TZs29W9r3769C4hotGwkywAAMtc333xjxYoVcxfp2bOn+//dd9/tL6Nsu6eeesquv/56V69r2kIFrRs1apQpZQAAAADEcKbGddddZ5UqVXLTiGg+9OHDh7vU7B49evjLDBw40E1T1apVKzf1h9bdKFCggN11110RLwMAiG6//PKLm5bjwIED1qVLFzf3+Lnnnus6r7wOLa3VVKJECZdV4VFWhbL2dFsky4Q6dOiQu3j27NmTDkcBAOCpV6+erVy5MskBUV0dSOcJ/e7XWntqA4STkWUAAAAAxGimhka6XnrppS5D48iRI/bGG2+41OzAdS5OP/10W7x4sTVu3Ng1WK688kpbsGBB0KLfkSoDAIhuCmbofKGpPXT+6Natm82fP99q1aplu3btcmWUSRFuvSRt022RLBNqyJAhVqhQIf+lTJkyJ/2aAQDJy5Ejhz9TI/ASuG6fJyEh4YRBhowsAwAAACAGMzWyZ89unTp1cpeUaKTsgAEDMqQMACB6FSlSxAU2XnrpJRfUEE0PVbx4cZeBd8stt9gpp5ziX5vJc+zYMRf00G0SqTKh+vfvb3379g3K1CCwAQAAAAAAECeZGgAApIUyMiQwUKCRsMqK8AIQmtJw69at9tdff/nL/PTTT+bz+dxtkSwTKleuXG56rMALAAAAAAAAohdBDQBAus6dXq1aNRsxYoR/26effmrbtm2zJk2auOuXXXaZlS5d2p544gl3XUEITQt19tlnW+3atSNaBgAAAAAAAFlo+ikAANIiW7ZsNmHCBGvfvr1NmjTJZWmsXr3aXn75ZRfw8BaH1VRUV111lU2fPt2/NoaCH5rjPJJlAAAAAAAAENsIagAA0lXVqlVtxYoV9ssvv7g1LipVqmT58uULKqMAx7p162zJkiWWmJho55xzjlvHKT3KAAAAAAAAIHYR1AAAZEjGxrnnnptimRw5cpxwmqhIlQEAAAAAAEBsYk0NAAAAAAAAAAAQEwhqAAAAAAAAAACAmEBQAwAAAAAAAAAAxASCGgAAAAAAAAAAICYQ1AAAAAAAAAAAADGBoAYAAAAAAAAAAIgJBDUAAAAAAAAAAEBMIKgBAAAAAAAAAABiAkENAAAAAAAAAAAQEwhqAAAAAAAAAACAmEBQAwAAAAAAAAAAxASCGgAAAAAAAAAAICYQ1AAAAAAAAAAAADEhMbN3AAAAAAAAAIiEiRMn2rp16+z666+3okWLBt22Zs0a++qrrywxMdEuvfRSK126dJL7R6oMACD9kKkBAAAAAACAmKdAw0033WR33323bd68Oei2sWPHWrVq1Wzq1Kk2btw4q1Spkn3++efpUgYAkL4IagAAAAAAACCmbdu2zbp27WpPPfVUktt27txpPXv2tEGDBrlMjunTp1v37t3t5ptvtiNHjkS0DAAg/RHUAAAAAAAAQMzy+Xx244032q233mp16tRJcruCDwcOHHABCE+vXr1s06ZNNnfu3IiWAQCkP4IaAAAAAAAAiFkvvPCC7du3zx544IGwty9fvtxKlChhhQsX9m+rWLGiZc+e3d0WyTKhDh06ZHv27Am6AABODkENAAAAAAAAxKSFCxfa008/baNHj7Zs2cJ3c+3duzcoECEJCQlWqFAhd1sky4QaMmSIu927lClT5qReLwDALJGDAAAAAAAAgFikRcFr1qzp1riQDRs2uL9jxoyxSy65xC677DLLmzdv2KCDtuk2iVSZUP3797e+ffv6rytTg8AGAJwcghoAAAAAAACISW3btrW//vrL1q5d665v3brV/dW27du3u/9XqlTJ/v77b9u/f78/+LB+/Xq3uLemj4pkmVC5cuVyFwBA5BDUAAAAAAAAQEy67777kkxH9cEHH1i/fv3s7LPPdttatGjh/n700Ud20003uf+/9957biqpJk2aRLQMACD9EdQAAAAAAABA3CpVqpQNHjzYevfubUuWLLGDBw/aW2+9ZSNHjvRnXESqDAAg/RHUAACkq44dO9qxY8eCtnXt2tVatWoVtO3DDz+0GTNmWGJiorVv3z7J7ZEsAwAAACA+lShRwu68804rVqxYkoyOevXqubaCFuz+/vvv7fzzz0+XMgCA9EVQAwCQrj7++GN74IEH7LzzzvNvq1y5cpKGwdtvv20PPvigG+109dVX26BBg+yee+6JeBkAAAAA8UuLcL/00kthb2vYsKG7pCRSZQAA6YegBgAg3ekHvzf/bCgt6PfCCy/YhAkT7IorrnDbChYs6AIht9xyi/t/pMoAAGLD77//bpMmTXKLvZYuXdo6dOhgZ5xxRlCZnTt32ujRo23dunVucdYbbrghydQfkSoDAAAAIHpk+6933LVrl40bN87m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QkaUAQCkD4IaAIB0t2rVKrvvvvvslVdeSXLb5s2b7eGHH7Zhw4bZs88+a0OHDrVHHnnE7r77btu/f39EywAAAACIL0eOHLEXX3zRzjjjDKtataoVLFjQLrroIluxYkVQud9//91lcZ9++ulWokQJu/jii23Tpk3pUgYAkL4IagAA0tXhw4ft2muvtcGDB9tZZ52V5Pbp06e7vx06dPBvu/7662337t1uKqlIlgEAAAAQX7Zt22b//POP/fjjj7Z161Z3vUCBAnbVVVf5yyiTu127di7wsXPnTtu+fbsdO3bMtVMiXQYAkP4IagAA0tUDDzxgZcuWta5du4a9/Y8//rCSJUta3rx5/dvKlCljOXLkcLdFskwopabv2bMn6AIAAAAgdpQuXdoGDRrk2gKiTI0rrrjCtQGOHz/uts2ePdtWrlzppqvNnTu3C3o8/vjj9u2339ovv/wS0TIAgPRHUAMAkG6mTZtm48ePtzfeeCPZMgcOHHCNgVDa5k0bFakyoYYMGWKFChXyXxQEAQAAABB7lKGxevVq+/LLL910VH369LFs2f7X7bVgwQIrXry4VahQwV++QYMG/tsiWQYAkP4SM+A5AABZlNa0UGq21rrwGhry5JNP2uWXX25dunSx/PnzJ1lgz+fzuWmjNMpKIlUmVP/+/a1v377+68rUILABAAAAxGbbY8qUKW6tvfr169v999/vv03tkKJFiwaVV0a3BjZ5bZRIlQmXHR64eDnZ4QBw8sjUAACkm3vvvdc6depkVapUcZczzzzTbS9XrpyVKlXK/b969er2999/uzlpAxff09y01apVi2iZULly5XIBj8ALAAAAgNgzbNgw27Bhg1vnQtkUjRs39gcTlLGh9TDCLTKePXv2iJYJRXY4AEQeQQ0AQLrp2LGjS/v2Ltdcc43brkBH06ZN3f9btmzp1sF48803/fd77bXX7LTTTvOnckeqDAAAAID4VrhwYRs8eLD9+eef9tNPP7ltp59+ultEXJncnr1797ppatVeiGSZcNnhyh73Lgq8AABODtNPAQAyvdGhQMTNN99sc+fOtYMHD9r3339vn3zyiUvljmQZAAAAAPFFmdmhWRJbtmxxf/Ply+f+XnTRRW7ap/nz57upqWTGjBku86JRo0YRLRMuO1wXAEDkENQAAGQYTT81dOhQK126dND2a6+91jUKvvrqK0tMTLTRo0dbyZIl06UMACA2aBTsb7/9ZgkJCVapUiX3N5SmHdSI1/LlyyeZ4zzSZQAA0WnEiBG2YsUKa9++vfvt/+uvv7rsiEsuucTOPfdcV6ZmzZrWpk0bu+WWW9w0VRoAdffdd1v37t39GRaRKgMAiMKghuYO/OWXX9wchRUrVvTPjx5q+fLltm7dOlemQoUK6VoGABAbNLetpqEKRwuK33TTTSneP1JlAADRbc6cOdatWzc7fPiwFStWzHLmzGkffvihlS1b1t1+/Phx69mzp7377rt21lln2apVq+yee+6xJ554wv8YkSoDAIhuCjC89957bu2KjRs3uuDC7bffbj169AgKiH/wwQduMfHevXu7AVAKRDz44INBjxWpMgCAKApqfPbZZ+5HfoECBdxiqj/88INdfvnlNmbMGNfQ8BZH0lzpX375pdWoUcPNX9i5c2cbPny4/2QSqTIAAAAA4svKlStdG0OjbAcOHOi2/fzzz7Zp0yZ/UOP11193QQ5tr1KlipsGpEmTJlarVi278sorI1oGABDdNPVU165d3SUlmorqueeec5f0LgMAiKKFwhVomD17ti1YsMBmzZrlUvqmTp1qo0aN8pd56aWX3MiqpUuX2tdff+0aBoqYv//++xEvAwAAACC+PPnkk24aqIceesi/7bzzzvPPXS5vv/22XX311S4QIfXq1bOmTZu67ZEuAwAAACCGgxqan7BUqVJBU3wUKlTIdu3a5d+m+cs7duzobpNzzjnHmjdv7gISkS4DAAAAIL5o8FTr1q3t0KFDLltba11ofY3ABWGXLVvmsikCXXDBBbZ48eKIlglH+6VFYgMvAAAAAKI0qCF79+61SZMm2dixY61Dhw5WpkwZN3+gt96G1sDQdFGBNLJKGReRLBMODQwAAAAgdil4oUW7//rrL6tcubJrZ6hNoAyKtWvX+tsjyiAPXdBb1//555+IlglHc7ZrYJd3UXsIAAAAQBQHNXbu3GnvvPOOjRgxwk1Fdemll7r1NWTfvn1uxNMpp5ySpGHgZXNEqkw4NDAAAACA2KW18zQ3utbyU1tDGRPK1NA2LQQrOXLkcH8PHjwYdN8DBw741/mLVJlwtNbH7t27/RftHwAAAIAoXShcNB2UMjVk3bp1VqdOHcudO7dbxM/78b9///6g+yhIkStXLvf/SJVJroHRt29f/3WlgjNyCgAAAIgdWgy8Zs2abl0Nb0HWLl26uN/5yuTQdQ12UjZHIF33pq6NVJlw1B5JqU0CAAAAIMoyNQKdeeaZLlNDo6gkb968VqJEiSSjlXS9XLlyES0TjhoXyhoJvAAAAACIHVpHLzTQsHHjRitWrJjL5BC1QaZMmeK/XVneyu7Qdk+kygAAAACI4aDG9u3bg67rR/+vv/5qp512mn9by5YtbeLEiXb8+HH/OhdqKGh7pMsAAAAAiC8PPPCA/f7773bHHXfYF198YS+++KK99NJL1q9fP38ZZYkvWbLEbr31VtdG6NSpk1sj45577ol4GQAAAAAxHNRQQOHee++10aNH25tvvulGMGnUlKZ9CmwYaBG/a665xkaNGmVt2rRxI6oCp4WKVBkAAAAA8UUDpn788Uc3gOqZZ56xRYsW2fjx461Pnz7+MtWqVbP58+fb4cOHXcCjSJEi9v333wcNtopUGQAAAAAxvKbGt99+6wIMs2bNcgvrtW3b1mVTFCpUyF9Gc9/+9NNP9tprr9mMGTPsggsucEEQpYtHugwAALEm+0lN/AgAWWddDbUDUnLOOee4tklGlAEAAAAQo0ENLQjes2dPdzlRI+TZZ5/NkDIAAMSSMkUS7InJh23Ntv9Nr5iccsWz2YB2OTNsvwAAAAAAAOIuqAEAAE6eAhorN/tOUCrloAcAAAAAAEBWxCQYAAAAAAAAAAAgJhDUAAAAAAAAAAAAMYGgBgAAAAAAAAAAiAkENQAAAAAAAAAAQEwgqAEAAAAAAAAAAGICQQ0AAAAAAAAAABATCGoAAAAAAAAAAICYQFADAAAAAAAAAADEBIIaAAAAAAAAAAAgJhDUAAAAAAAAAAAAMYGgBgAAAAAAAAAAiAmJmb0DAID4980339jixYutQIECdskll1jZsmWTlFm+fLnNnDnTEhMTrWXLlla+fPl0KwMAAAAAAIDYRKbGScrOEQSAZO3atcvq1q1rjz/+uK1bt86mTZtmVatWtddeey2o3MiRI61WrVq2cOFCmzNnjlWvXt0mT56cLmUAAAAAAAAQu8jUOElliiTYE5MP25ptx1MsV654NhvQLufJPh0AxJSEhAQbNWqUVatWzb9NAY4BAwZYr1693O3bt2+3O++805599lnr06ePK/PAAw9Yjx49XKZFzpw5I1YGAAAAAAAAsY2gRgQooLFys+8EpVIOegQiSAIgXhQqVMhdAuXKlcsFGBTQkOnTp9uRI0fshhtu8Je55ZZb7Omnn3bTVjVr1ixiZQAAAAAAABDbCGpkgSAJAGS2jz/+2H799VdbvXq1/fTTTzZ27Fj/bStXrrQSJUpYwYIF/du0DobWxNBtCkZEqkyoQ4cOuYtnz5496XQEAAAAAAAAEAmsCAEASHfKoDhw4IBbY2Pnzp22Y8cO/2379u1Lks2hLA4FJ3RbJMuEGjJkiD+bRJcyZcpE7DUDAAAAAAAg8ghqAADS3bXXXusCCJMmTbKHHnrIbrrpJvv777/dbfny5QubIbF37153WyTLhOrfv7/t3r3bf9mwYcNJv1YAAAAAAACkH4IaAIAMpWmgNOWTpoSSypUruwBHYDbFmjVrXHaHbotkmVBa30OZHIEXAAAAAAAARC+CGgCAdPPbb7/Z/v37g7Z9/vnnbp0LL9DQsmVLy549e9A6G2+//bYVLVrUGjduHNEyAAAAAAAAiG0sFA4ASDdr1661q666yurWrWslS5Z0i4XPnDnTnn/+eStVqpQrc+qpp9pzzz1nd911ly1cuNAOHjxoH330kY0ePdpy584d0TIAAAAAAACIbWRqAADSTfPmzW3OnDnWpEkTt67FFVdcYX/++afdcccdQeV69+5t3333nZ111llWo0YNW7JkiV1zzTXpUgYAAAAAAACxi0wNAEC6KlasmN1www0nLFezZk13yYgyAAAAAAAAiE1kagAAAAAAAAAAgJhAUAMAAAAAAAAx68svv7Trr7/ereWnKW8nT56cpIzW3HvsscesXr161qhRI7fO37Fjx9KlDAAgfTH9FAAAAAAAAGLSO++8Y2PHjrWbbrrJ+vTpYwsWLLCOHTvas88+a7fffru/nKbEXbRokb388ssuMNGrVy9bv369ux7pMgCA9EVQAwAAAAAAADGpU6dOLqDhUbbG6tWr7bXXXvMHNZYtW2bjx4+3OXPmWJMmTdy2Q4cOuQDFgw8+aCVKlIhYGQBA+mP6KQAAAAAAAMSkXLlyJdmWmJhox48f91+fPXu25c+f300X5WnVqpWbNuqbb76JaBkAQPojUwMAAAAAAABx4a+//rKRI0fabbfd5t+2YcMGl0WRLdv/je0tVKiQ5cmTx90WyTKhlMmhi2fPnj0RfsUAkPWQqQEAAAAAAICYt3v3bmvTpo1VrlzZHnnkEf/2o0ePWs6cOcNmeRw5ciSiZUINGTLEBT68S5kyZSxaZKdXEECMSnP1dfjwYfv555/dwkt79+5NtpzmL1RaXnKR6kiWAQAAABB/tPBryZIl7ZZbbkly2/Tp061x48Z25plnWrNmzey7775LtzIAgOinPqoWLVpY9uzZXd0eOC1V0aJFbceOHUHlFaBQEKRYsWIRLROqf//+7nbvEk39W2WKJNgTkw9b95EHU7yoDADEbFDjueees/Lly7sFmJTGd9ppp9mwYcOSVOadO3e2c8891x544AEXHb/zzjvTpUxWRjQdAAAA8ezPP/907QBN87Fz586g2+bNm2dt27a11q1b24wZM+z88893AYmVK1dGvAwAIHYCGsqWmDlzphUuXDjo9lq1atnWrVttzZo1/m3ff/+9+Xw+d1sky4RScKVgwYJBl2iyZttxW7nZl+JFZQAgZtfUSEhIsCVLlrjItLz//vvWpUsXq1evntWsWdNtGzp0qIuIL1261AVAFi1a5G6vX7++dezYMaJlsjIvmp7SiaVc8Ww2oF3StMhwTvRYaX08AAAA4L9Sdrh+8z/99NOuzRFuKg8FH+6//353/ZlnnnFBieeff95GjBgR0TIAgOi2b98+a9mypVu3IlxAQ1TXq29p4MCB9u6777qBtI899phdcMEFdt5550W0DAAgyjI17rnnHn9AQzp16mQ5cuRwU1F5VKlfc801rpIXjXZq3ry5vfPOOxEvk9WdKJqelkg6kXkAAABECwUZqlSpYtddd13Y27/99lu79NJLg7aprfDNN99EvAwAILoNHz7cZd5t377dGjVqZGeffbb/4lHf1aRJk+ynn35y00TpsmvXLvvwww8jXgYAEGWZGqEWLlzoRlFpaihRhPrXX3+1nj17BpVTFoc30ilSZcJRVF4Xz549e07m5QEAAADIYJ999pnrMFKGeHJTjOh3vqalCqTrmzZtimiZcGhzAEB00RTpmnrqRM455xxbsWKFrV271hITE+30009PtzIAgCgNaqgR0LVrV2vatKk1adLEn/KngESRIkWCyiq7w5sHN1JlwlH6uNL+AAAAAMSezZs3280332zjx4+3QoUKhS2jectFHUmBdP3YsWMRLRMObQ4AiC5exkRqlS1bNsPKAACiYPopz/79+61NmzaWLVu2oBS7nDn/t97CgQMHkpT3botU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OmcG1peaM9kLCnv1pYLkXvA41mmwh45DaGNDx8U7DhpEoeyVwM+EAmT6DRZPnwlYTM5xrs+u1sRRm0gjBpWNp++tRo8HZgAg851//vnuXBJ4adeuXVAZdY6fdtppmbaPCO/yyy93c/Brnnqt26c2lDKi9F3TyOPAkbpAPLU51A4IpfaBXps36CMWaRCAZvYIfH80EFKZ3PHw/qj/J1w/YWZR++Haa6910zApyzSUjvnGjRtdezXwPt5v8Gjx5JNP2pAhQ9z5O1x/Yuj7ob5bnTNCMzii7TOjLHVvSnbv/VCQw1sLRH/1XYnId+OklxqPIzt27PCdfvrpvrZt2/qmTZvmu//++305cuTwzZs3zxfP+vTp48uZM6fv7bff9s2fP99/Wb16tb/Mhg0bfEWLFvVdd9117tjcdtttvrx58/qWLVvmi1eLFy/WN879DXTzzTe7z8kHH3zge++999xx6du3ry+e/PHHH77ChQv7+vfv75s1a5bv+eef9+XOnds3cuRIf5kFCxb4cuXK5V67PhNXXHGFr2TJkr6tW7f64sXy5ct9efLkcZ/7L774wvfhhx/6qlSp4mvQoIHv6NGjrszx48d9TZo08dWoUcM3ceJE39ChQ91xGTZsWGbvPjLIM88848uXL5/vjTfe8H388ce+ypUr+1q1ahXXx3/lypWu7rv44ouDzhu6HD582F9O51GVe/fdd33jxo1zdecNN9zgi2ft2rVzl9C6RJ+RW2+91dWXnTt39p1yyim+tWvX+uJJr169fNWqVfNNmDDB99lnn/kuuugi933Yt2+fv8yVV17pq1Chgm/8+PHunFKgQAHf448/7osnN910k69EiRLu9ekcet999/kSEhJ806dP95eZOXOmLzEx0ffwww/7pk6d6rv00kt9Z511lm/v3r2Zuu8AACA6xUObY8SIEb4OHTr43n//fde+1m8k9bm9/PLLvmj2119/uXbOqFGjXB+R2jW6vmXLFn8Z9RXot93TTz/t+/TTT3316tXznXfeeUFto2jo59F+q59HfYBe+837/an3pFmzZq7t9uWXX/oGDx7s+v2iqb9L+6h979atW1AbdOHChUHlLr/8ctd3o++KvjN6HfoORYuXXnrJfZaeeuqpoNehdqNHr/Gee+5xnydd1Oem16Fy0aJJkya+J5980jdjxgzXpunatav7TqsN5FHfsvoXb7zxRtcW1utSG/C333476edP0D8nHxqJH5oPWpEyLVqkKae0wGO8jB5MjuZC9xaADqSUIc397NEaE08//bT7qyj6Pffc4+bIjld6nRqBrLTtwOm4NH2KRqspc0URa42I0jQT8ZYirOwDpcEpA0GjjTXPpTI4AmnNjZdeesmN6lPkvn///m6UQrwdB40A0BzTmmpN9YHWFglcKFMjbDX9zLfffuu263OjeaeRdaieGDdunJsbUllMWmA+cL7beKORFoMGDQp7m+pGbyEwZSRooWhNu6O6Uwsoa/7PeM5+7Nevn/ur82UgrVelqV204J5Gcqmc0nPjiRa305y2yuQULZat3wqBi1pqPtUXXnjBjfrS9ExaeFDTVMUTfdbfeustN9Jdc6Qr5VqjyOrVqxdUTlOPvPbaa25KNmX2Pfjgg4zORdTSmkkadfruu++6KfUQ/ZRlowVfVRdregvEhscff9xlbTzyyCNJzhtAPLQ51I744IMP3IwI5cqVc1MHRftnXcddv9lC6fe8+tMCX5umatTvP01jrf6R0AWSM5PWL5k5c2aS7frd6o3+V/2j62vXrnXT4alfQ9ll0UJ9cVp/IpSmTFeGqUffEbW9NL2+viPK7FA/TbRQX7P600Ipk8RbCFyzoejzpKxLzSikNbLUltb7Ek2LhL/66qs2b948l62ufkFl/noLhXuUnag+s1WrVrnv/X333eem0DxZBDUAAAAAAMkiqBF7CGrEJoIaAACkDkENAAAAAAAAAAAQE+JrvhwAAAAAAAAAABC3EjN7BwAAAAAAmevgwYNunvOvv/7arZemdXKKFy/u5gXXPNSspRG96wC+//77tmTJEjePe86cOd0ad1rHSmv/xdu6f1mB1p3Smo5akwkAAITHLxwAAAAAyMIUxNCC9bfeeqvrJC9YsKCdeuqptmPHDhs0aJDrYNVim4guo0aNcguHDh8+3P79918rVaqUWxBV62lcddVVdtFFF9n+/fszezeRRlp0dfHixRw3AABSQKYGAAAAAGRhDz74oJUrV87mz59vRYoUCbrt8OHDbvHim2++2VavXm0JCQmZtp/4P8rK6NOnjwtodO3aNUlGxtq1a61t27b2yiuv2AMPPMChixJ///237du3L8UyClABAICUsVA4AAAAAGRhVapUsdGjR7uppsLRVFSFCxe2P//8k2moosSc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)

```
<Figure size 1600x800 with 8 Axes>
```

```
Saved: 02_feature_distributions.png
```

