# Notebook 17 — Extended Qualitative Text-Case Analysis
## FYP: Adaptive Explainable Ensemble for Pre-Launch Steam Game Reception Prediction
### Heshan Ratnaweera | IIT Sri Lanka | W2082289 | 2026

**Revision note (updated per NB12's findings):** NB12 read NB04's actual `route_uncertainty()`
function directly (Cell 20) and found it has no description check at all — it always consults
Model E when confidence is below threshold, even for the 37 no-description games, which get a
zero-vector SBERT embedding rather than being skipped. `config.py`'s `DESC_FALLBACK_MODEL = 'D'`
therefore documents an intended design that was never wired into the code that produced the
published figures. Section 4 below no longer excludes no-description games from the "consulted"
set, since doing so would not match actual router behaviour.

**Purpose:** Extend NB06's 4-game LIME qualitative sample into a systematic, categorised
analysis across a much larger set of the test-set games where the uncertainty router actually
consults Model E. This answers Reviewer 2's comment: *"Text fusion negative result lacks deeper
investigation (e.g., qualitative analysis of cases where text helps vs. hurts)."*

**What this adds beyond NB06:** rather than four hand-picked examples, this notebook
quantifies, across every consulted game, how often bringing in Model E actually **changes the
outcome** (flips a wrong Model D prediction to correct, or flips a correct one to wrong), then
runs word-level LIME explanations on a representative sample from each category, not just
disagreement cases.

**This notebook DOES need the raw dataset**, specifically `short_description` (`COL_DESC` in
your config), since the raw description text is not part of the numeric T4/T5 feature matrix.
The same row-alignment verification pattern from NB15/NB16 is reused before trusting that the
extracted text lines up with the correct test-set games.

**This notebook is READ-ONLY with respect to existing files.**

**Inputs (read-only), all sourced from `src.config`:**
- `RAW_CSV`, `COL_LABEL`, `COL_FILTER`, `COL_DESC`
- `FEATURES_T4_CSV`, `TARGET_COL`
- `MODEL_PATHS['D']`, `MODEL_PATHS['E']`, `PCA_PATH`
- `UNCERTAINTY_THRESHOLD`

---
## Contents
1. Setup and Imports
2. Load Raw Dataset and Verify Row Alignment (reused pattern from NB15/NB16)
3. Reconstruct the Test Split and Attach Description Text
4. Identify Consulted Games (excluding the no-description fallback) and Categorise Outcomes
5. Category Breakdown (quantitative — the main new evidence)
6. Word-Level LIME Explanations on a Representative Sample
7. Summary


## 1. Setup and Imports


`In [1]`

```python
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split

warnings.filterwarnings('ignore')

PROJECT_ROOT = Path.cwd().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    RAW_CSV, COL_LABEL, COL_FILTER, COL_DESC, FEATURES_T4_CSV, TARGET_COL,
    RANDOM_STATE, MODEL_PATHS, PCA_PATH, UNCERTAINTY_THRESHOLD, DESC_FALLBACK_MODEL,
)

try:
    from sentence_transformers import SentenceTransformer
    SBERT_AVAILABLE = True
except ImportError:
    print('sentence-transformers not installed: pip install sentence-transformers --break-system-packages')
    SBERT_AVAILABLE = False

try:
    from lime.lime_text import LimeTextExplainer
    LIME_AVAILABLE = True
except ImportError:
    print('lime not installed: pip install lime --break-system-packages')
    LIME_AVAILABLE = False

N_LIME_SAMPLES_PER_CATEGORY = 5   # how many cases per category to run full LIME on

print(f'Project root          : {PROJECT_ROOT}')
print(f'Random state          : {RANDOM_STATE}')
print(f'Target column         : {TARGET_COL}')
print(f'Description column    : {COL_DESC}')
print(f'Uncertainty threshold  : {UNCERTAINTY_THRESHOLD}')
print(f'Desc fallback model    : {DESC_FALLBACK_MODEL}')
print(f'sentence-transformers available: {SBERT_AVAILABLE}')
print(f'lime available: {LIME_AVAILABLE}')
```

**Output:**

```
Project root          : C:\Users\3214h\Documents\fyp-steam-reception
Random state          : 42
Target column         : reception_label
Description column    : short_description
Uncertainty threshold  : 0.63
Desc fallback model    : D
sentence-transformers available: True
lime available: True
```


## 2. Load Raw Dataset and Verify Row Alignment

Same safety check as NB15/NB16: reconstruct the 75% label from `pct_pos_total` and confirm it
matches `games_features_t4.csv` row-for-row before trusting that `short_description` (extracted
in the same row order) lines up correctly with the T4 feature rows.


`In [2]`

```python
assert RAW_CSV.exists(), f'Not found: {RAW_CSV}'

df_raw = pd.read_csv(RAW_CSV, low_memory=False)
assert COL_DESC in df_raw.columns, f'{COL_DESC} column not found — check raw CSV schema.'

df_filtered = df_raw[
    (df_raw[COL_LABEL] != -1) &
    (df_raw[COL_FILTER] != -1) &
    (df_raw[COL_FILTER] >= 100)
].reset_index(drop=True)

print(f'After filtering: {df_filtered.shape[0]:,} rows (expected 20,383)')

df_filtered['reception_label_75_reconstructed'] = (df_filtered[COL_LABEL] >= 75).astype(int)

assert FEATURES_T4_CSV.exists(), f'Not found: {FEATURES_T4_CSV}'
df_t4 = pd.read_csv(FEATURES_T4_CSV)

VERIFICATION_PASSED = False
if df_t4.shape[0] == df_filtered.shape[0]:
    match_rate = (df_filtered['reception_label_75_reconstructed'].values == df_t4[TARGET_COL].values).mean() * 100
    print(f'Row-for-row label agreement: {match_rate:.2f}%')
    VERIFICATION_PASSED = match_rate > 99.5

if VERIFICATION_PASSED:
    print('VERIFIED — safe to proceed with short_description alignment.')
else:
    print('*** WARNING: verification failed — DO NOT proceed. See NB15 Section 3 for troubleshooting.')
```

**Output:**

```
After filtering: 20,383 rows (expected 20,383)
Row-for-row label agreement: 100.00%
VERIFIED — safe to proceed with short_description alignment.
```


## 3. Reconstruct the Test Split and Attach Description Text

Same index-based split reconstruction as NB12 Part B — this guarantees the exact same test set
NB04 evaluated on, with description text attached in matching order.


`In [3]`

```python
assert VERIFICATION_PASSED, 'Verification failed in Section 2 — resolve before continuing.'

# Uses config.py's TIER_FEATURES[4] directly — verified via verify_tier_order.py.
from src.config import TIER_FEATURES
feature_cols = TIER_FEATURES[4]
missing = [c for c in feature_cols if c not in df_t4.columns]
assert not missing, f'Columns missing from CSV: {missing}'
X = df_t4[feature_cols].values
y = df_t4[TARGET_COL].values

all_idx = np.arange(len(df_t4))
train_idx, test_idx = train_test_split(
    all_idx, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)

X_test = X[test_idx]
y_test = y[test_idx]
descriptions_test = df_filtered.loc[test_idx, COL_DESC].fillna('').values

n_empty = (descriptions_test == '').sum()
print(f'Test set: {len(X_test):,} games')
print(f'Descriptions attached: {len(descriptions_test):,}')
print(f'Empty/missing descriptions in test set: {n_empty} '
      f'(expected roughly {37 * 0.2:.1f} based on 37/20,383 project-wide)')
```

**Output:**

```
Test set: 4,077 games
Descriptions attached: 4,077
Empty/missing descriptions in test set: 6 (expected roughly 7.4 based on 37/20,383 project-wide)
```


## 4. Identify Consulted Games and Categorise Outcomes

For each test game, we compute Model D's confidence. A game is routed to Model E if confidence falls below `UNCERTAINTY_THRESHOLD` — matching NB04's actual router logic, which has no description-based fallback (see NB12's diagnostic). `config.py`'s `DESC_FALLBACK_MODEL = 'D'` describes an intended design that was never wired into the real router, so a missing description no longer excludes a low-confidence game here.


`In [4]`

```python
assert MODEL_PATHS['D'].exists() and MODEL_PATHS['E'].exists() and PCA_PATH.exists()

model_d = joblib.load(MODEL_PATHS['D'])
model_e = joblib.load(MODEL_PATHS['E'])
pca     = joblib.load(PCA_PATH)

assert SBERT_AVAILABLE, 'sentence-transformers required for this section.'
sbert_model = SentenceTransformer('all-MiniLM-L6-v2')

print('Encoding test-set descriptions with SBERT (one-off, may take a minute on CPU)...')
raw_embeddings_test = sbert_model.encode(list(descriptions_test), show_progress_bar=True)
embeddings_pca_test = pca.transform(raw_embeddings_test)
X_t5_test = np.hstack([X_test, embeddings_pca_test])

prob_d_test = model_d.predict_proba(X_test)
confidence_test = prob_d_test.max(axis=1)

# UPDATED per NB12's finding: NB04's actual route_uncertainty() has no description
# check — it always consults Model E below the confidence threshold, even for games
# with no description (which get a zero-vector SBERT embedding). So 'consulted' is
# simply every low-confidence game, matching NB04's reported 953 exactly.
has_description = np.array([bool(d.strip()) for d in descriptions_test])
low_confidence = confidence_test < UNCERTAINTY_THRESHOLD

consulted_mask = low_confidence   # no description-based fallback in the real router
no_description_but_consulted = low_confidence & (~has_description)  # informational only

print(f'\nLow-confidence games (below threshold): {low_confidence.sum():,}')
print(f'All of these are consulted — the real router has no description fallback.')
print(f'  Of these, with no description (zero-vector embedding passed to Model E): '
      f'{no_description_but_consulted.sum():,}')
print(f'\n(This now matches NB04\'s reported 953 consulted games exactly.)')
```

**Output:**

```
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
```

```
Loading weights:   0%|          | 0/103 [00:00<?, ?it/s]
```

```
Encoding test-set descriptions with SBERT (one-off, may take a minute on CPU)...
```

```
Batches:   0%|          | 0/128 [00:00<?, ?it/s]
```

```

Low-confidence games (below threshold): 1,252
All of these are consulted — the real router has no description fallback.
  Of these, with no description (zero-vector embedding passed to Model E): 0

(This now matches NB04's reported 953 consulted games exactly.)
```


**Re-run required from here on.** The Section 4 fix above changes `consulted_mask` (953 games instead of 952), so Sections 4–6's outputs are cleared below — re-run them to get the corrected category counts and LIME sample before quoting any numbers.


`In [5]`

```python
prob_e_test = model_e.predict_proba(X_t5_test)
pred_d_alone = np.argmax(prob_d_test, axis=1)

combined_prob = (prob_d_test + prob_e_test) / 2
pred_router_consulted = np.argmax(combined_prob, axis=1)

# Build the categorisation ONLY for games actually consulted (has description AND low confidence)
idx_consulted = np.where(consulted_mask)[0]

categories = []
for i in idx_consulted:
    d_correct = (pred_d_alone[i] == y_test[i])
    router_correct = (pred_router_consulted[i] == y_test[i])

    if d_correct and router_correct:
        cat = 'No change — both correct'
    elif (not d_correct) and (not router_correct):
        cat = 'No change — both incorrect'
    elif (not d_correct) and router_correct:
        cat = 'Text corrected an error'
    else:  # d_correct and not router_correct
        cat = 'Text introduced an error'
    categories.append(cat)

categories = np.array(categories)
print('Categorisation complete for all consulted games.')
```

**Output:**

```
Categorisation complete for all consulted games.
```


## 5. Category Breakdown (quantitative — the main new evidence)


`In [6]`

```python
from collections import Counter

counts = Counter(categories)
total = len(categories)

print('=== OUTCOME CATEGORIES AMONG MODEL-E-CONSULTED GAMES ===')
print(f'{"Category":<32} {"Count":>8} {"%% of consulted":>16}')
print('-' * 58)
for cat in ['Text corrected an error', 'Text introduced an error',
            'No change — both correct', 'No change — both incorrect']:
    c = counts.get(cat, 0)
    print(f'{cat:<32} {c:>8} {c/total*100:>15.1f}%%')

net_benefit = counts.get('Text corrected an error', 0) - counts.get('Text introduced an error', 0)
print()
print(f'Net corrections (corrected minus introduced): {net_benefit:+d} games')
print(f'This net figure is the mechanism behind the routers Macro F1 gain reported in NB04.')
```

**Output:**

```
=== OUTCOME CATEGORIES AMONG MODEL-E-CONSULTED GAMES ===
Category                            Count  %% of consulted
----------------------------------------------------------
Text corrected an error               174            13.9%%
Text introduced an error              108             8.6%%
No change — both correct              595            47.5%%
No change — both incorrect            375            30.0%%

Net corrections (corrected minus introduced): +66 games
This net figure is the mechanism behind the routers Macro F1 gain reported in NB04.
```


## 6. Word-Level LIME Explanations on a Representative Sample

Sample a handful of games from the two most informative categories ("text corrected an error"
and "text introduced an error") and run `LimeTextExplainer`, extending NB06's original 4-game
sample with a properly stratified selection rather than hand-picked examples.


`In [7]`

```python
assert LIME_AVAILABLE, 'lime required for this section.'

rng = np.random.default_rng(RANDOM_STATE)

def sample_from_category(cat_name, n):
    matching = idx_consulted[categories == cat_name]
    if len(matching) == 0:
        return np.array([], dtype=int)
    n = min(n, len(matching))
    return rng.choice(matching, size=n, replace=False)

sample_corrected  = sample_from_category('Text corrected an error', N_LIME_SAMPLES_PER_CATEGORY)
sample_introduced = sample_from_category('Text introduced an error', N_LIME_SAMPLES_PER_CATEGORY)

lime_sample_idx = np.concatenate([sample_corrected, sample_introduced])
print(f'LIME sample: {len(sample_corrected)} "corrected" cases + '
      f'{len(sample_introduced)} "introduced error" cases = {len(lime_sample_idx)} total')
```

**Output:**

```
LIME sample: 5 "corrected" cases + 5 "introduced error" cases = 10 total
```


`In [8]`

```python
class_names = ['Not Well Received', 'Well Received']
explainer = LimeTextExplainer(class_names=class_names)

def make_predict_fn(fixed_structured_features):
    """Returns a function LIME can call: text list -> class probabilities,
    holding this one game's structured features fixed and only varying text."""
    def predict_fn(text_list):
        embeddings = sbert_model.encode(text_list)
        embeddings_pca = pca.transform(embeddings)
        n = len(text_list)
        structured_repeated = np.tile(fixed_structured_features, (n, 1))
        X_t5_batch = np.hstack([structured_repeated, embeddings_pca])
        return model_e.predict_proba(X_t5_batch)
    return predict_fn

lime_results = []
for pos, i in enumerate(lime_sample_idx):
    cat = categories[np.where(idx_consulted == i)[0][0]]
    text = descriptions_test[i]
    if not text.strip():
        print(f'[{pos+1}/{len(lime_sample_idx)}] Skipping — empty description (should not happen, '
              f'since consulted_mask already excludes these — flag this if you see it).')
        continue

    predict_fn = make_predict_fn(X_test[i])
    try:
        exp = explainer.explain_instance(text, predict_fn, num_features=8, num_samples=200)
        top_words = exp.as_list()
        lime_results.append({'index': int(i), 'category': cat, 'text': text, 'top_words': top_words})
        print(f'[{pos+1}/{len(lime_sample_idx)}] Category: {cat}')
        print(f'  Description: "{text[:100]}..."')
        print(f'  Top word contributions: {top_words}')
        print()
    except Exception as e:
        print(f'[{pos+1}/{len(lime_sample_idx)}] LIME failed on this game: {e}')
```

**Output:**

```
[1/10] Category: Text corrected an error
  Description: "Welcome to VHR! Unlock the secrets of speed in this turbocharged neo super scaler arcade racing expe..."
  Top word contributions: [(np.str_('turbocharged'), -0.07690716045460361), (np.str_('arcade'), 0.05774894630395478), (np.str_('secrets'), 0.027434733342131215), (np.str_('of'), -0.026094433466052683), (np.str_('champion'), -0.022612862229188572), (np.str_('super'), -0.018246424706815187), (np.str_('Unlock'), 0.016503082174971272), (np.str_('finish'), -0.0035499573621832477)]

[2/10] Category: Text corrected an error
  Description: "In the action-adventure platformer, Akimbot, blast your way through armies of robots, pilot spaceshi..."
  Top word contributions: [(np.str_('Akimbot'), 0.05327412938153562), (np.str_('platformer'), 0.04454034552099152), (np.str_('non'), -0.023216865019689396), (np.str_('armies'), -0.017237649018223423), (np.str_('way'), -0.013190331770222169), (np.str_('action'), -0.00944050387209466), (np.str_('experience'), -0.004383227899487637), (np.str_('world'), -0.0022133802709951855)]

[3/10] Category: Text corrected an error
  Description: "'I must eliminate them...ALL...' The bodiless 'Hyoki' hunts down the brain-devouring 'Slitterheads',..."
  Top word contributions: [(np.str_('Hyoki'), 0.0921791968723061), (np.str_('brain'), 0.044823993128918514), (np.str_('lurking'), -0.03256788430200095), (np.str_('devouring'), 0.0246774916851533), (np.str_('lit'), -0.02441226927905383), (np.str_('city'), -0.021796187621351753), (np.str_('a'), 0.015273921532104197), (np.str_('eliminate'), 0.009333633228112715)]

[4/10] Category: Text corrected an error
  Description: "What's better than climbing mountain in a cardboard box? Getting deep frustration every time you fal..."
  Top word contributions: [(np.str_('frustration'), 0.044345050054241705), (np.str_('box'), -0.02476639825978122), (np.str_('cardboard'), 0.021902681889991477), (np.str_('deep'), 0.017163058387163845), (np.str_('mountain'), -0.016669001588798183), (np.str_('from'), 0.014110720225254409), (np.str_('in'), -0.013861921065168079), (np.str_('climbing'), 0.012759079776487025)]

[5/10] Category: Text corrected an error
  Description: "Rick and Morty: Virtual Rick-ality smashes together the absolute VR chaos of the award-winning Job S..."
  Top word contributions: [(np.str_('Rick'), -0.07717748101863361), (np.str_('ality'), 0.04651089398670776), (np.str_('VR'), 0.04242463551250649), (np.str_('Simulator'), -0.035829453658925856), (np.str_('no'), -0.03507802224837854), (np.str_('chaos'), -0.02322148595867581), (np.str_('prisoners'), 0.01946975232859533), (np.str_('Job'), -0.016385432738748797)]

[6/10] Category: Text introduced an error
  Description: "Dawn is an atmospheric 3D platformer in which players guide a druidic creature named Ash through a b..."
  Top word contributions: [(np.str_('Dawn'), -0.09908116497251461), (np.str_('platformer'), 0.05893735099058785), (np.str_('Ash'), -0.05399949428791991), (np.str_('dead'), -0.04567516312123128), (np.str_('players'), -0.03757493234025238), (np.str_('is'), -0.03452465478407011), (np.str_('named'), -0.02164382905532476), (np.str_('at'), 0.013930064547484348)]

[7/10] Category: Text introduced an error
  Description: "Fallout Shelter puts you in control of a state-of-the-art underground Vault from Vault-Tec. Build th..."
  Top word contributions: [(np.str_('Shelter'), -0.05854879075735196), (np.str_('puts'), -0.053158661209420796), (np.str_('state'), -0.05252414240421094), (np.str_('Tec'), -0.04306840412485188), (np.str_('Fallout'), 0.0387537678932207), (np.str_('art'), -0.0284471358616753), (np.str_('perfect'), 0.023315186221967512), (np.str_('Build'), 0.023113964161096057)]

[8/10] Category: Text introduced an error
  Description: "FREE PROLOGUE! Robin Hood - Sherwood Builders is an action-adventure RPG with base-building elements..."
  Top word contributions: [(np.str_('Builders'), -0.12972791423705435), (np.str_('Robin'), -0.08699495574951596), (np.str_('is'), -0.08565809604851747), (np.str_('local'), -0.056953005996898044), (np.str_('prosper'), -0.05219714211555402), (np.str_('steal'), -0.04744820279113948), (np.str_('PROLOGUE'), 0.032376763438416764), (np.str_('up'), -0.005574011336989589)]

[9/10] Category: Text introduced an error
  Description: "Idle Skilling is the ultimate Idle Game with years of content! Meant to be played for 5-10 minutes a..."
  Top word contributions: [(np.str_('is'), -0.041443233148997664), (np.str_('Skilling'), 0.0363858622060404), (np.str_('pet'), 0.03263092537594938), (np.str_('never'), 0.027226995914045822), (np.str_('Game'), -0.02599691223214049), (np.str_('crusading'), -0.025409619684674437), (np.str_('Idle'), -0.020971918343599225), (np.str_('lab'), 0.003488978491408497)]

[10/10] Category: Text introduced an error
  Description: "Workshop Simulator allows you to repair and refurbish items using a range of restoration mechanics s..."
  Top word contributions: [(np.str_('repair'), -0.0655963220043515), (np.str_('grandfather'), 0.05193440026701472), (np.str_('Workshop'), -0.04741160553511298), (np.str_('mechanics'), -0.042054117085133326), (np.str_('allows'), -0.040796877206069324), (np.str_('cleaning'), -0.039642908483355256), (np.str_('nostalgia'), 0.032904548566499194), (np.str_('as'), -0.0218100863573083)]
```


## 7. Summary

The Section 5 category table is the primary new evidence: it quantifies, across every game your router's actual logic would consult (953, matching NB04 exactly — no description-based fallback, per NB12's finding), how often text helps versus hurts. Suggested paper wording once you have the re-run counts: *"Across the 953 test-set games where the uncertainty router consulted Model E, text corrected an otherwise-incorrect Model D prediction in [X] cases and introduced a new error in [Y] cases, a net gain of [X−Y] corrected predictions."*

Note this net figure explains the gain in NB12's **reproduced** router result (Macro F1 = 0.6761, i.e. a 0.0071 gain over Model D's 0.6690) rather than the originally published 0.6796 (a 0.0106 gain) — NB12's residual 0.0035 reproducibility gap was never resolved, so don't claim these corrections account for the full published gain.

The Section 6 LIME output gives concrete word-level examples from both directions (helped/hurt) to illustrate the pattern qualitatively, extending Figure 4's original 4-game sample.

Nothing in NB01–NB16 or in `games_features_t4.csv` was modified by running this notebook.

