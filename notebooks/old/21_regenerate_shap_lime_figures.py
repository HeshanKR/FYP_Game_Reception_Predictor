"""
21 - Regenerate the paper's SHAP (Fig. 3) and LIME (Fig. 4) figures from the CURRENT saved models

Run from notebooks/ or the project root:
    python 21_regenerate_shap_lime_figures.py
    python 21_regenerate_shap_lime_figures.py --exclude "Game Title"     (skip a game in the LIME figure)

v2 (26 Nov 2026): also saves paper-sized versions (*_paper.png, about 7.4 in wide with larger fonts)
so that labels stay readable when the figure is shrunk to one IEEE column.
v3 (26 Nov 2026): paper SHAP figure uses short display names and smaller tick labels so the beeswarms
are not squeezed; LIME paper figure limits x-axis ticks.

Why: the figures in the paper were made with an older model configuration (depth 8). The text
now reports the current models (depth 4), so the figures must come from the same models.

Read-only with respect to existing artefacts. Writes:
    outputs/figures/21_fig3_shap_d_vs_e.png      (Fig. 3)
    outputs/figures/21_fig4_lime_text.png        (Fig. 4)
    outputs/results/21_shap_top_features.csv
    outputs/results/21_lime_words.csv

Part 1  SHAP: Models D and E, 500 random test games, beeswarm of the top 15 features side by side.
        Uses shap.TreeExplainer with a 200-game training background (as NB06); falls back to
        CatBoost's built-in exact SHAP values if that call is not supported.
Part 2  LIME text: four test games where Model D and Model E disagree (the two largest
        disagreements where Model E is right and the two where it is wrong), 10 words each,
        1,000 perturbation samples. Needs the SBERT model all-MiniLM-L6-v2 (downloads once if
        it is not cached) and the saved PCA transformer.
"""
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
try:
    from src.config import FEATURES_T4_CSV, MODEL_PATHS, SBERT_PCA_NPY, RANDOM_STATE, RAW_CSV, PCA_PATH
    FEAT, MD, ME, EMB, RAW, PCA = (Path(FEATURES_T4_CSV), Path(MODEL_PATHS["D"]), Path(MODEL_PATHS["E"]),
                                   Path(SBERT_PCA_NPY), Path(RAW_CSV), Path(PCA_PATH))
except Exception:
    FEAT = ROOT / "data/processed/games_features_t4.csv"
    MD, ME = ROOT / "models/model_d.pkl", ROOT / "models/model_e.pkl"
    EMB = ROOT / "data/processed/sbert_embeddings_pca50.npy"
    RAW = ROOT / "data/raw/Dataset-2.csv"
    PCA = ROOT / "models/pca_transformer.pkl"
    RANDOM_STATE = 42
FIG_DIR, RES_DIR = ROOT / "outputs/figures", ROOT / "outputs/results"
FIG_DIR.mkdir(parents=True, exist_ok=True)
for p in (FEAT, MD, ME, EMB, PCA, RAW):
    assert p.exists(), f"Not found: {p}"
TARGET = "reception_label"
import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--exclude", action="append", default=[], help="game title to leave out of the LIME figure")
EXCLUDE = set(_ap.parse_args().exclude)

df = pd.read_csv(FEAT)
feature_cols = [c for c in df.columns if c not in (TARGET, "short_description", "dlc_count")]
assert len(feature_cols) == 53
y = df[TARGET].values
emb = np.load(EMB)
X = df[feature_cols].values
idx = np.arange(len(df))
train_idx, test_idx = train_test_split(idx, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
model_d, model_e = joblib.load(MD), joblib.load(ME)
XE = np.hstack([X, emb])
e_names = feature_cols + [f"text_dim_{k}" for k in range(emb.shape[1])]

from sklearn.metrics import f1_score
pd_test = model_d.predict_proba(X[test_idx])
pe_test = model_e.predict_proba(XE[test_idx])
f1d = f1_score(y[test_idx], pd_test.argmax(1), average="macro")
f1e = f1_score(y[test_idx], pe_test.argmax(1), average="macro")
print(f"Reproduction check: Model D {f1d:.4f} (expected 0.6603), Model E {f1e:.4f} (expected 0.6485)")
assert abs(f1d - 0.6603) < 0.002 and abs(f1e - 0.6485) < 0.002, "saved models do not reproduce the paper"

# ================================================================ Part 1: SHAP
import shap
print(f"\n=== PART 1: SHAP (shap {shap.__version__}) ===")
rng = np.random.default_rng(RANDOM_STATE)
bg_rows = rng.choice(train_idx, 200, replace=False)
ex_rows = rng.choice(test_idx, 500, replace=False)


def shap_values(model, Xbg, Xex):
    try:
        expl = shap.TreeExplainer(model, Xbg)
        sv = expl.shap_values(Xex, check_additivity=False)
        method = "TreeExplainer (200-game background)"
    except Exception as err:
        from catboost import Pool
        print(f"  TreeExplainer with background failed ({type(err).__name__}); using CatBoost exact SHAP values")
        sv = model.get_feature_importance(Pool(Xex), type="ShapValues")[:, :-1]
        method = "CatBoost exact SHAP (tree path dependent)"
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    return sv, method


sv_d, m_d = shap_values(model_d, X[bg_rows], X[ex_rows])
sv_e, m_e = shap_values(model_e, XE[bg_rows], XE[ex_rows])
print(f"Model D: {m_d}; Model E: {m_e}")

rows = []
for name, sv, names in (("D", sv_d, feature_cols), ("E", sv_e, e_names)):
    imp = np.abs(sv).mean(0)
    order = np.argsort(-imp)
    print(f"Model {name} top 10 by mean |SHAP|: " + ", ".join(f"{names[k]} ({imp[k]:.3f})" for k in order[:10]))
    n_text = sum(1 for k in order[:15] if names[k].startswith("text_dim"))
    print(f"  text dimensions in the top 15: {n_text}")
    for r, k in enumerate(order[:20], 1):
        rows.append(dict(model=name, rank=r, feature=names[k], mean_abs_shap=round(float(imp[k]), 4)))
pd.DataFrame(rows).to_csv(RES_DIR / "21_shap_top_features.csv", index=False)

fig = plt.figure(figsize=(13, 7.5))
plt.subplot(1, 2, 1)
shap.summary_plot(sv_d, X[ex_rows], feature_names=feature_cols, max_display=15, show=False, plot_size=None)
plt.title("Model D: T4 structured (53 features)", fontsize=11)
plt.subplot(1, 2, 2)
shap.summary_plot(sv_e, XE[ex_rows], feature_names=e_names, max_display=15, show=False, plot_size=None)
plt.title("Model E: T5 SBERT fusion (103 features)", fontsize=11)
plt.suptitle("SHAP beeswarm: Model D (structured) vs Model E (SBERT fusion)", fontsize=12)
plt.tight_layout()
out3 = FIG_DIR / "21_fig3_shap_d_vs_e.png"
plt.savefig(out3, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {out3}")

from matplotlib.ticker import MaxNLocator


def short(n):
    fixed = {"price": "Price", "price_to_dlc_ratio": "Price/DLC ratio", "supported_languages_count": "Languages",
             "platform_coverage": "Platforms", "screenshot_count": "Screenshots", "movie_count": "Trailers",
             "has_achievements": "Achievements", "has_website": "Website", "is_free": "Free",
             "required_age": "Required age", "genre_concentration": "Genre concentration"}
    if n in fixed: return fixed[n]
    if n.startswith("text_dim_"): return "Text dim " + n.split("_")[-1]
    if n.startswith("tag_"): return "Tag: " + n[4:].replace("_", " ")
    if n.startswith("genre_"): return "Genre: " + n[6:].replace("_", " ")
    if n.startswith("cat_"): return n[4:].replace("_", " ")
    return n


fig = plt.figure(figsize=(7.4, 4.2))
for k, (sv, Xv, nm, ttl, cb) in enumerate([(sv_d, X[ex_rows], feature_cols, "Model D (T4 structured)", False),
                                           (sv_e, XE[ex_rows], e_names, "Model E (T5 SBERT fusion)", True)]):
    plt.subplot(1, 2, k + 1)
    shap.summary_plot(sv, Xv, feature_names=[short(n) for n in nm], max_display=12, show=False,
                      plot_size=None, color_bar=cb)
    ax = plt.gca()
    ax.tick_params(axis="y", labelsize=9)
    ax.tick_params(axis="x", labelsize=8)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
    ax.set_xlabel("SHAP value", fontsize=9)
    ax.set_title(ttl, fontsize=10)
plt.tight_layout()
out3p = FIG_DIR / "21_fig3_shap_d_vs_e_paper.png"
plt.savefig(out3p, dpi=400, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {out3p}")

# ================================================================ Part 2: LIME text
print("\n=== PART 2: LIME text explanations (Model E) ===")
from lime.lime_text import LimeTextExplainer
from sentence_transformers import SentenceTransformer

raw = pd.read_csv(RAW, low_memory=False)
raw["num_reviews_total"] = pd.to_numeric(raw["num_reviews_total"], errors="coerce")
raw = raw[(raw["num_reviews_total"] > 0) & (raw["num_reviews_total"] >= 100)].reset_index(drop=True)
assert len(raw) == len(df)
assert np.allclose(pd.to_numeric(raw["price"], errors="coerce").fillna(0).values, df["price"].values)
names = raw["name"].astype(str).values if "name" in raw.columns else np.array([f"game {i}" for i in range(len(df))])

sbert = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
pca = joblib.load(PCA)
desc = df["short_description"].fillna("").astype(str).values

# check that re-encoding reproduces the saved embeddings (same model, same preprocessing)
chk = test_idx[:50]
chk = [i for i in chk if desc[i].strip()][:20]
re_emb = pca.transform(sbert.encode([desc[i] for i in chk], batch_size=32))
diff = np.abs(re_emb - emb[chk]).max()
print(f"Re-encoding check: max |difference| from saved embeddings = {diff:.4f}")
if diff > 0.05:
    print("  WARNING: re-encoded descriptions differ from the saved embeddings; LIME will explain a "
          "slightly different input than the one the router used. Report this if it is large.")

pD, pE = pd_test[:, 1], pe_test[:, 1]
predD, predE, yt = pd_test.argmax(1), pe_test.argmax(1), y[test_idx]
has_desc = np.array([bool(desc[i].strip()) and names[i] not in EXCLUDE for i in test_idx])
if EXCLUDE:
    print(f"Excluded from the LIME selection: {sorted(EXCLUDE)}")
dis = (predD != predE) & has_desc
gap = np.abs(pE - pD)
e_right = np.where(dis & (predE == yt))[0]
e_wrong = np.where(dis & (predE != yt))[0]
pick = list(e_right[np.argsort(-gap[e_right])][:2]) + list(e_wrong[np.argsort(-gap[e_wrong])][:2])
print(f"Disagreements with a description: {dis.sum()} (Model E right in {len(e_right)}, wrong in {len(e_wrong)})")

explainer = LimeTextExplainer(class_names=["Not Well Received", "Well Received"], random_state=RANDOM_STATE)
lime_rows, panels = [], []
for j in pick:
    gi = test_idx[j]
    struct = X[gi]

    def clf(texts):
        z = pca.transform(sbert.encode(list(texts), batch_size=64))
        return model_e.predict_proba(np.hstack([np.repeat(struct[None, :], len(texts), 0), z]))

    exp = explainer.explain_instance(desc[gi], clf, num_features=10, num_samples=1000, labels=(1,))
    words = exp.as_list(label=1)
    lab = lambda v: "WR" if v == 1 else "NWR"
    title = f"{names[gi][:38]}\ntrue {lab(yt[j])}, D {lab(predD[j])} ({pD[j]:.2f}), E {lab(predE[j])} ({pE[j]:.2f})"
    panels.append((title, words))
    print(f"- {names[gi]} | true {lab(yt[j])} | D {pD[j]:.2f} | E {pE[j]:.2f} | " +
          ", ".join(f"{w} ({v:+.3f})" for w, v in words))
    for w, v in words:
        lime_rows.append(dict(game=names[gi], true=lab(yt[j]), p_d=round(pD[j], 3), p_e=round(pE[j], 3),
                              word=w, weight=round(v, 4)))
pd.DataFrame(lime_rows).to_csv(RES_DIR / "21_lime_words.csv", index=False)

fig, axes = plt.subplots(2, 2, figsize=(13, 8))
for ax, (title, words) in zip(axes.flat, panels):
    words = words[::-1]
    ax.barh([w for w, _ in words], [v for _, v in words],
            color=["#22a34a" if v > 0 else "#dc2626" for _, v in words])
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_title(title, fontsize=9)
    ax.tick_params(labelsize=8)
fig.suptitle("LIME text explanations (Model E): green pushes toward Well Received, red away", fontsize=11)
plt.tight_layout()
out4 = FIG_DIR / "21_fig4_lime_text.png"
plt.savefig(out4, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {out4}")

fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.6))
for ax, (title, words) in zip(axes.flat, panels):
    words = words[::-1]
    ax.barh([w for w, _ in words], [v for _, v in words],
            color=["#22a34a" if v > 0 else "#dc2626" for _, v in words])
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_title(title, fontsize=9.5)
    ax.tick_params(axis="y", labelsize=10.5)
    ax.tick_params(axis="x", labelsize=8.5)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
plt.tight_layout()
out4p = FIG_DIR / "21_fig4_lime_text_paper.png"
plt.savefig(out4p, dpi=400, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {out4p}")
