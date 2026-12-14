"""Spotify taste profile: full ML suite (PSTAT 131 + CS97 techniques).

Inputs (same folder or data/): tracks_features_full.csv (from 07; falls back to tracks_features.csv),
        playlist_membership.csv, exportify_track_extra.csv (duration/explicit for every track, optional)
Outputs: results/results.json and results/fig_*.png

Tasks
  A. Workout vs rest      binary   (marathon, marathon 2, half marathon, Ironman Training Hype)
  B. Liked vs not liked   binary
  C. Playlist style       multiclass (Workout / EDM / 2000s / Pre-2000s / Rap), audio features only
  D. Unsupervised         PCA, k-means, hierarchical clustering
  E. Sound over time      feature means by release era
Requires: pandas, numpy, scipy, scikit-learn, matplotlib
"""
import json
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis as QDA
from sklearn.ensemble import BaggingClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, adjusted_rand_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, roc_auc_score, roc_curve, silhouette_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
SEED = 131
rng = np.random.default_rng(SEED)
OUT = "results"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 10})
C1, C2, C3 = "#2a6fdb", "#e0663a", "#8a8f98"

def path(f):
    return f if os.path.exists(f) else os.path.join("data", f)

# ---------------------------------------------------------------- data
FULL = os.path.exists(path("tracks_features_full.csv"))
d = pd.read_csv(path("tracks_features_full.csv" if FULL else "tracks_features.csv"))
mem = pd.read_csv(path("playlist_membership.csv")).set_index("track_id")
if FULL:
    d = d[d.feature_source != "none"]
    d["is_predicted"] = (d.feature_source == "predicted").astype(int)
else:
    d = d[d.match_source.notna()]
    d["is_predicted"] = 0
d = d[d.tempo > 0].copy().set_index("track_id")
if os.path.exists(path("exportify_track_extra.csv")):  # duration/explicit for tracks without Spotify features
    ex = pd.read_csv(path("exportify_track_extra.csv")).set_index("track_id")
    d["duration_ms"] = d.duration_ms.fillna(ex.duration_ms_x.reindex(d.index))
    d["explicit"] = d.explicit.fillna(ex.explicit_x.reindex(d.index))
if "release_year_album" in d:  # Spotify album release year is more accurate than the ISRC proxy
    d["release_year"] = d.release_year_album.fillna(d.release_year).fillna(d.isrc_year)
mem = mem.loc[d.index]
# Same song under several Spotify IDs (single vs album, remaster): keep one row per song so it
# cannot sit in both train and test. Labels are combined (liked if any copy is liked, etc.).
import re
def _norm(s):
    s = re.sub(r"\s*[\(\[].*?[\)\]]", "", str(s).lower()); s = re.sub(r"\s+-\s+.*$", "", s)
    return re.sub(r"[^a-z0-9]", "", s)
key = d.track_name.map(_norm) + "|" + d.artist_name.astype(str).str.split(",").str[0].map(_norm)
mem = mem.groupby(key.values).max()
d["liked"] = d.groupby(key.values).liked.transform("max").to_numpy()
d = d[~key.duplicated().to_numpy()]
key = key[~key.duplicated()]
mem = mem.loc[key.values]; mem.index = d.index
d["duration_min"] = d.duration_ms / 60000
d["explicit"] = d.explicit.astype(str).str.lower().eq("true").astype(int)
d = d.dropna(subset=["duration_min", "release_year"])

# mode is left out: it is only available for tracks with real Spotify features
AUDIO = ["danceability", "energy", "loudness", "speechiness", "acousticness", "instrumentalness",
         "liveness", "valence", "tempo", "duration_min"]
FEATS = AUDIO + ["explicit", "release_year", "is_predicted"]

groups = {
    "Workout": ["pl_marathon", "pl_marathon_2", "pl_half_marathon", "pl_ironman_training_hype"],
    "EDM": ["pl_2013_2015_edm_hits", "pl_edm_golden_age_2012_2013", "pl_avicii_essentials"],
    "2000s": ["pl_2000s_dubs", "pl_2000s_throwbacks_top_100_hits"],
    "Pre-2000s": ["pl_pre_2000s", "pl_80s_hits_best_of_the_80s"],
    "Rap": ["pl_rap_classics_1990_2010"],
    "Ambient": ["pl_ambient_escape"],
}
G = pd.DataFrame({g: mem[c].max(axis=1) for g, c in groups.items()})
d["workout"] = G["Workout"]
R = {"n_matched": int(len(d)), "n_predicted": int(d.is_predicted.sum()), "full": FULL}

# ---------------------------------------------------------------- helpers
def logit_mle(X, y, iters=50):
    """Newton-Raphson MLE with Fisher-information standard errors."""
    Xc = np.column_stack([np.ones(len(X)), X])
    b = np.zeros(Xc.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Xc @ b))
        W = p * (1 - p)
        H = Xc.T @ (Xc * W[:, None])
        step = np.linalg.solve(H, Xc.T @ (y - p))
        b += step
        if np.abs(step).max() < 1e-10:
            break
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    return b, se

def logit_gd(X, y, lr=0.5, epochs=5000):
    """CS97 style: batch gradient descent on mean log-loss. Returns coefficients and loss curve."""
    Xc = np.column_stack([np.ones(len(X)), X])
    b = np.zeros(Xc.shape[1])
    losses = []
    for _ in range(epochs):
        p = 1 / (1 + np.exp(-Xc @ b))
        losses.append(-np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12)))
        b -= lr * Xc.T @ (p - y) / len(y)
    return b, losses

def score(est, X):
    if hasattr(est, "predict_proba"):
        return est.predict_proba(X)[:, 1]
    return est.decision_function(X)

def binary_suite(name, X, y, feats):
    """Fit every classifier, tune with 5-fold CV on train (ROC AUC), evaluate on a held-out 25% test set."""
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    sc = lambda m: make_pipeline(StandardScaler(), m)
    Cs = np.logspace(-3, 2, 12)
    specs = {
        "Logistic regression": (sc(LogisticRegression(C=np.inf, max_iter=5000)), {}),
        "Ridge logistic": (sc(LogisticRegression(l1_ratio=0, solver="saga", max_iter=8000)),
                           {"logisticregression__C": Cs}),
        "Lasso logistic": (sc(LogisticRegression(l1_ratio=1, solver="saga", max_iter=8000)),
                           {"logisticregression__C": Cs}),
        "Elastic net logistic": (sc(LogisticRegression(solver="saga", max_iter=8000)),
                                 {"logisticregression__C": Cs[::2], "logisticregression__l1_ratio": [.25, .5, .75]}),
        "LDA": (sc(LDA()), {}),
        "QDA": (sc(QDA()), {"quadraticdiscriminantanalysis__reg_param": [0, .1, .3, .5]}),
        "KNN": (sc(KNeighborsClassifier()), {"kneighborsclassifier__n_neighbors": [1, 3, 5, 9, 15, 25, 41, 61, 91]}),
        "Decision tree (pruned)": (DecisionTreeClassifier(random_state=SEED),
                                   {"ccp_alpha": np.r_[0, np.logspace(-4, -1.5, 12)]}),
        "Bagging": (BaggingClassifier(DecisionTreeClassifier(), n_estimators=300, oob_score=True,
                                      random_state=SEED, n_jobs=2), {}),
        "Random forest": (RandomForestClassifier(n_estimators=400, oob_score=True, random_state=SEED, n_jobs=2),
                          {"max_features": [2, 3, 4, 6], "min_samples_leaf": [1, 5]}),
        "Gradient boosting": (GradientBoostingClassifier(random_state=SEED, subsample=0.8),
                              {"n_estimators": [100, 300], "learning_rate": [0.03, 0.1], "max_depth": [1, 2, 3]}),
        "SVM (linear)": (sc(SVC(kernel="linear")), {"svc__C": [0.01, 0.1, 1]}),
        "SVM (RBF)": (sc(SVC(kernel="rbf")), {"svc__C": [0.3, 1, 3, 10], "svc__gamma": ["scale", 0.03, 0.1]}),
        "Neural net (MLP)": (sc(MLPClassifier(max_iter=3000, random_state=SEED)),
                             {"mlpclassifier__hidden_layer_sizes": [(16,), (32, 16)],
                              "mlpclassifier__alpha": [1e-3, 1e-1, 1]}),
    }
    rows, rocs, fitted = [], {}, {}
    for mname, (est, grid) in specs.items():
        gs = GridSearchCV(est, grid, scoring="roc_auc", cv=cv, n_jobs=2).fit(Xtr, ytr)
        best = gs.best_estimator_
        s = score(best, Xte)
        pred = best.predict(Xte)
        rows.append({"model": mname, "cv_auc": gs.best_score_, "test_auc": roc_auc_score(yte, s),
                     "test_acc": accuracy_score(yte, pred), "bal_acc": balanced_accuracy_score(yte, pred),
                     "f1": f1_score(yte, pred),
                     "params": {k.split("__")[-1]: (v if not isinstance(v, (np.floating,)) else float(v))
                                for k, v in gs.best_params_.items()}})
        rocs[mname] = roc_curve(yte, s)[:2]
        fitted[mname] = best
    res = pd.DataFrame(rows).sort_values("test_auc", ascending=False)
    base = max(yte.mean(), 1 - yte.mean())

    # ROC curves (top 6 + plain logistic)
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    show = list(dict.fromkeys(res.model.head(5).tolist() + ["Logistic regression"]))
    for i, m in enumerate(show):
        fpr, tpr = rocs[m]
        auc = res.set_index("model").test_auc[m]
        ax.plot(fpr, tpr, lw=1.8, label=f"{m} ({auc:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", c=C3, lw=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title=f"{TITLE.get(name, name)}: test ROC")
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_{name}_roc.png"); plt.close(fig)

    # Permutation importance for the best model
    top = res.iloc[0].model
    pi = permutation_importance(fitted[top], Xte, yte, scoring="roc_auc", n_repeats=30, random_state=SEED)
    imp = pd.Series(pi.importances_mean, index=feats).sort_values()
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.barh(imp.index, imp.values, color=C1)
    ax.set(xlabel="Drop in test AUC when shuffled", title=f"{TITLE.get(name, name)}: importance ({top})")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_{name}_importance.png"); plt.close(fig)

    # Random forest OOB and pruned tree details
    rf = fitted["Random forest"]
    extra = {"rf_oob_acc": float(rf.oob_score_), "bag_oob_acc": float(fitted["Bagging"].oob_score_),
             "tree_leaves": int(fitted["Decision tree (pruned)"].get_n_leaves()),
             "lasso_zeroed": [f for f, c in zip(feats, fitted["Lasso logistic"][-1].coef_[0]) if abs(c) < 1e-6]}
    return res, base, imp, top, extra, (Xtr, Xte, ytr, yte)

def logistic_inference(name, X, y, feats):
    """Standardized logistic regression: MLE + SEs, odds ratios, bootstrap check, and GD from scratch."""
    Z = (X - X.mean(0)) / X.std(0)
    b, se = logit_mle(Z, y)
    z = b / se
    p = 2 * stats.norm.sf(np.abs(z))
    # Bootstrap SEs (CS97) to compare with Fisher-information SEs (PSTAT 131)
    B = 400
    boots = np.empty((B, len(b)))
    for i in range(B):
        idx = rng.integers(0, len(y), len(y))
        boots[i] = logit_mle(Z[idx], y[idx])[0]
    bse = boots.std(0)
    gd_b, losses = logit_gd(Z, y)
    tab = pd.DataFrame({"term": ["(intercept)"] + feats, "coef": b, "se": se, "boot_se": bse, "z": z, "p": p,
                        "odds_ratio": np.exp(b), "or_lo": np.exp(b - 1.96 * se), "or_hi": np.exp(b + 1.96 * se),
                        "gd_coef": gd_b})
    # odds ratio forest plot
    t = tab.iloc[1:].sort_values("odds_ratio")
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    col = [C2 if pv < 0.05 else C3 for pv in t.p]
    ax.errorbar(t.odds_ratio, t.term, xerr=[t.odds_ratio - t.or_lo, t.or_hi - t.odds_ratio], fmt="none",
                ecolor=col, lw=1.4)
    ax.scatter(t.odds_ratio, t.term, c=col, zorder=3, s=22)
    ax.axvline(1, c="k", lw=0.8)
    ax.set_xscale("log")
    ax.set(xlabel="Odds ratio per 1 SD increase (95% CI, log scale)", title=f"{TITLE.get(name, name)}: logistic odds ratios")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_{name}_odds.png"); plt.close(fig)
    # GD loss curve
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    ax.plot(losses, c=C1)
    ax.set(xscale="log", xlabel="Epoch", ylabel="Mean log-loss", title=f"{TITLE.get(name, name)}: gradient descent from scratch")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_{name}_gd.png"); plt.close(fig)
    return tab, float(np.abs(gd_b - b).max())

def knn_bias_variance(name, split):
    Xtr, Xte, ytr, yte = split
    ks = [1, 2, 3, 5, 7, 10, 15, 20, 30, 45, 60, 90, 130, 200]
    tr, te = [], []
    for k in ks:
        m = make_pipeline(StandardScaler(), KNeighborsClassifier(k)).fit(Xtr, ytr)
        tr.append(1 - m.score(Xtr, ytr)); te.append(1 - m.score(Xte, yte))
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    ax.plot([1 / k for k in ks], tr, "o-", c=C1, ms=3, label="Training error")
    ax.plot([1 / k for k in ks], te, "o-", c=C2, ms=3, label="Test error")
    ax.set(xscale="log", xlabel="1/K (flexibility)", ylabel="Error rate", title=f"{TITLE.get(name, name)}: KNN bias-variance")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_{name}_knn.png"); plt.close(fig)

def lasso_path(name, X, y, feats):
    Z = StandardScaler().fit_transform(X)
    Cs = np.logspace(-3, 1, 40)
    coefs = [LogisticRegression(l1_ratio=1, solver="saga", C=c, max_iter=8000).fit(Z, y).coef_[0] for c in Cs]
    coefs = np.array(coefs)
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    order = np.argsort(-np.abs(coefs[-1]))
    for j in order:
        ax.plot(Cs, coefs[:, j], lw=1.3, label=feats[j] if j in order[:6] else None)
    ax.axhline(0, c="k", lw=.6)
    ax.set(xscale="log", xlabel="C = 1/λ (less penalty →)", ylabel="Coefficient",
           title=f"{TITLE.get(name, name)}: lasso path")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_{name}_lasso.png"); plt.close(fig)

def tree_pruning(name, split):
    Xtr, Xte, ytr, yte = split
    pathc = DecisionTreeClassifier(random_state=SEED).cost_complexity_pruning_path(Xtr, ytr)
    alphas = pathc.ccp_alphas[::max(1, len(pathc.ccp_alphas) // 40)]
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    cvs = [cross_val_score(DecisionTreeClassifier(ccp_alpha=a, random_state=SEED), Xtr, ytr, cv=cv,
                           scoring="roc_auc").mean() for a in alphas]
    leaves = [DecisionTreeClassifier(ccp_alpha=a, random_state=SEED).fit(Xtr, ytr).get_n_leaves() for a in alphas]
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    ax.plot(leaves, cvs, "o-", c=C1, ms=3)
    ax.set(xscale="log", xlabel="Number of leaves (after pruning)", ylabel="5-fold CV AUC",
           title=f"{TITLE.get(name, name)}: cost-complexity pruning")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_{name}_pruning.png"); plt.close(fig)

TITLE = {"A_workout": "Workout vs rest", "B_liked": "Liked vs not", "B2_liked_no_ambient": "Liked vs not (no ambient)"}

def run_binary(name, label, y, feats=FEATS):
    X = d[feats].to_numpy(float)
    y = y.to_numpy(int)
    res, base, imp, top, extra, split = binary_suite(name, X, y, feats)
    tab, gd_gap = logistic_inference(name, X, y, feats)
    knn_bias_variance(name, split)
    lasso_path(name, X, y, feats)
    tree_pruning(name, split)
    R[name] = {"label": label, "n": int(len(y)), "n_pos": int(y.sum()), "baseline_acc": float(base),
               "models": res.to_dict("records"), "best": top, "importance": imp[::-1].round(4).to_dict(),
               "logit": tab.round(4).to_dict("records"), "gd_max_abs_diff": gd_gap, **extra}
    print(f"\n=== {name}  n={len(y)} pos={y.sum()}  baseline acc={base:.3f}")
    print(res[["model", "cv_auc", "test_auc", "test_acc", "bal_acc"]].round(3).to_string(index=False))
    print(tab[["term", "odds_ratio", "or_lo", "or_hi", "p", "se", "boot_se"]].round(3).to_string(index=False))
    print("GD vs MLE max diff:", round(gd_gap, 5), extra)

# ---------------------------------------------------------------- A, B
run_binary("A_workout", "Workout playlists vs everything else", d.workout)
run_binary("B_liked", "Liked Songs vs playlist-only tracks", d.liked)

# Robustness: Liked vs not WITHOUT the ambient escape playlist (ambient tracks are never liked, so the
# full-library model could just be learning "ambient or not").
na = mem.reindex(d.index)["pl_ambient_escape"].fillna(0).to_numpy() == 0
Xn, yn = d.loc[na, FEATS].to_numpy(float), d.loc[na, "liked"].to_numpy(int)
cvn = StratifiedKFold(5, shuffle=True, random_state=SEED)
auc_lr = cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(C=np.inf, max_iter=5000)), Xn, yn,
                         cv=cvn, scoring="roc_auc").mean()
auc_rf = cross_val_score(RandomForestClassifier(n_estimators=400, max_features=3, random_state=SEED, n_jobs=2),
                         Xn, yn, cv=cvn, scoring="roc_auc").mean()
tabn, _ = logistic_inference("B2_liked_no_ambient", Xn, yn, FEATS)
R["B2_liked_no_ambient"] = {"n": int(len(yn)), "n_pos": int(yn.sum()), "cv_auc_logistic": float(auc_lr),
                            "cv_auc_rf": float(auc_rf), "logit": tabn.round(4).to_dict("records")}
print("\n=== B2 liked without ambient n", len(yn), "AUC logit", round(auc_lr, 3), "rf", round(auc_rf, 3))
print(tabn[["term", "odds_ratio", "or_lo", "or_hi", "p"]].round(3).to_string(index=False))

# ---------------------------------------------------------------- C multiclass
excl = G[G.sum(axis=1) == 1]
yc = excl.idxmax(axis=1)
Xc = d.loc[excl.index, AUDIO].to_numpy(float)
Xtr, Xte, ytr, yte = train_test_split(Xc, yc, test_size=0.25, stratify=yc, random_state=SEED)
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
sc = lambda m: make_pipeline(StandardScaler(), m)
mspecs = {
    "Multinomial logistic": (sc(LogisticRegression(max_iter=5000)), {"logisticregression__C": np.logspace(-2, 2, 9)}),
    "LDA": (sc(LDA()), {}),
    "QDA": (sc(QDA()), {"quadraticdiscriminantanalysis__reg_param": [0, .1, .3, .5]}),
    "KNN": (sc(KNeighborsClassifier()), {"kneighborsclassifier__n_neighbors": [3, 5, 9, 15, 25, 41]}),
    "Decision tree (pruned)": (DecisionTreeClassifier(random_state=SEED), {"ccp_alpha": np.r_[0, np.logspace(-4, -1.5, 10)]}),
    "Random forest": (RandomForestClassifier(n_estimators=400, random_state=SEED, n_jobs=2), {"max_features": [2, 3, 5]}),
    "Gradient boosting": (GradientBoostingClassifier(random_state=SEED, subsample=0.8),
                          {"n_estimators": [150, 300], "learning_rate": [0.05, 0.1], "max_depth": [2, 3]}),
    "SVM (RBF)": (sc(SVC(kernel="rbf")), {"svc__C": [0.3, 1, 3, 10]}),
    "Neural net (MLP)": (sc(MLPClassifier(max_iter=3000, random_state=SEED)),
                         {"mlpclassifier__hidden_layer_sizes": [(16,), (32, 16)], "mlpclassifier__alpha": [1e-2, 1]}),
}
mrows, mfit = [], {}
for mname, (est, grid) in mspecs.items():
    gs = GridSearchCV(est, grid, scoring="accuracy", cv=cv, n_jobs=2).fit(Xtr, ytr)
    pred = gs.best_estimator_.predict(Xte)
    mrows.append({"model": mname, "cv_acc": gs.best_score_, "test_acc": accuracy_score(yte, pred),
                  "macro_f1": f1_score(yte, pred, average="macro")})
    mfit[mname] = gs.best_estimator_
mres = pd.DataFrame(mrows).sort_values("test_acc", ascending=False)
mtop = mres.iloc[0].model
labels = ["Workout", "EDM", "2000s", "Pre-2000s", "Rap", "Ambient"]
cm = confusion_matrix(yte, mfit[mtop].predict(Xte), labels=labels)
fig, ax = plt.subplots(figsize=(5.4, 4.8))
cmn = cm / cm.sum(1, keepdims=True)
ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
L = len(labels)
for i in range(L):
    for j in range(L):
        ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cmn[i, j] > .55 else "black", fontsize=9)
ax.set(xticks=range(L), yticks=range(L), xticklabels=labels, yticklabels=labels, xlabel="Predicted", ylabel="Actual",
       title=f"Playlist style: confusion matrix ({mtop})")
plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
ax.spines[:].set_visible(False)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_C_confusion.png"); plt.close(fig)
# LDA projection
lda = make_pipeline(StandardScaler(), LDA(n_components=2)).fit(Xc, yc)
P = lda.transform(Xc)
fig, ax = plt.subplots(figsize=(5.2, 4.4))
pal = dict(zip(labels, ["#e0663a", "#2a6fdb", "#2bb673", "#9b59b6", "#c9a227", "#16a3b8"]))
for g in labels:
    msk = (yc == g).to_numpy()
    ax.scatter(P[msk, 0], P[msk, 1], s=10, alpha=.6, c=pal[g], label=f"{g} ({msk.sum()})")
ax.set(xlabel="LD1", ylabel="LD2", title="Playlist style: LDA projection (audio only)")
ax.legend(fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_C_lda.png"); plt.close(fig)
ld = pd.DataFrame(lda[-1].scalings_[:, :2], index=AUDIO, columns=["LD1", "LD2"])
means = d.loc[excl.index, AUDIO].assign(group=yc).groupby("group").mean().loc[labels]
R["C_style"] = {"n": int(len(yc)), "class_counts": yc.value_counts().to_dict(),
                "baseline_acc": float(yc.value_counts(normalize=True).max()), "models": mres.to_dict("records"),
                "best": mtop, "confusion": cm.tolist(), "labels": labels, "lda_scalings": ld.round(3).to_dict(),
                "group_means": means.round(3).to_dict("index")}
print("\n=== C_style", yc.value_counts().to_dict())
print(mres.round(3).to_string(index=False))
print(means.round(2).to_string())

# ---------------------------------------------------------------- D unsupervised
UF = ["danceability", "energy", "loudness", "speechiness", "acousticness", "instrumentalness", "liveness",
      "valence", "tempo"]
Z = StandardScaler().fit_transform(d[UF])
pca = PCA().fit(Z)
S = pca.transform(Z)
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.8))
ev = pca.explained_variance_ratio_
ax[0].bar(range(1, len(ev) + 1), ev, color=C1)
ax[0].plot(range(1, len(ev) + 1), np.cumsum(ev), "o-", c=C2, ms=3)
ax[0].set(xlabel="Principal component", ylabel="Variance explained", title="PCA scree (bars) and cumulative (line)")
load = pd.DataFrame(pca.components_[:2].T, index=UF, columns=["PC1", "PC2"])
ax[1].scatter(S[:, 0], S[:, 1], s=5, alpha=.2, c=C3)
for f in UF:
    ax[1].arrow(0, 0, load.PC1[f] * 5, load.PC2[f] * 5, color=C2, head_width=.12, lw=1.2)
    ax[1].text(load.PC1[f] * 5.7, load.PC2[f] * 5.7, f, fontsize=8, ha="center")
ax[1].set_xlim(-6.5, 4.5); ax[1].set_ylim(-4.5, 4.5)
ax[1].set(xlabel=f"PC1 ({ev[0]:.0%})", ylabel=f"PC2 ({ev[1]:.0%})", title="PCA biplot of your library")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_D_pca.png"); plt.close(fig)

ks = range(2, 11)
inert, sil = [], []
for k in ks:
    km = KMeans(k, n_init=20, random_state=SEED).fit(Z)
    inert.append(km.inertia_); sil.append(silhouette_score(Z, km.labels_))
fig, ax = plt.subplots(figsize=(4.8, 3.4))
ax.plot(list(ks), inert, "o-", c=C1, ms=3); ax.set(xlabel="k", ylabel="Within-cluster SS", title="k-means: elbow and silhouette")
ax2 = ax.twinx(); ax2.plot(list(ks), sil, "s--", c=C2, ms=3); ax2.set_ylabel("Silhouette", color=C2)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_D_elbow.png"); plt.close(fig)
K = 5  # interpretable choice; see elbow/silhouette in report
km = KMeans(K, n_init=50, random_state=SEED).fit(Z)
d["cluster_km"] = km.labels_
Lk = linkage(Z, "ward")
d["cluster_hc"] = fcluster(Lk, K, "maxclust")
fig, ax = plt.subplots(figsize=(9.6, 3.6))
dendrogram(Lk, truncate_mode="lastp", p=40, ax=ax, color_threshold=Lk[-(K - 1), 2], no_labels=True)
ax.set(title=f"Hierarchical clustering (Ward), cut at {K} clusters", ylabel="Merge distance")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_D_dendrogram.png"); plt.close(fig)

prof = d.groupby("cluster_km")[UF].mean()
zprof = (prof - d[UF].mean()) / d[UF].std()
sizes = d.cluster_km.value_counts().sort_index()
fig, ax = plt.subplots(figsize=(7.8, 3.4))
im = ax.imshow(zprof.to_numpy(), cmap="RdBu_r", vmin=-1.6, vmax=1.6, aspect="auto")
ax.set(xticks=range(len(UF)), xticklabels=UF, yticks=range(K),
       yticklabels=[f"Cluster {i} (n={sizes[i]})" for i in range(K)], title="k-means cluster profiles (z-scores vs your library)")
plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
for i in range(K):
    for j in range(len(UF)):
        ax.text(j, i, f"{zprof.iloc[i, j]:+.1f}", ha="center", va="center", fontsize=7.5)
fig.colorbar(im, ax=ax, shrink=.8); ax.spines[:].set_visible(False)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_D_profiles.png"); plt.close(fig)

ct = pd.crosstab(d.loc[excl.index, "cluster_km"], yc)[labels]
ari_hc = adjusted_rand_score(d.cluster_km, d.cluster_hc)
ari_pl = adjusted_rand_score(yc, d.loc[excl.index, "cluster_km"])
examples = {int(c): d[d.cluster_km == c].assign(dist=np.linalg.norm(Z[d.cluster_km.to_numpy() == c] - km.cluster_centers_[c], axis=1))
            .nsmallest(6, "dist")[["track_name", "artist_name"]].apply(lambda r: f"{r.track_name} — {r.artist_name}", axis=1).tolist()
            for c in range(K)}
R["D_unsup"] = {"pca_var": ev.round(4).tolist(), "loadings": load.round(3).to_dict(), "k": K,
                "silhouette": dict(zip(ks, np.round(sil, 3))), "sizes": sizes.to_dict(),
                "profiles_z": zprof.round(2).to_dict("index"), "crosstab": ct.to_dict("index"),
                "ari_km_vs_hc": float(ari_hc), "ari_km_vs_playlists": float(ari_pl), "examples": examples,
                "liked_rate": d.groupby("cluster_km").liked.mean().round(3).to_dict(),
                "workout_rate": d.groupby("cluster_km").workout.mean().round(3).to_dict()}
print("\n=== D", "var", ev[:4].round(3), "sil", np.round(sil, 3), "ARI hc", round(ari_hc, 3), "ARI pl", round(ari_pl, 3))
print(zprof.round(2).to_string()); print(ct.to_string()); print(examples)

# ---------------------------------------------------------------- E sound over time
bins = [1900, 1990, 2000, 2005, 2010, 2013, 2016, 2019, 2022, 2024, 2027]
lab = ["pre-1990", "1990s", "2000-04", "2005-09", "2010-12", "2013-15", "2016-18", "2019-21", "2022-23", "2024-26"]
d["era"] = pd.cut(d.release_year, bins, labels=lab, right=False)
tr = d.groupby("era", observed=True)[["energy", "valence", "danceability", "acousticness"]].mean()
cnt = d.era.value_counts().reindex(lab)
fig, ax = plt.subplots(figsize=(6.4, 3.6))
for f, c in zip(tr.columns, [C2, "#2bb673", C1, "#9b59b6"]):
    ax.plot(range(len(tr)), tr[f], "o-", c=c, ms=4, label=f)
ax.set(xticks=range(len(tr)), xticklabels=[f"{e}\n(n={cnt[e]})" for e in tr.index], ylabel="Mean (0-1)",
       title="Your library's sound by release era (2022+ uses clip-predicted features)")
plt.setp(ax.get_xticklabels(), fontsize=7.5)
ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(.5, -.2))
fig.tight_layout(); fig.savefig(f"{OUT}/fig_E_eras.png"); plt.close(fig)
R["E_eras"] = {"means": tr.round(3).to_dict("index"), "counts": cnt.to_dict()}

json.dump(R, open(f"{OUT}/results.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print("\ndone")
