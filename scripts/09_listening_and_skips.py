"""Listening history analysis and skip-prediction model.

Inputs : data/plays.csv.gz (from 08_prepare_streaming.py), data/tracks_features_full.csv (from 07)
Outputs: results/listening/fig_*.png and results/listening/listening.json

Skip label: you pressed next/back, or stopped the song within 30 seconds. Spotify's own 'skipped' flag
is empty before 2022; from 2023 the two agree on 97% of plays.
Model: trained on plays up to 30 June 2025, tested on 1 July 2025 onward (a true out-of-time test).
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
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import partial_dependence, permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, roc_curve
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
SEED = 131
OUT = "results/listening"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
C1, C2, C3, C4 = "#2a6fdb", "#e0663a", "#8a8f98", "#2bb673"
R = {}

def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"{OUT}/{name}.png")
    plt.close(fig)

NICE = {"shuffle": "Shuffle on", "offline": "Offline play", "weekend": "Weekend", "night": "Midnight to 5am",
        "hour_sin": "Hour (sine)", "hour_cos": "Hour (cosine)", "log_session_pos": "Later in session",
        "log_track_prior": "Times played this song before", "log_artist_prior": "Times played this artist before",
        "log_days_known": "Days since first heard the song", "t_years": "Calendar time (trend)",
        "platform_group_desktop": "Desktop (vs phone)", "platform_group_other": "Other device (vs phone)",
        "platform_group_speaker_cast": "Speaker / cast (vs phone)", "region_Hong Kong": "In Hong Kong (vs US)",
        "region_Travel": "Travelling (vs US)", "rs_appload": "Started: app opened", "rs_backbtn": "Started: back button",
        "rs_clickrow": "Started: picked it myself", "rs_fwdbtn": "Started: skipped previous song",
        "rs_other": "Started: other", "rs_playbtn": "Started: play button", "rs_remote": "Started: remote/other device",
        "prev_prev_skipped": "Previous song was skipped", "prev_session_start": "First song of session",
        "energy": "Energy", "valence": "Valence (happiness)", "danceability": "Danceability", "acousticness": "Acousticness",
        "instrumentalness": "Instrumentalness", "speechiness": "Speechiness", "loudness": "Loudness", "tempo": "Tempo",
        "has_features": "Has audio features", "is_predicted": "Features predicted from clip"}
nice = lambda c: NICE.get(c, c)

# ---------------------------------------------------------------- data
p = pd.read_csv("data/plays.csv.gz")
p["start_utc"] = pd.to_datetime(p.start_utc, utc=True, format="mixed")
p["local"] = pd.to_datetime(p.local, format="mixed")
p["skip"] = (p.reason_end.isin(["fwdbtn", "backbtn"]) | ((p.reason_end == "endplay") & (p.ms_played < 30000))).astype(int)
p["region"] = np.where(p.country.eq("US"), "US", np.where(p.country.eq("HK"), "Hong Kong", "Travel"))
p["hours"] = p.ms_played / 3.6e6
f = pd.read_csv("data/tracks_features_full.csv")
f = f[f.feature_source != "none"]
AUD = ["energy", "valence", "danceability", "acousticness", "instrumentalness", "speechiness", "loudness", "tempo"]
p = p.merge(f[["track_id"] + AUD + ["feature_source"]], on="track_id", how="left")
p["has_features"] = p.energy.notna().astype(int)
p["is_predicted"] = (p.feature_source == "predicted").astype(int)
p["ym"] = p.local.dt.to_period("M").dt.to_timestamp()
R["n_plays"], R["n_tracks"], R["n_artists"] = len(p), int(p.track_id.nunique()), int(p.artist.nunique())
R["hours_total"] = float(p.hours.sum())
R["first"], R["last"] = str(p.local.min().date()), str(p.local.max().date())
R["skip_rate"] = float(p.skip.mean())
R["feature_coverage"] = float(p.has_features.mean())

# ---------------------------------------------------------------- 1. hours per month by region
m = p.pivot_table(index="ym", columns="region", values="hours", aggfunc="sum").fillna(0)
m = m.reindex(columns=["Hong Kong", "US", "Travel"]).fillna(0)
fig, ax = plt.subplots(figsize=(10, 3.8))
ax.stackplot(m.index, m.T.values, labels=m.columns, colors=[C2, C1, C3], alpha=.9)
ax.set(ylabel="Hours listened per month", title="Ten years of listening, by where I was")
ax.legend(frameon=False, loc="upper left")
save(fig, "fig_hours_by_region")
yr = p.groupby("year").agg(plays=("skip", "size"), hours=("hours", "sum"), skip=("skip", "mean"),
                           tracks=("track_id", "nunique"), artists=("artist", "nunique"))
share_hk = p.groupby("year").apply(lambda g: g.loc[g.region == "Hong Kong", "hours"].sum() / g.hours.sum())
yr["hk_share"] = share_hk
R["by_year"] = yr.round(4).to_dict("index")

# ---------------------------------------------------------------- 2. when I listen (hour x weekday)
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.6))
for ax, (reg, title) in zip(axs, [("Hong Kong", "Hong Kong years (2016 to 2021)"), ("US", "US years (2021 to 2026)")]):
    q = p[p.region == reg]
    h = q.pivot_table(index="dow", columns="hour", values="hours", aggfunc="sum").reindex(index=range(7), columns=range(24)).fillna(0)
    h = h / h.values.sum()
    im = ax.imshow(h.values, aspect="auto", cmap="Blues")
    ax.set(yticks=range(7), yticklabels=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], xticks=range(0, 24, 3),
           xlabel="Hour of day (local)", title=title)
    ax.spines[:].set_visible(False)
fig.suptitle("Share of listening time by weekday and hour", y=1.02)
save(fig, "fig_when_heatmap")
R["peak_hour"] = {reg: int(p[p.region == reg].groupby("hour").hours.sum().idxmax()) for reg in ["Hong Kong", "US"]}

# ---------------------------------------------------------------- 3. top artists by year
top = (p.groupby(["year", "artist"]).hours.sum().reset_index().sort_values(["year", "hours"], ascending=[True, False])
       .groupby("year").head(5))
R["top_artists"] = {int(y): [(a, round(h, 1)) for a, h in zip(g.artist, g.hours)] for y, g in top.groupby("year")}
allt = p.groupby("artist").hours.sum().sort_values(ascending=False).head(15)
R["top_artists_all"] = [(a, round(h, 1)) for a, h in allt.items()]
tt = p.groupby(["track_name", "artist"]).agg(plays=("skip", "size"), hours=("hours", "sum")).sort_values("plays", ascending=False).head(15)
R["top_tracks_all"] = [(t, a, int(r.plays), round(r.hours, 1)) for (t, a), r in tt.iterrows()]

# ---------------------------------------------------------------- 4. sound of what I played over time
q = p[p.has_features == 1].copy()
w = q.hours
qa = q.groupby(q.local.dt.to_period("Q").dt.to_timestamp()).apply(
    lambda g: pd.Series({a: np.average(g[a], weights=g.hours + 1e-9) for a in ["energy", "valence", "acousticness", "danceability"]}
                        | {"cov_hours": g.hours.sum()}))
tot_q = p.groupby(p.local.dt.to_period("Q").dt.to_timestamp()).hours.sum()
qa["coverage"] = qa.cov_hours / tot_q.reindex(qa.index)
qa = qa[qa.coverage >= 0.3]
fig, ax = plt.subplots(figsize=(10, 3.8))
for a, c in zip(["energy", "valence", "acousticness", "danceability"], [C2, C4, "#9b59b6", C1]):
    ax.plot(qa.index, qa[a], "-", c=c, lw=2, label=a)
ax.set(ylabel="Listening-time weighted mean", title="The sound of what I actually played, by quarter (quarters with 30%+ feature coverage)")
ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(.5, -.12))
save(fig, "fig_sound_over_time")
R["sound_by_year"] = q.groupby("year").apply(
    lambda g: {a: round(float(np.average(g[a], weights=g.hours + 1e-9)), 3) for a in ["energy", "valence", "acousticness"]}).to_dict()

# ---------------------------------------------------------------- 5. discovery and repetition
first_play = p.track_prior_plays == 0
disc = p.assign(first=first_play).groupby("year").agg(first_share=("first", "mean"), new_tracks=("first", "sum"))
conc = p.groupby("year").apply(lambda g: g.groupby("track_id").hours.sum().sort_values(ascending=False).head(50).sum() / g.hours.sum())
disc["top50_share"] = conc
R["discovery"] = disc.round(4).to_dict("index")
fig, ax = plt.subplots(figsize=(6.4, 3.6))
ax.bar(disc.index, disc.first_share, color=C1, label="Plays that were a first listen")
ax.plot(disc.index, disc.top50_share, "o-", c=C2, label="Time on that year's top 50 songs")
ax.set(xticks=disc.index, ylabel="Share", title="Exploring vs replaying")
ax.legend(frameon=False, fontsize=8)
plt.setp(ax.get_xticklabels(), rotation=45)
save(fig, "fig_discovery")

# ---------------------------------------------------------------- 6. skip patterns
fig, axs = plt.subplots(1, 3, figsize=(12, 3.5))
hs = p.groupby("hour").skip.mean()
axs[0].plot(hs.index, hs.values, "o-", c=C1, ms=3); axs[0].set(xlabel="Hour of day", ylabel="Skip rate", title="Skips by hour", xticks=range(0, 24, 3))
sp = p.assign(pos=p.session_pos.clip(upper=40)).groupby("pos").skip.mean()
axs[1].plot(sp.index, sp.values, "o-", c=C2, ms=3); axs[1].set(xlabel="Song number in session (capped at 40)", title="Skips through a session")
fam = p.assign(b=pd.cut(p.track_prior_plays, [-1, 0, 2, 5, 10, 25, 50, 100, 1e6],
                        labels=["0", "1-2", "3-5", "6-10", "11-25", "26-50", "51-100", "100+"])).groupby("b", observed=True).skip.mean()
axs[2].bar(range(len(fam)), fam.values, color=C4); axs[2].set(xticks=range(len(fam)), xticklabels=fam.index, xlabel="Times played before",
                                                             title="Skips vs familiarity")
plt.setp(axs[2].get_xticklabels(), rotation=30)
save(fig, "fig_skip_patterns")
ctx = {}
for c in ["shuffle", "platform_group", "region", "prev_skip", "reason_start", "weekend", "offline"]:
    g = p.groupby(c).skip.agg(["mean", "size"])
    ctx[c] = {str(k): [round(v["mean"], 4), int(v["size"])] for k, v in g.iterrows() if v["size"] >= 300}
R["skip_context"] = ctx
R["skip_hour"] = hs.round(4).to_dict()
R["skip_session_pos"] = sp.round(4).to_dict()
R["skip_familiarity"] = fam.round(4).to_dict()

# ---------------------------------------------------------------- 7. skip model
p["rs"] = p.reason_start.where(p.reason_start.isin(["trackdone", "fwdbtn", "clickrow", "backbtn", "playbtn", "remote", "appload"]), "other")
p["log_track_prior"] = np.log1p(p.track_prior_plays)
p["log_artist_prior"] = np.log1p(p.artist_prior_plays)
p["log_days_known"] = np.log1p(p.days_since_first_play.clip(lower=0))
p["log_session_pos"] = np.log1p(p.session_pos)
p["hour_sin"], p["hour_cos"] = np.sin(2 * np.pi * p.hour / 24), np.cos(2 * np.pi * p.hour / 24)
p["night"] = p.hour.isin([0, 1, 2, 3, 4]).astype(int)
p["t_years"] = (p.start_utc - pd.Timestamp("2016-01-01", tz="UTC")).dt.days / 365.25
dummies = pd.get_dummies(p[["platform_group", "region", "rs"]].astype(str), drop_first=False, dtype=float)
dummies = dummies.drop(columns=["platform_group_phone", "region_US", "rs_trackdone"], errors="ignore")
prev = pd.get_dummies(p.prev_skip.map({-1: "session_start", 0: "prev_listened", 1: "prev_skipped"}), prefix="prev", dtype=float).drop(columns="prev_prev_listened")
CTX = ["shuffle", "offline", "weekend", "night", "hour_sin", "hour_cos", "log_session_pos", "log_track_prior", "log_artist_prior",
       "log_days_known", "t_years"]
Xdf = pd.concat([p[CTX].astype(float), dummies, prev], axis=1)
for a in AUD:  # audio: mean-impute + missing indicator for linear models; trees get NaN directly
    Xdf[a] = p[a]
Xdf["has_features"] = p.has_features.astype(float)
Xdf["is_predicted"] = p.is_predicted.astype(float)
FEATS = list(Xdf.columns)
cut = pd.Timestamp("2025-07-01", tz="UTC")
tr, te = (p.start_utc < cut).to_numpy(), (p.start_utc >= cut).to_numpy()
y = p.skip.to_numpy()
X_nan = Xdf.to_numpy(float)
X_imp = Xdf.copy()
for a in AUD:
    X_imp[a] = X_imp[a].fillna(X_imp.loc[tr, a].mean())
X_imp = X_imp.to_numpy(float)
R["model"] = {"n_train": int(tr.sum()), "n_test": int(te.sum()), "train_skip": float(y[tr].mean()), "test_skip": float(y[te].mean()),
              "features": FEATS}
print(f"train {tr.sum():,}  test {te.sum():,}  skip train {y[tr].mean():.3f} test {y[te].mean():.3f}")

# 7a. logistic regression with inference (Newton-Raphson MLE, Fisher SEs) on standardized features
mu, sd = X_imp[tr].mean(0), X_imp[tr].std(0) + 1e-12
Z = (X_imp - mu) / sd
def newton(Zt, yt, iters=40):
    Xc = np.column_stack([np.ones(len(Zt)), Zt]); b = np.zeros(Xc.shape[1])
    for _ in range(iters):
        pr = 1 / (1 + np.exp(-Xc @ b)); W = pr * (1 - pr)
        H = Xc.T @ (Xc * W[:, None]) + 1e-8 * np.eye(len(b))
        step = np.linalg.solve(H, Xc.T @ (yt - pr)); b += step
        if np.abs(step).max() < 1e-9: break
    return b, np.sqrt(np.diag(np.linalg.inv(H)))
b, se = newton(Z[tr], y[tr])
zv = b / se
logit_tab = pd.DataFrame({"term": ["(intercept)"] + FEATS, "coef": b, "se": se, "p": 2 * stats.norm.sf(np.abs(zv)),
                          "odds_ratio": np.exp(b), "or_lo": np.exp(b - 1.96 * se), "or_hi": np.exp(b + 1.96 * se)})
s_lr = 1 / (1 + np.exp(-(np.column_stack([np.ones(te.sum()), Z[te]]) @ b)))

# 7b. lasso logistic (C picked on the last 6 months of training data)
val = tr & (p.start_utc >= pd.Timestamp("2025-01-01", tz="UTC")).to_numpy()
fit_ = tr & ~val
best = None
for C in [0.001, 0.003, 0.01, 0.03, 0.1, 1]:
    m_ = LogisticRegression(l1_ratio=1, solver="saga", C=C, max_iter=300).fit(Z[fit_], y[fit_])
    a_ = roc_auc_score(y[val], m_.predict_proba(Z[val])[:, 1])
    if best is None or a_ > best[1]: best = (C, a_)
lasso = LogisticRegression(l1_ratio=1, solver="saga", C=best[0], max_iter=500).fit(Z[tr], y[tr])
lasso_zero = [f for f, c in zip(FEATS, lasso.coef_[0]) if abs(c) < 1e-6]

# 7c. gradient boosting (tuned on the same validation window)
gbest = None
for lr_ in [0.05, 0.1]:
    for leaves in [31, 63]:
        g_ = HistGradientBoostingClassifier(learning_rate=lr_, max_leaf_nodes=leaves, max_iter=400, early_stopping=True,
                                            validation_fraction=0.1, random_state=SEED).fit(X_nan[fit_], y[fit_])
        a_ = roc_auc_score(y[val], g_.predict_proba(X_nan[val])[:, 1])
        if gbest is None or a_ > gbest[2]: gbest = (lr_, leaves, a_)
hgb = HistGradientBoostingClassifier(learning_rate=gbest[0], max_leaf_nodes=gbest[1], max_iter=400, early_stopping=True,
                                     validation_fraction=0.1, random_state=SEED).fit(X_nan[tr], y[tr])
rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=20, max_features=0.3, max_samples=0.3, n_jobs=-1,
                            random_state=SEED).fit(X_imp[tr], y[tr])
rng = np.random.default_rng(SEED)
sub = rng.choice(np.where(tr)[0], 60000, replace=False)
mlp = make_pipeline(StandardScaler(), MLPClassifier((32, 16), alpha=1e-3, max_iter=200, early_stopping=True,
                                                    random_state=SEED)).fit(X_imp[sub], y[sub])
# baselines
base_prev = np.where(p.prev_skip.to_numpy()[te] == 1, 0.7, np.where(p.prev_skip.to_numpy()[te] == 0, 0.15, 0.25))
scores = {"Logistic regression": s_lr, "Lasso logistic": lasso.predict_proba(Z[te])[:, 1],
          "Random forest": rf.predict_proba(X_imp[te])[:, 1], "Gradient boosting": hgb.predict_proba(X_nan[te])[:, 1],
          "Neural net (MLP)": mlp.predict_proba(X_imp[te])[:, 1], "Baseline: previous song skipped?": base_prev}
rows = []
for k, s in scores.items():
    s = np.clip(s, 1e-6, 1 - 1e-6)
    rows.append({"model": k, "test_auc": roc_auc_score(y[te], s), "log_loss": log_loss(y[te], s), "brier": brier_score_loss(y[te], s),
                 "accuracy": float(((s > .5) == y[te]).mean())})
res = pd.DataFrame(rows).sort_values("test_auc", ascending=False)
R["model"].update({"results": res.round(4).to_dict("records"), "lasso_C": best[0], "lasso_zeroed": lasso_zero,
                   "hgb_params": {"learning_rate": gbest[0], "max_leaf_nodes": gbest[1]},
                   "logit": logit_tab.round(4).to_dict("records")})
print(res.round(3).to_string(index=False))

# ROC + calibration
fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
for k, c in zip(["Gradient boosting", "Random forest", "Logistic regression", "Neural net (MLP)", "Baseline: previous song skipped?"],
                [C1, C4, C2, "#9b59b6", C3]):
    fpr, tpr, _ = roc_curve(y[te], scores[k])
    axs[0].plot(fpr, tpr, c=c, lw=1.8, label=f"{k} ({res.set_index('model').test_auc[k]:.3f})")
axs[0].plot([0, 1], [0, 1], "--", c=C3, lw=1); axs[0].set(xlabel="False positive rate", ylabel="True positive rate", title="Out-of-time test ROC (Jul 2025 to Dec 2026)")
axs[0].legend(fontsize=7.5, frameon=False, loc="lower right")
for k, c in [("Gradient boosting", C1), ("Logistic regression", C2)]:
    fy, fx = calibration_curve(y[te], scores[k], n_bins=12, strategy="quantile")
    axs[1].plot(fx, fy, "o-", c=c, ms=3, label=k)
axs[1].plot([0, 1], [0, 1], "--", c=C3, lw=1); axs[1].set(xlabel="Predicted skip probability", ylabel="Observed skip rate", title="Calibration")
axs[1].legend(frameon=False, fontsize=8)
save(fig, "fig_skip_roc_calibration")

# odds ratio forest plot
t = logit_tab.iloc[1:].copy()
t = t[~t.term.isin(["has_features"])].sort_values("odds_ratio")
t["term"] = t.term.map(nice)
fig, ax = plt.subplots(figsize=(7.4, 8.6))
col = [C2 if v < 0.05 else C3 for v in t.p]
ax.errorbar(t.odds_ratio, t.term, xerr=[t.odds_ratio - t.or_lo, t.or_hi - t.odds_ratio], fmt="none", ecolor=col, lw=1.3)
ax.scatter(t.odds_ratio, t.term, c=col, s=16, zorder=3); ax.axvline(1, c="k", lw=.8); ax.set_xscale("log")
ax.set(xlabel="Odds ratio per 1 SD (or vs reference level), 95% CI", title="What makes me skip: logistic regression")
plt.setp(ax.get_yticklabels(), fontsize=9)
save(fig, "fig_skip_odds")

# permutation importance (gradient boosting) on a test sample
ts = rng.choice(np.where(te)[0], 20000, replace=False)
pi = permutation_importance(hgb, X_nan[ts], y[ts], scoring="roc_auc", n_repeats=5, random_state=SEED)
imp = pd.Series(pi.importances_mean, index=[nice(c) for c in FEATS]).sort_values().tail(15)
fig, ax = plt.subplots(figsize=(7.2, 4.8))
ax.barh(imp.index, imp.values, color=C1); ax.set(xlabel="Drop in test AUC when shuffled", title="Gradient boosting: top 15 features")
save(fig, "fig_skip_importance")
R["model"]["importance"] = imp[::-1].round(4).to_dict()

# partial dependence for a few interpretable features
pd_feats = ["log_session_pos", "log_track_prior", "energy", "hour_sin"]
fig, axs = plt.subplots(1, 3, figsize=(12, 3.4))
pool = np.where(tr)[0]
Xs = X_nan[rng.choice(pool, 8000, replace=False)]
Xf = X_nan[rng.choice(pool[p.has_features.to_numpy()[pool] == 1], 8000, replace=False)]
for ax, (fname, lab_, tf, XX) in zip(axs, [("log_session_pos", "Song number in session", np.expm1, Xs),
                                           ("log_track_prior", "Times played before", np.expm1, Xs),
                                           ("energy", "Energy", lambda v: v, Xf)]):
    j = FEATS.index(fname)
    r_ = partial_dependence(hgb, XX, [j], grid_resolution=25, kind="average", method="brute",
                            response_method="predict_proba", percentiles=(0.02, 0.98))
    xs = tf(r_["grid_values"][0]); ax.plot(xs, r_["average"][0], c=C1, lw=2)
    ax.set(xlabel=lab_, ylabel="Predicted skip probability", title=f"Partial dependence: {lab_.lower()}")
    if fname != "energy": ax.set_xscale("symlog")
save(fig, "fig_skip_partial_dependence")

# monthly AUC on the test period
mm = p.loc[te, "ym"].to_numpy()
mon = pd.DataFrame({"ym": mm, "y": y[te], "s": scores["Gradient boosting"]}).groupby("ym").apply(
    lambda g: roc_auc_score(g.y, g.s) if g.y.nunique() > 1 else np.nan)
R["model"]["monthly_auc"] = {str(k.date()): round(float(v), 4) for k, v in mon.items()}

json.dump(R, open(f"{OUT}/listening.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print("done")
