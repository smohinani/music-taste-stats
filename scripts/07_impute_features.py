"""Predict Spotify-style audio features for tracks that have none, from your own preview-clip features.

Run after 06_preview_features.py:   python3 scripts/07_impute_features.py
Learns  clip features (06) -> Spotify features (Kaggle/HF)  on the tracks that have both, checks accuracy
with 5-fold cross-validation, then fills in the tracks that are missing Spotify features.

Outputs
  data/tracks_features_full.csv   tracks_features.csv plus filled-in features; column feature_source says
                                  'spotify' (real) or 'predicted' (from clips)
  results/imputation_quality.csv  cross-validated R^2 per feature for ridge and random forest
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TARGETS = ["danceability", "energy", "loudness", "speechiness", "acousticness", "instrumentalness",
           "liveness", "valence", "tempo"]

t = pd.read_csv("data/tracks_features.csv")
p = pd.read_csv("data/preview_features.csv")
p = p[p.error.fillna("") == ""].drop(columns="error")
p = p.rename(columns={c: f"clip_{c}" for c in p.columns if c != "track_id"})  # avoid clashes (e.g. key)
X_cols = [c for c in p.columns if c != "track_id"]
d = t.merge(p, on="track_id", how="left")
have_clip = d[X_cols].notna().all(axis=1)
have_spot = d.match_source.notna()
train = d[have_clip & have_spot]
fill = d[have_clip & ~have_spot]
print(f"train on {len(train)} tracks with both, fill {len(fill)} tracks with clips only")

X = train[X_cols].to_numpy(float)
cv = KFold(5, shuffle=True, random_state=131)
rows, preds = [], {}
for tgt in TARGETS:
    y = train[tgt].astype(float).to_numpy()
    ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20)))
    rf = RandomForestRegressor(n_estimators=400, min_samples_leaf=3, max_features=0.33, n_jobs=-1, random_state=131)
    r2 = {name: r2_score(y, cross_val_predict(m, X, y, cv=cv)) for name, m in (("ridge", ridge), ("rf", rf))}
    best = max(r2, key=r2.get)
    model = (rf if best == "rf" else ridge).fit(X, y)
    preds[tgt] = model.predict(fill[X_cols].to_numpy(float)) if len(fill) else []
    rows.append({"feature": tgt, "r2_ridge": r2["ridge"], "r2_rf": r2["rf"], "used": best})
    print(f"  {tgt:<17} CV R^2  ridge {r2['ridge']:.2f}   rf {r2['rf']:.2f}")

q = pd.DataFrame(rows)
q.to_csv("results/imputation_quality.csv", index=False)
out = d[t.columns.tolist() + X_cols].copy()
out["feature_source"] = np.where(have_spot, "spotify", np.where(have_clip, "predicted", "none"))
for tgt in TARGETS:
    if len(fill):
        out.loc[fill.index, tgt] = preds[tgt]
out.to_csv("data/tracks_features_full.csv", index=False)
print(out.feature_source.value_counts().to_string())
print("Treat predicted features with R^2 below about 0.3 as rough; the clip features themselves are also usable directly.")
