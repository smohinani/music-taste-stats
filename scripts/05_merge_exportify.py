"""Merge the Exportify export (raw/exportify/*.csv) into the track tables.

Outputs
  data/exportify_long.csv    one row per (track, playlist) with the date it was added
  data/tracks_all.csv        one row per unique track across ALL Exportify playlists (incl. Spotify-made
                             ones like Your Top Songs 2026), with popularity, genres, release date,
                             label, preview URL and date-added fields
  data/tracks_features.csv   updated in place: same rows as before plus the new columns
Notes
  * Spotify-made playlists report 1970-01-01 as "added at"; those are treated as missing.
  * Liked Songs dates only go back to 2024 (library re-saved then), so earlier dates are unknown.
"""
import glob
import os
import pandas as pd

rows = []
for f in sorted(glob.glob("raw/exportify/*.csv")):
    x = pd.read_csv(f, dtype=str)
    if x.empty:
        continue
    x["playlist"] = os.path.splitext(os.path.basename(f))[0]
    rows.append(x)
a = pd.concat(rows, ignore_index=True)
a = a[a["Track URI"].str.startswith("spotify:track:", na=False)].copy()
a["track_id"] = a["Track URI"].str.replace("spotify:track:", "", regex=False)
a["added_at"] = pd.to_datetime(a["Added At"], errors="coerce", utc=True)
a.loc[a.added_at.dt.year < 2000, "added_at"] = pd.NaT
a["popularity"] = pd.to_numeric(a["Popularity"], errors="coerce")

long = a[["track_id", "playlist", "added_at", "Added By"]].rename(columns={"Added By": "added_by"})
long.to_csv("data/exportify_long.csv", index=False)

g = a.groupby("track_id")
liked = a[a.playlist == "liked"].groupby("track_id").added_at.min()
tracks_all = pd.DataFrame({
    "track_name": g["Track Name"].first(),
    "artist_names": g["Artist Name(s)"].first(),
    "album": g["Album Name"].first(),
    "album_release_date": g["Album Release Date"].first(),
    "popularity": g.popularity.max(),
    "explicit_x": g["Explicit"].first(),
    "artist_genres": g["Artist Genres"].first(),
    "label": g["Label"].first(),
    "preview_url": g["Track Preview URL"].first(),
    "first_added_at": g.added_at.min(),
    "liked_added_at": liked,
    "n_playlists_exportify": g.playlist.nunique(),
    "playlists": g.playlist.apply(lambda s: "|".join(sorted(set(s)))),
})
tracks_all["release_year_album"] = pd.to_numeric(tracks_all.album_release_date.str[:4], errors="coerce")
tracks_all["primary_genre"] = tracks_all.artist_genres.str.split(",").str[0].str.strip()
tracks_all.index.name = "track_id"
tracks_all.reset_index().to_csv("data/tracks_all.csv", index=False)

tf = pd.read_csv("data/tracks_features.csv")
new_cols = ["popularity", "artist_genres", "primary_genre", "label", "album_release_date", "release_year_album",
            "preview_url", "first_added_at", "liked_added_at", "playlists"]
tf = tf.drop(columns=[c for c in new_cols if c in tf.columns])
tf = tf.merge(tracks_all[new_cols], left_on="track_id", right_index=True, how="left")
tf.to_csv("data/tracks_features.csv", index=False)

m = tf.popularity.notna()
print(f"exportify rows {len(a)}, unique tracks {len(tracks_all)}")
print(f"tracks_features: {len(tf)} rows, matched to Exportify {m.sum()} ({m.mean():.1%})")
print(f"  with genre {tf.artist_genres.notna().mean():.1%}, preview URL {tf.preview_url.notna().mean():.1%}, "
      f"first_added_at {tf.first_added_at.notna().mean():.1%}, liked_added_at {tf.liked_added_at.notna().sum()}")
no_feat = tf.match_source.isna()
print(f"  tracks WITHOUT audio features: {no_feat.sum()}; of those with genre {tf.loc[no_feat,'artist_genres'].notna().mean():.1%}, "
      f"with preview {tf.loc[no_feat,'preview_url'].notna().mean():.1%}")
