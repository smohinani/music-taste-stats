"""Clean the Tune My Music export into analysis-ready tables.

Inputs : My Spotify Library.csv
Outputs: data/tracks.csv               one row per unique track
         data/playlist_membership.csv  track x playlist 0/1 matrix
         data/playlists.csv            playlist name -> column name, size
"""
import re
import pandas as pd

raw = pd.read_csv("My Spotify Library.csv", encoding="utf-8-sig")
raw.columns = ["track_name", "artist_name", "album", "playlist", "type", "isrc", "track_id"]

# Keep songs only (drop the saved-album and followed-artist rows)
songs = raw[raw["type"].isin(["Favorite", "Playlist"])].copy()

# ISRC characters 6-7 give a two-digit registration year (rough release-year proxy)
yy = pd.to_numeric(songs["isrc"].str[5:7], errors="coerce")
songs["isrc_year"] = yy.where(yy.isna(), yy.apply(lambda y: 2000 + y if y <= 26 else 1900 + y))

# Short snake_case column names for each playlist
def slug(name):
    s = re.sub(r"[^0-9a-zA-Z]+", "_", name).strip("_").lower()
    return "pl_" + (s or "unnamed")

pl = (songs.groupby("playlist")["track_id"].nunique()
      .rename("n_tracks").reset_index().sort_values("n_tracks", ascending=False))
pl["column"] = pl["playlist"].map(slug)
# Make duplicate slugs unique (e.g. emoji-only names)
pl["column"] = pl["column"] + pl.groupby("column").cumcount().map(lambda i: "" if i == 0 else f"_{i+1}")
pl.to_csv("data/playlists.csv", index=False)
songs = songs.merge(pl[["playlist", "column"]], on="playlist")

# Track x playlist membership matrix
member = (pd.crosstab(songs["track_id"], songs["column"]) > 0).astype(int)
member = member[pl["column"]]  # largest playlists first
member.reset_index().to_csv("data/playlist_membership.csv", index=False)

# One row per unique track
tracks = (songs.sort_values("type")  # 'Favorite' rows first so their metadata wins
          .drop_duplicates("track_id")
          [["track_id", "track_name", "artist_name", "album", "isrc", "isrc_year"]]
          .set_index("track_id"))
tracks["liked"] = member.get("pl_favorite_songs", 0)
tracks["n_playlists"] = member.drop(columns="pl_favorite_songs", errors="ignore").sum(axis=1)
tracks.reset_index().to_csv("data/tracks.csv", index=False)

print(f"tracks: {len(tracks)}  playlists: {len(pl)}  liked: {int(tracks.liked.sum())}")
print(f"isrc_year missing: {tracks.isrc_year.isna().sum()}  range: {tracks.isrc_year.min():.0f}-{tracks.isrc_year.max():.0f}")
