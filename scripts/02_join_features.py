"""Attach audio features to your library from two public datasets.

Inputs : data/tracks.csv
         raw/kaggle_1_2m/tracks_features.csv   (Kaggle, rodolfofigueroa, 1.2M tracks, to ~2020)
         raw/hf_spotify_tracks.csv             (Hugging Face, maharshipandya, 114k tracks, has genre)
Output : data/tracks_features.csv  your tracks + features + match_source column

Match order (first hit wins): Kaggle by ID, HF by ID, Kaggle by name+artist, HF by name+artist.
Name+artist matching catches the same song released under another ID (single vs album, remaster).
"""
import ast
import re
import pandas as pd

FEATS = ["danceability", "energy", "key", "loudness", "mode", "speechiness", "acousticness",
         "instrumentalness", "liveness", "valence", "tempo", "time_signature", "duration_ms", "explicit"]

def norm(s):
    s = str(s).lower()
    s = re.sub(r"\s*[\(\[].*?[\)\]]", "", s)   # drop "(feat. X)", "[Remastered]"
    s = re.sub(r"\s+-\s+.*$", "", s)           # drop " - Bonus Track", " - 2011 Remaster"
    return re.sub(r"[^a-z0-9]", "", s)

def first_artist_kaggle(s):
    try:
        return ast.literal_eval(s)[0]
    except Exception:
        return s

tracks = pd.read_csv("data/tracks.csv")
tracks["key_na"] = tracks.track_name.map(norm) + "|" + tracks.artist_name.astype(str).str.split(",").str[0].map(norm)

kg = pd.read_csv("raw/kaggle_1_2m/tracks_features.csv",
                 usecols=["id", "name", "artists", "year"] + FEATS).rename(columns={"id": "track_id", "year": "release_year"})
kg["key_na"] = kg.name.map(norm) + "|" + kg.artists.map(first_artist_kaggle).map(norm)

hf = pd.read_csv("raw/hf_spotify_tracks.csv")
hf["key_na"] = hf.track_name.map(norm) + "|" + hf.artists.astype(str).str.split(";").str[0].map(norm)
genre = (hf.drop_duplicates("track_id").set_index("track_id").track_genre,
         hf.drop_duplicates("key_na").set_index("key_na").track_genre)

out = tracks.copy()
for c in FEATS + ["release_year"]:
    out[c] = pd.NA
out["match_source"] = pd.NA

def fill(src, on, label):
    global out
    lut = src.drop_duplicates(on).set_index(on)
    todo = out.match_source.isna() & out[on].isin(lut.index)
    cols = [c for c in FEATS + ["release_year"] if c in lut.columns]
    out.loc[todo, cols] = lut.loc[out.loc[todo, on], cols].to_numpy()
    out.loc[todo, "match_source"] = label
    print(f"{label:<22} +{todo.sum()}")

fill(kg, "track_id", "kaggle_id")
fill(hf, "track_id", "hf_id")
fill(kg, "key_na", "kaggle_name_artist")
fill(hf, "key_na", "hf_name_artist")

out["hf_genre"] = out.track_id.map(genre[0]).fillna(out.key_na.map(genre[1]))
out["release_year"] = out.release_year.fillna(out.isrc_year)
out.drop(columns="key_na").to_csv("data/tracks_features.csv", index=False)

m = out.match_source.notna()
print(f"\nmatched {m.sum()} of {len(out)} ({m.mean():.1%});  with HF genre: {out.hf_genre.notna().sum()}")
