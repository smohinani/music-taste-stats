"""Clean Spotify's Extended Streaming History into one play-level table.

Input : raw/streaming_history/Streaming_History_Audio_*.json   (Spotify data download)
Output: data/plays.csv.gz   one row per music play (podcasts/audiobooks dropped). IP addresses are
        dropped immediately and never written anywhere.
Columns added
  start_utc / local time   Spotify's ts is when a play ENDED; start = ts - ms_played. Local time uses
                           the connection country (US -> Los Angeles, HK -> Hong Kong, GB -> London ...;
                           'ZZ' = unknown, mapped to Hong Kong up to 2020 and Los Angeles after).
  skip                     Spotify's own skipped flag (1/0)
  session_id, session_pos  a new session starts after a 30+ minute gap
  prev_skip                whether the previous play in the same session was skipped (-1 = first play)
  track_prior_plays, artist_prior_plays, days_since_first_play   familiarity, using past plays only
  platform_group           phone / desktop / speaker-cast / other
"""
import glob
import json
import numpy as np
import pandas as pd

KEEP = ["ts", "platform", "ms_played", "conn_country", "master_metadata_track_name",
        "master_metadata_album_artist_name", "master_metadata_album_album_name", "spotify_track_uri",
        "reason_start", "reason_end", "shuffle", "skipped", "offline", "incognito_mode"]
rows = []
for f in sorted(glob.glob("raw/streaming_history/Streaming_History_Audio_*.json")):
    for r in json.load(open(f)):
        if r.get("spotify_track_uri"):
            rows.append({k: r.get(k) for k in KEEP})
p = pd.DataFrame(rows).rename(columns={"master_metadata_track_name": "track_name",
                                       "master_metadata_album_artist_name": "artist",
                                       "master_metadata_album_album_name": "album"})
p["track_id"] = p.spotify_track_uri.str.replace("spotify:track:", "", regex=False)
p["end_utc"] = pd.to_datetime(p.ts, utc=True)
p["start_utc"] = p.end_utc - pd.to_timedelta(p.ms_played, unit="ms")
p = p.sort_values("start_utc").reset_index(drop=True)

TZ = {"US": "America/Los_Angeles", "HK": "Asia/Hong_Kong", "GB": "Europe/London", "SG": "Asia/Singapore",
      "NL": "Europe/Amsterdam", "NZ": "Pacific/Auckland", "BE": "Europe/Brussels", "JP": "Asia/Tokyo",
      "FJ": "Pacific/Fiji", "ES": "Europe/Madrid", "IE": "Europe/Dublin", "FR": "Europe/Paris",
      "IT": "Europe/Rome", "CA": "America/Toronto", "MX": "America/Mexico_City", "TH": "Asia/Bangkok",
      "AU": "Australia/Sydney", "DE": "Europe/Berlin", "CH": "Europe/Zurich", "PT": "Europe/Lisbon"}
cc = p.conn_country.fillna("ZZ")
cc = np.where(cc == "ZZ", np.where(p.start_utc.dt.year <= 2020, "HK", "US"), cc)
p["country"] = cc
p["tz"] = pd.Series(cc).map(TZ).fillna("UTC").to_numpy()
local = pd.Series(pd.NaT, index=p.index, dtype="datetime64[ns]")
for tz, idx in p.groupby("tz").groups.items():
    local.loc[idx] = p.loc[idx, "start_utc"].dt.tz_convert(tz).dt.tz_localize(None).to_numpy()
p["local"] = local
p["year"] = p.local.dt.year
p["month"] = p.local.dt.month
p["hour"] = p.local.dt.hour
p["dow"] = p.local.dt.dayofweek
p["weekend"] = (p.dow >= 5).astype(int)

p["skip"] = p.skipped.fillna(False).astype(bool).astype(int)
gap = (p.start_utc - p.end_utc.shift()).dt.total_seconds() / 60
p["session_id"] = (gap.isna() | (gap > 30)).cumsum()
p["session_pos"] = p.groupby("session_id").cumcount()
p["prev_skip"] = p.groupby("session_id").skip.shift().fillna(-1).astype(int)
p["track_prior_plays"] = p.groupby("track_id").cumcount()
p["artist_prior_plays"] = p.groupby("artist").cumcount()
first = p.groupby("track_id").start_utc.transform("min")
p["days_since_first_play"] = (p.start_utc - first).dt.total_seconds() / 86400

pl = p.platform.fillna("").str.lower()
p["platform_group"] = np.select(
    [pl.str.contains("ios|iphone|android"), pl.str.contains("osx|os x|windows|mac|web_player|web player|linux"),
     pl.str.contains("cast|speaker|sonos|tv|echo|alexa|car|partner")],
    ["phone", "desktop", "speaker_cast"], "other")
for c in ["shuffle", "offline", "incognito_mode"]:
    p[c] = p[c].fillna(False).astype(bool).astype(int)

out = p.drop(columns=["ts", "spotify_track_uri", "platform", "skipped", "tz"])
out.to_csv("data/plays.csv.gz", index=False, compression="gzip")
print(f"{len(out):,} plays, {out.track_id.nunique():,} tracks, {out.session_id.nunique():,} sessions, "
      f"skip rate {out.skip.mean():.1%}")
print(out.platform_group.value_counts().to_dict())
print(out.country.value_counts().head(8).to_dict())
