"""Compute your own audio features from Spotify's 30-second preview clips.

Run this ON YOUR MAC (it needs internet), from the Spotify Project folder:
    pip install soundfile          # decodes mp3 (or have ffmpeg installed: brew install ffmpeg)
    python3 scripts/06_preview_features.py              # all tracks
    python3 scripts/06_preview_features.py --limit 50   # quick test first

Input : data/tracks_features.csv  (needs the preview_url column from 05_merge_exportify.py)
Output: data/preview_features.csv (one row per track; the run can be stopped and restarted, finished
        tracks are skipped). Clips are cached in raw/previews/ so re-runs do not download again.

Features (numpy/scipy only, no librosa needed), computed on mono audio at 22,050 Hz:
  rms_mean, rms_std, loudness_db          overall loudness and dynamics (energy proxies)
  centroid_mean, rolloff_mean, bandwidth_mean, flatness_mean, zcr_mean   brightness / noisiness
  onset_mean, onset_std, tempo_bpm, pulse_clarity                        rhythm (danceability proxies)
  percussive_share                         share of energy in percussive vs harmonic parts (HPSS)
  key, mode_major, key_strength            Krumhansl key estimate from chroma
  chroma_0..11, mfcc_1..13 (means)         timbre and pitch content
"""
import argparse
import io
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy.fft import dct
from scipy.ndimage import median_filter

SR = 22050
N_FFT = 2048
HOP = 512
OUT = "data/preview_features.csv"
CACHE = "raw/previews"

# ------------------------------------------------------------------ audio loading
def decode(mp3_bytes):
    """mp3 bytes -> mono float32 at SR. Tries soundfile, then ffmpeg, then librosa."""
    try:
        import soundfile as sf
        y, sr = sf.read(io.BytesIO(mp3_bytes), dtype="float32", always_2d=True)
        y = y.mean(axis=1)
        if sr != SR:
            from scipy.signal import resample_poly
            g = np.gcd(sr, SR)
            y = resample_poly(y, SR // g, sr // g).astype(np.float32)
        return y
    except Exception:
        pass
    if shutil.which("ffmpeg"):
        p = subprocess.run(["ffmpeg", "-v", "quiet", "-i", "pipe:0", "-ac", "1", "-ar", str(SR), "-f", "f32le", "pipe:1"],
                           input=mp3_bytes, capture_output=True, check=True)
        return np.frombuffer(p.stdout, dtype=np.float32)
    import librosa
    y, _ = librosa.load(io.BytesIO(mp3_bytes), sr=SR, mono=True)
    return y

def fetch(track_id, url):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"{track_id}.mp3")
    if os.path.exists(path) and os.path.getsize(path) > 10_000:
        return open(path, "rb").read()
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            data = urllib.request.urlopen(req, timeout=20).read()
            open(path, "wb").write(data)
            return data
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("download failed")

# ------------------------------------------------------------------ feature helpers
def stft_mag(y):
    win = np.hanning(N_FFT).astype(np.float32)
    n = 1 + (len(y) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n)[:, None]
    frames = y[idx] * win
    return np.abs(np.fft.rfft(frames, axis=1)).T  # (freq, time)

def mel_filterbank(n_mels=40, fmin=30, fmax=SR / 2):
    hz2mel = lambda f: 2595 * np.log10(1 + f / 700)
    mel2hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    pts = mel2hz(np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2))
    freqs = np.fft.rfftfreq(N_FFT, 1 / SR)
    fb = np.zeros((n_mels, len(freqs)))
    for i in range(n_mels):
        l, c, r = pts[i], pts[i + 1], pts[i + 2]
        fb[i] = np.clip(np.minimum((freqs - l) / (c - l), (r - freqs) / (r - c)), 0, None)
    return fb

MEL = mel_filterbank()
FREQS = np.fft.rfftfreq(N_FFT, 1 / SR)
# Krumhansl-Kessler key profiles
MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

def chroma(S):
    valid = (FREQS > 55) & (FREQS < 4200)
    pc = (np.round(12 * np.log2(FREQS[valid] / 440.0)) + 9) % 12  # 0 = C
    C = np.zeros((12, S.shape[1]))
    P = S[valid] ** 2
    for k in range(12):
        C[k] = P[pc == k].sum(axis=0)
    c = C.mean(axis=1)
    return c / (c.sum() + 1e-12)

def key_estimate(c):
    best = (-2, 0, 0)
    for k in range(12):
        for major, prof in ((1, MAJ), (0, MIN)):
            r = np.corrcoef(c, np.roll(prof, k))[0, 1]
            if r > best[0]:
                best = (r, k, major)
    return best  # (strength, key, major)

def tempo(onset):
    o = onset - onset.mean()
    ac = np.correlate(o, o, mode="full")[len(o) - 1:]
    ac /= ac[0] + 1e-12
    fps = SR / HOP
    lags = np.arange(len(ac))
    bpm = 60 * fps / np.maximum(lags, 1)
    ok = (bpm >= 60) & (bpm <= 200)
    w = np.exp(-0.5 * (np.log2(bpm / 120) / 1.0) ** 2)  # mild prior toward ~120 BPM
    score = np.where(ok, ac * w, -np.inf)
    i = int(np.argmax(score))
    lag = float(i)
    if 0 < i < len(ac) - 1:  # parabolic interpolation between frames for a finer BPM
        a, b, c = ac[i - 1], ac[i], ac[i + 1]
        den = a - 2 * b + c
        if den != 0:
            lag = i + 0.5 * (a - c) / den
    return float(60 * fps / lag), float(ac[i])

def features(y):
    y = y[: SR * 30]
    if len(y) < SR * 5:
        raise ValueError("clip too short")
    S = stft_mag(y)
    P = S ** 2
    rms = np.sqrt(P.mean(axis=0) * 2 / N_FFT)
    tot = S.sum(axis=0) + 1e-12
    centroid = (FREQS[:, None] * S).sum(axis=0) / tot
    bandwidth = np.sqrt(((FREQS[:, None] - centroid) ** 2 * S).sum(axis=0) / tot)
    cum = np.cumsum(S, axis=0)
    rolloff = FREQS[np.argmax(cum >= 0.85 * cum[-1], axis=0)]
    flatness = np.exp(np.log(S + 1e-10).mean(axis=0)) / (S.mean(axis=0) + 1e-10)
    zc = np.abs(np.diff(np.signbit(y).astype(np.int8)))
    zcr = zc[: (len(zc) // HOP) * HOP].reshape(-1, HOP).mean(axis=1)
    mel = np.log(MEL @ P + 1e-10)
    flux = np.maximum(np.diff(mel, axis=1), 0).mean(axis=0)
    bpm, clarity = tempo(flux)
    H = median_filter(S, size=(1, 17))
    Pm = median_filter(S, size=(17, 1))
    perc_share = float((Pm ** 2).sum() / ((Pm ** 2).sum() + (H ** 2).sum() + 1e-12))
    c = chroma(S)
    strength, key, major = key_estimate(c)
    mfcc = dct(mel, type=2, axis=0, norm="ortho")[1:14].mean(axis=1)
    f = {"rms_mean": rms.mean(), "rms_std": rms.std(), "loudness_db": 20 * np.log10(rms.mean() + 1e-9),
         "centroid_mean": centroid.mean(), "rolloff_mean": rolloff.mean(), "bandwidth_mean": bandwidth.mean(),
         "flatness_mean": flatness.mean(), "zcr_mean": zcr.mean(), "onset_mean": flux.mean(), "onset_std": flux.std(),
         "tempo_bpm": bpm, "pulse_clarity": clarity, "percussive_share": perc_share,
         "key": key, "mode_major": major, "key_strength": strength}
    f.update({f"chroma_{i}": v for i, v in enumerate(c)})
    f.update({f"mfcc_{i + 1}": v for i, v in enumerate(mfcc)})
    return {k: float(v) for k, v in f.items()}

def work(args):
    tid, url = args
    try:
        return {"track_id": tid, **features(decode(fetch(tid, url))), "error": ""}
    except Exception as e:
        return {"track_id": tid, "error": f"{type(e).__name__}: {e}"[:200]}

# ------------------------------------------------------------------ main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    t = pd.read_csv("data/tracks_features.csv", usecols=["track_id", "preview_url"]).dropna()
    done = set()
    if os.path.exists(OUT):
        prev = pd.read_csv(OUT)
        done = set(prev.loc[prev.error.fillna("") == "", "track_id"])
    todo = t[~t.track_id.isin(done)]
    if a.limit:
        todo = todo.head(a.limit)
    print(f"{len(done)} already done, {len(todo)} to process with {a.workers} workers", flush=True)
    results, n_ok, t0 = [], 0, time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(work, (r.track_id, r.preview_url)) for r in todo.itertuples()]
        for i, fu in enumerate(as_completed(futs), 1):
            r = fu.result()
            results.append(r)
            n_ok += r["error"] == ""
            if i % 100 == 0 or i == len(futs):
                df = pd.DataFrame(results)
                if os.path.exists(OUT):
                    old = pd.read_csv(OUT)
                    df = pd.concat([old[~old.track_id.isin(df.track_id)], df], ignore_index=True)
                df.to_csv(OUT, index=False)
                results = []
                print(f"  {i}/{len(futs)}  ok {n_ok}  {time.time() - t0:.0f}s", flush=True)
    if results:
        pd.DataFrame(results).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
    f = pd.read_csv(OUT)
    errs = f.error.fillna("") != ""
    print(f"done: {(~errs).sum()} tracks with features, {errs.sum()} errors -> {OUT}")
    if errs.any():
        print(f.loc[errs, "error"].value_counts().head(5).to_string())
