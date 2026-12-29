# Music Taste Stats

A statistical and machine learning profile of my Spotify library: 4,558 tracks across Liked Songs and 31 playlists. The project applies the methods from UCSB PSTAT 131 (Statistical Machine Learning) and UCLA CS97 (Machine Learning in Python) to a dataset I care about.

**Live site: [smohinani.github.io/music-taste-stats](https://smohinani.github.io/music-taste-stats/)**
- **[Listening report](https://smohinani.github.io/music-taste-stats/results/listening/report_listening.html)**: ten years of streaming history (200,973 plays) and a skip-prediction model
- **[Library report](https://smohinani.github.io/music-taste-stats/results/report.html)**: what is in my library and what makes a song "liked"

## Headline findings

### Library

- **My taste has moved toward ambient and acoustic music.** Songs released 2024 to 2026 average energy 0.36 and acousticness 0.62, against 0.73 and 0.16 for 2010 to 2012 releases.
- **Ambient and Liked Songs are separate worlds.** None of the roughly 1,000 ambient tracks are in Liked Songs.
- **What makes a song "liked" is stable across both versions of the analysis.** Liked songs are newer (odds ratio 1.84 per standard deviation of release year), lower energy (0.64), more acoustic (1.26) and more vocal. A plain logistic regression does almost as well as random forests and boosting, so the relationship is close to linear.
- **Workout playlists are about loudness, not tempo.** Tempo and energy add nothing once loudness is in the model.
- **Playlist style is recognisable from sound.** A random forest identifies the playlist group 78% of the time against a 52% baseline.

### Listening history (2016 to 2026)

- **6,270 hours across 200,973 plays.** Listening grew from 20 hours in 2016 to 1,259 in 2025, and moved from Hong Kong (over 92% of listening through 2020) to the US (Hong Kong under 6% every year since 2022).
- **From replaying to exploring.** My top 50 songs took 87% of listening time in 2016 and 8% in 2026.
- **Skips are about momentum, not the song.** After skipping the previous song, the odds of skipping again are 2.7 times higher than after a song finished. Audio features add almost nothing once context is known.
- **Device matters.** I skip 18% of songs on a speaker or cast device and 48% on my phone.
- **Songs burn out.** Skip probability is lowest at about 10 to 25 previous plays and rises steeply past 50.
- **Skip model.** Trained on plays up to June 2025 and tested on July 2025 to December 2026: random forest AUC 0.747, logistic regression 0.736, against 0.710 for the rule "did I skip the previous song?".

## Data

| Source | What it provides |
|---|---|
| Tune My Music export | Library: every track in Liked Songs and my playlists |
| Exportify | Date added, artist genres, popularity, release date, 30-second preview clip links |
| Kaggle "Spotify 1.2M+ Songs" and Hugging Face "Spotify Tracks Dataset" | Real Spotify audio features for 1,715 tracks |
| My own clip analysis | Audio features for the other ~2,800 tracks |
| Spotify Extended Streaming History | Every play since 2016: time, device, country, how it started and ended (IP addresses are dropped on load) |

Spotify stopped giving new developer apps access to its audio-features endpoint in November 2024, and both public datasets predate that, so songs from about 2022 onward had no features. To fill the gap, `06_preview_features.py` downloads each preview clip and measures tempo, loudness, brightness, rhythm, percussiveness, key and timbre using only numpy and scipy (short-time Fourier transform, mel filterbank, MFCCs, median-filter harmonic/percussive separation, Krumhansl key profiles, onset autocorrelation for tempo). `07_impute_features.py` then learns the mapping from clip features to Spotify's features on the 1,714 tracks that have both and predicts the rest. Cross-validated R² is 0.55 to 0.62 for acousticness, energy, danceability and loudness, and lower for valence, speechiness, instrumentalness, tempo and liveness. Every model includes an indicator for predicted features.

The `data/public/` folder contains the cleaned, merged track table and playlist membership matrix. Playlists shared with friends are relabelled `friend_blend`, and raw exports, the public datasets and audio clips are not included.

## Methods

**Supervised (Liked vs not, Workout vs rest, six-way playlist style).** Stratified 75/25 train/test split, hyperparameters tuned with 5-fold cross-validation on the training set.

- Logistic regression: Newton-Raphson MLE with Fisher-information standard errors, checked against 400 bootstrap resamples and against batch gradient descent written from scratch
- Ridge, lasso and elastic-net logistic regression, with the lasso coefficient path
- LDA and QDA (with regularisation), multinomial logistic regression
- KNN with the training and test error curve across K (bias-variance tradeoff)
- Decision tree with cost-complexity pruning, bagging, random forest (out-of-bag error), gradient boosting
- Linear and RBF support vector machines, a small neural network (MLP)
- Permutation importance for the best model

**Unsupervised.** PCA (scree plot and biplot), k-means with elbow and silhouette, Ward hierarchical clustering, and adjusted Rand index against the playlist labels.

**Robustness.** The Liked Songs model is refit without the ambient playlist to check that the findings do not depend on it. They do not.

## Reproducing

Python 3.11+ with pandas, numpy, scipy, scikit-learn and matplotlib (plus `soundfile` or `ffmpeg` for step 06).

```bash
python3 scripts/01_prepare_library.py     # clean the Tune My Music export
python3 scripts/02_join_features.py       # join Kaggle and Hugging Face audio features
python3 scripts/05_merge_exportify.py     # merge Exportify metadata
python3 scripts/06_preview_features.py    # download preview clips and compute audio features
python3 scripts/07_impute_features.py     # predict Spotify-style features for newer tracks
python3 scripts/03_ml_suite.py            # all models, figures and results.json
python3 scripts/04_build_report.py        # results/report.html
python3 scripts/08_prepare_streaming.py   # clean the streaming history into data/plays.csv.gz
python3 scripts/09_listening_and_skips.py # listening analysis and skip model
python3 scripts/10_listening_report.py    # results/listening/report_listening.html
```

Steps 01 to 07 need your own exports in `raw/` (see each script's header). To run steps 03 and 04 on the published data, copy the two files in `data/public/` into `data/` first.

The skip label counts a play as skipped when I pressed next or back, or stopped it within 30 seconds, because Spotify's own skipped flag is empty before 2022. The play-level data itself is not published.

## Next

- Session-level model: how long a listening session will last
- Sequence models on the order of songs within a session
- Whether saving a song to Liked Songs changes how often I skip it
