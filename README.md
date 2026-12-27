# Contactless heart rate from a 24 GHz radar

This repo takes raw signals from a 24 GHz radar pointed at someone's chest and turns them into a heart rate. Nothing touches the person. I check every number against a clinical ECG, and every result comes from people the models never saw during training.

The short version: the usual radar method (pick the biggest peak in the spectrum) gets within about 6 bpm on average. A small 1-D ResNet-style network trained to read the heartbeat straight from the radar signal brings that down to under 2 bpm. When the system is allowed to skip the 20% of windows it's least sure about, the error drops to about 0.8 bpm.

![Radar heart rate vs ECG for unseen subjects](results/figures/04_radar_vs_ecg_hr.png)

*Each dot is one 10-second window from a person the model never trained on. Blue dots are the windows the system kept, grey dots are the ones it rejected on its own (it never looks at the ECG to decide).*

---

## Results

> ### Headline numbers
> **30 people, 135 recordings, 40,919 ten-second windows. Every number is leave-one-subject-out: train on 29 people, test on the 30th, repeat for all 30.**
>
> | | Classic radar method (spectral peak) | **This project (deep ensemble)** |
> |---|---|---|
> | Mean absolute error, all windows | 6.35 bpm | **1.85 bpm** |
> | Windows within ±5 bpm of the ECG | 75.4% | **92.8%** |
> | "Locked onto a harmonic" errors | 1,633 windows | **114 windows** |
> | Mean absolute error after rejecting the least confident 20% | 3.29 bpm | **0.82 bpm** |
> | Within ±5 bpm after rejection | 88.2% | **98.7%** |
> | Correlation with ECG after rejection | – | **r = 0.985** |
>
> That's roughly a **3.4× lower error** than the standard approach before any rejection. The rejection step uses only the model's own confidence, so it works the same way on a new person with no ECG attached.

### 1. Heart-rate estimators side by side

I tried the classic methods first, then a set of deep models. The table shows each one with no rejection, and then with the model keeping only its most confident windows, from 80% down to 40%. Comparing at the same percentage kept is the fair way to do it, otherwise a model that rejects more always looks better.

| Estimator | MAE, all windows | Median error | Within ±5 bpm | Harmonic errors | MAE @ 80% kept | MAE @ 60% kept | MAE @ 40% kept |
|---|---|---|---|---|---|---|---|
| Peak counting in the filtered signal | 13.84 | – | – | – | – | – | – |
| Spectral peak (+ best quality model for rejection) | 6.35 | 1.46 | 75.4% | 1,633 | 3.29 | 1.46 | 1.01 |
| Viterbi tracking over time (offline) | 4.93 | 0.85 | 78.9% | 1,072 | – | – | – |
| Forward tracking (causal, real-time friendly) | 5.41 | 1.17 | 77.4% | 1,240 | – | – | – |
| Simple CNN | 2.83 | 0.88 | 88.8% | 335 | 1.39 | 0.84 | 0.63 |
| CNN-Transformer | 2.52 | 0.73 | 89.6% | 246 | 1.22 | 0.70 | 0.51 |
| InceptionTime | 1.91 | 0.57 | 92.6% | 136 | 0.83 | 0.52 | 0.40 |
| **ResNet-1D** | **1.79** | **0.56** | **93.3%** | **92** | **0.80** | **0.52** | **0.40** |
| Deep ensemble (average of the 4 deep models) | 1.85 | 0.57 | 92.8% | 114 | 0.82 | 0.53 | 0.38 |
| ResNet-1D, nested-tuned | 1.71 | 0.54 | 93.5% | 56 | 0.80 | 0.51 | 0.42 |

All errors in bpm. "Harmonic errors" counts windows where the estimate is about double the true heart rate (ratio 1.8 to 2.2), which is the classic way radar heart rate fails.

![HR estimators](results/figures/09_hr_estimators.png)

What I take from this:

- **Tracking over time helps the classic method, but not enough.** Viterbi gets the spectral estimate from 6.35 down to 4.93 bpm, which is still far behind any of the deep models.
- **Framing the problem matters more than the architecture.** Even the plain 5-block CNN (70k parameters) beats every classic method by a wide margin. Asking the network to predict heart rate directly, instead of picking spectral peaks, is the big jump.
- **ResNet-1D was the best single model.** The bigger or fancier ones (InceptionTime, the transformer) didn't beat it.
- **The ensemble didn't help.** Averaging the four deep models landed just behind ResNet alone (1.85 vs 1.79). I still report the ensemble as the main system, because I wrote that choice down before the last three models finished training (see [Pre-registration](#pre-registration)). Switching to ResNet after seeing the results would be picking the winner on the test set.

### 2. Main system, per scenario

The main system is the deep ensemble, rejecting the 20% of windows with the lowest confidence. The threshold for each held-out person is set from the *other* 29 people's confidence scores, so no labels from the test person are involved.

| Scenario | Subjects | Windows | MAE, all windows | Kept | **MAE, kept windows** | Median error, kept | Within ±5 bpm, kept | r, kept |
|---|---|---|---|---|---|---|---|---|
| Resting | 29 | 8,668 | 1.12 | 88.7% | **0.69** | 0.39 | 98.7% | 0.989 |
| Valsalva | 27 | 13,416 | 1.20 | 84.8% | **0.71** | 0.42 | 99.1% | 0.990 |
| Apnea (breath-hold) | 24 | 2,202 | 1.50 | 83.2% | **0.82** | 0.46 | 98.1% | 0.988 |
| Tilt up | 27 | 8,294 | 4.00 | 55.0% | **1.51** | 0.86 | 96.9% | 0.939 |
| Tilt down | 27 | 8,339 | 1.58 | 86.1% | **0.67** | 0.37 | 99.3% | 0.982 |
| **All** | **30** | **40,919** | **1.85** | **79.8%** | **0.82** | **0.44** | **98.7%** | **0.985** |

Not everyone did every scenario. GDN0018's resting recording has no usable ECG reference (more on that in [the reference check](#3-reference-heart-rate-from-the-ecg-cross-checked)), which is why Resting has 29.

![Per scenario](results/figures/06_per_scenario.png)

Tilt up is clearly the hard one. Standing on the tilt table, the heartbeat bump in the radar signal is much weaker (the median share of heart-band power sitting at the heart-rate peak is 0.47, against 0.60 to 0.64 in the other scenarios) and heart rate is higher. The system copes by rejecting a lot more: it keeps only 55% of tilt-up windows, but the ones it keeps are still at 1.5 bpm.

### 3. Agreement with the ECG (Bland–Altman)

| Windows | n | Bias | 1.96 SD limits | 2.5–97.5 percentile limits |
|---|---|---|---|---|
| All reference-valid windows | 40,919 | −0.15 bpm | −10.1 to +9.8 bpm | −7.1 to +6.3 bpm |
| **Quality-accepted windows** | **32,643** | **−0.06 bpm** | **−3.7 to +3.5 bpm** | **−2.8 to +2.5 bpm** |

![Bland–Altman](results/figures/03_bland_altman.png)

I report both kinds of limits because the errors are heavy-tailed: most windows are spot on and a few are way off, so the classic ±1.96 SD limits get stretched by the outliers. One more caveat: windows overlap (10 s long, 2 s step) and there are many per person, so these limits describe windows, not independent people.

### 4. Per person

![Per subject](results/figures/05_per_subject_error.png)

On the kept windows, the median person has an error of **0.76 bpm** (IQR 0.56 to 0.99). 23 of the 30 people are at or under 1 bpm, and the worst one (GDN0007) is at 1.96 bpm. Every person has at least 90% of their kept windows within ±5 bpm.

A good example of what the deep model fixes is GDN0010. Their resting heart rate is about 45 bpm, which sits below the 0.8 Hz edge of the classic heart band, so the spectral method locks onto the second harmonic at about 90 bpm and is off by about 25 bpm for most of their windows. The deep ensemble gets GDN0010 to 3.0 bpm on all windows and 0.9 bpm on the kept ones.

### 5. Quality models for the classic estimator

Before the deep models, the project was about a different question: if you keep the classic spectral estimator, can a model tell you which windows to trust? These are the models I tried for that. AUC is for telling apart "radar within 5 bpm of ECG" from "not". The MAE columns are the spectral estimator's error at matched coverage.

| Quality model | AUC | MAE @ 80% kept | MAE @ 60% kept | MAE @ 40% kept |
|---|---|---|---|---|
| None (all windows) | – | 6.35 (100% kept) | | |
| Rule-based score (no training) | 0.841 | 4.20 | 2.88 | 1.85 |
| Logistic regression | 0.866 | 4.12 | 2.95 | 1.86 |
| Gradient boosting (sklearn) | 0.908 | 3.63 | 2.11 | 1.14 |
| 1-D CNN on the raw window | 0.840 | 3.64 | 2.06 | 1.29 |
| GBM + CNN average | 0.911 | 3.37 | 1.55 | 1.04 |
| LightGBM | 0.911 | 3.60 | 1.98 | 1.11 |
| ResNet-1D (quality head) | 0.864 | 3.55 | 2.00 | 1.24 |
| **LightGBM + ResNet average** | **0.919** | **3.29** | **1.46** | **1.01** |

![Rejection trade-off](results/figures/02_rejection_tradeoff.png)

The dashed line is random rejection. It stays flat, which is a good sanity check that the curves aren't just an artefact of keeping fewer windows.

I also tried four gradient-boosting libraries on the same features. The features mattered much more than the library:

| Booster | AUC, base features | AUC, + harmonic features | MAE @ 60% kept, + harmonic |
|---|---|---|---|
| sklearn HistGradientBoosting | 0.877 | 0.908 | 2.11 |
| **LightGBM** | 0.879 | **0.911** | **1.98** |
| XGBoost | 0.881 | 0.910 | 2.09 |
| CatBoost | 0.876 | 0.908 | 2.10 |

All four land within 0.003 AUC of each other once the harmonic features are in. LightGBM was the fastest (about 25 s for all 30 folds), so that's the one I kept.

Even the best quality model, though, only gets the spectral estimator to 3.29 bpm at 80% kept. The deep HR models get to 0.80 at the same coverage. Filtering a bad estimator helps, but replacing it helps a lot more.

### 6. Tuning

I only tuned where a model was actually making progress, and I always did it the nested way: the settings are picked using only the 29 training people inside each fold, so the held-out person never influences the choice.

**ResNet-1D HR model.** I compared the default (12 epochs) with a longer schedule (24 epochs). In each fold, 5 of the 29 training people were held out as an inner validation set. The winner was retrained on all 29 and then tested on the held-out person.

| | MAE, all windows | Harmonic errors | MAE, 20% label-free rejection |
|---|---|---|---|
| Default (12 epochs) | 1.79 | 92 | 0.795 |
| Nested-tuned (24 epochs picked in 26 of 30 folds) | **1.71** | **56** | 0.792 |

Tuning helps a bit before rejection: 19 of the 30 people improve, and a Wilcoxon test over people gives p = 0.013. After rejection the gain disappears (0.795 vs 0.792), and tilt-up actually got slightly worse (1.44 → 1.59). It also costs about 3 hours of extra GPU time. So I report it but don't use it as the main system. The full fold-by-fold log is in [`results/tables/deep_nested_tuning.csv`](results/tables/deep_nested_tuning.csv).

**LightGBM quality model.** 12 random configs, inner GroupKFold over the training people. Result: AUC 0.906 vs 0.911 for the defaults, so no gain. I kept the defaults.

### 7. Sanity checks (is the model cheating?)

A model that gets 1.8 bpm could be doing something dumb, like guessing each person's typical heart rate. These are the checks I ran on the ResNet model to rule that out:

| Check | Result | What it means |
|---|---|---|
| Predict the training people's mean HR for everyone | MAE 9.57 | The task isn't trivially easy |
| Cheat: predict each recording's true average ECG HR | MAE 3.22 | The model (1.79) beats even a predictor that knows each recording's true average |
| Correlation with ECG *within* each recording (120 recordings with real HR changes) | median r 0.89 (spectral: 0.37) | It follows heart-rate changes over time, not just the level |
| Compare predictions with the ECG from 60 s later instead of the same moment | MAE 4.47 vs 1.76 for the same moment | It's reading the current heartbeat, not a slow drift |
| Large Valsalva swings (> 15 bpm from the person's median, 236 windows) | MAE 4.00 (spectral: 7.27) | Better than classic, but it does pull extreme values toward the middle |

### 8. Speed

Measured on a laptop CPU, one thread, one 10-second window at a time:

| Model | Parameters | CPU time per window | Training, all 30 folds (RTX 4060 laptop) |
|---|---|---|---|
| Simple CNN | 70k | 1.2 ms | ~8 min |
| CNN-Transformer | 399k | 3.0 ms | ~19 min |
| ResNet-1D | 680k | 4.0 ms | ~22 min |
| InceptionTime | 496k | 14.7 ms | ~79 min |

A new window arrives every 2 seconds, so even InceptionTime runs more than 100× faster than real time on a CPU. Running all four for the ensemble is about 23 ms per window.

### 9. Side experiment: can the radar pulse timing track blood pressure?

Short answer: no, not this way. For each ECG R-peak I found the matching pulse in the radar signal (the steepest point 50 to 450 ms after the R-peak, band-passed 0.8 to 10 Hz) and called the delay RPAT (R-peak to radar pulse arrival time). Then I compared it with beat-by-beat systolic BP from the continuous BP channel, after masking out clipped or flat BP segments.

| Scenario | Recordings | Median r, RPAT vs SBP | Median r, finger PAT vs SBP (contact sensor) | Median RPAT | Median SBP range |
|---|---|---|---|---|---|
| Resting | 19 | 0.13 | −0.24 | 146 ms | 16 mmHg |
| Valsalva | 27 | 0.05 | −0.33 | 156 ms | 27 mmHg |
| Apnea | 23 | −0.09 | −0.09 | 152 ms | 21 mmHg |
| Tilt up | 27 | −0.15 | −0.34 | 174 ms | 21 mmHg |
| Tilt down | 27 | 0.06 | −0.22 | 144 ms | 21 mmHg |
| **All** | **123** | **−0.03** | **−0.23** | **156 ms** | **21 mmHg** |

So RPAT doesn't track systolic BP within a recording. Even the contact version (ECG to the finger BP pulse) only reaches r = −0.23, which says a lot about how weak pulse arrival time is as a BP stand-in for healthy people lying still.

What RPAT *does* show is a clear posture effect:

| Comparison | Subjects | Median difference | IQR | People with longer RPAT | Wilcoxon p |
|---|---|---|---|---|---|
| Tilt up − Resting | 27 | +21.9 ms | 1.5 to 35.7 ms | 74% | 0.049 |
| Tilt up − Tilt down | 27 | +23.9 ms | 7.8 to 50.4 ms | 78% | 0.009 (0.018 after Bonferroni) |

I think this is the real story. The radar sits at the chest, so it mostly sees the heart moving, not a pulse that travelled down an artery. That means RPAT is mostly the **pre-ejection period (PEP)**, the gap between the heart's electrical trigger and the aortic valve opening. PEP is about how hard the heart is squeezing, not about blood pressure. When you're tilted upright, less blood comes back to the heart and PEP gets longer, which is what the table shows. This is what the main [future work](#future-work) item is about.

![PAT vs SBP correlations](results/figures/07_pat_sbp_correlations.png)

![PAT and BP example](results/figures/08_pat_bp_example.png)

*Example recording (GDN0005, tilt up). This one also shows a big BP drop during the tilt that looks like a vasovagal response.*

Limits, plainly: this part uses the ECG for timing, so it isn't contactless, and the radar pulse point sometimes jumps between two bumps of the waveform. Also, a correlation inside a group of healthy people is not a validated BP measurement.

---

## What the results show and what they don't

**They show** that a contactless radar can estimate heart rate to within about 1 bpm for most windows of people the model has never seen, and that the model knows when it's unsure. This holds up across five different scenarios, including breath-holds and the Valsalva manoeuvre, where heart rate moves around a lot.

**They don't show** anything about:

- patients (everyone here is a healthy adult), or arrhythmias, where "heart rate" from a 10 s window isn't even well defined
- people moving around. Everyone was lying still on a clinical table with the radar in a fixed spot
- a different radar or a different room. This is one dataset from one lab, with the radar mounted in one position
- long-term monitoring, or sleep
- high heart rates. Only about 1.2% of windows are above 100 bpm, and the radar estimates top out around 108 bpm. You can see the cut-off in the scatter plot above

**Other honest notes:**

- Windows are only scored when the ECG reference itself looks trustworthy (96% of windows). That's the right call for a fair test, but it means the hardest moments, when even the ECG is messy, are left out.
- I don't compare with the dataset authors' published R = 96.12%. They correlated beat-to-beat intervals using a heart-sound method; I estimate windowed heart rate. The two numbers measure different things.
- The leakage checks above were run on the ResNet model, not the full ensemble.
- Tuning was light. The ResNet only compared two training schedules and LightGBM tried 12 configs, so a bigger search might still find something.

---

## Run it yourself

```bash
git clone https://github.com/Devjyoti-D/ambient_health_monitoring.git
cd ambient_health_monitoring
conda create -n ahm python=3.11 -y && conda activate ahm
pip install torch --index-url https://download.pytorch.org/whl/cu126   # GPU build; plain `pip install torch` for CPU
pip install -r requirements.txt
python run_all.py --download
```

`--download` grabs the dataset from Figshare (about 6 GB) and checks the MD5 of every archive before unzipping. Downloads resume if they get cut off. Drop the flag once the data is there. To keep the data somewhere else, set `AHM_DATA_DIR`:

```bash
export AHM_DATA_DIR=/path/to/radar_vitals   # PowerShell: $env:AHM_DATA_DIR = "D:\radar_vitals"
```

| Command | What it runs | Time (RTX 4060 laptop) |
|---|---|---|
| `python run_all.py` | Everything, including all deep models | ~2 h 45 min |
| `python run_all.py --no-deep` | Signal processing, classic HR, tabular quality models, BP exploration | ~15 min, CPU only |
| `python run_all.py --tune` | Everything plus the nested ResNet tuning | about 3 h extra |
| `pytest` | 31 unit tests | ~10 s |

Each step can also be run on its own from `scripts/`. Results land in `results/figures` and `results/tables`, and intermediate files go to `results/cache` (git-ignored).

---

## How it works

### The data

[Schellenberger et al. (2020)](https://doi.org/10.1038/s41597-020-00629-5) recorded 30 healthy volunteers lying on a tilt table with a 24 GHz continuous-wave radar aimed at the chest, plus a Task Force Monitor as the clinical reference. Each person went through up to five scenarios:

| Scenario | What happens |
|---|---|
| Resting | Lying still, about 10 minutes |
| Valsalva | Forced exhalation against a closed airway, which swings heart rate up and down |
| Apnea | Breath-holds |
| Tilt up | The table tilts the person upright |
| Tilt down | Back to lying down after the tilt |

| Signal | Sample rate |
|---|---|
| Radar I/Q baseband | 2000 Hz |
| ECG (2 leads) | 2000 Hz |
| Continuous blood pressure | 200 Hz |
| Impedance cardiogram (ICG) | 1000 Hz |

All reference signals come from the same monitor, so they're already time-aligned with the radar.

### 1. Radar physics: from I/Q to chest displacement

A CW radar mixes the echo with its own carrier. If the chest is at distance *d(t)*, the phase of the baseband signal is

φ(t) = 4π·d(t)/λ + φ₀

An ideal receiver outputs I = A·cos φ and Q = A·sin φ, so if you plot Q against I, the samples sit on a circle. A real receiver adds DC offsets and gives the two channels slightly different gains. On top of that, I and Q aren't exactly 90° apart. These are all affine distortions, so together they turn the circle into a shifted, tilted ellipse.

The fix:

1. Fit that ellipse by direct least squares (Fitzgibbon's method, in the numerically stable Halir–Flusser form).
2. Map the ellipse back onto a unit circle.
3. Take `arctan2(Q, I)` and unwrap it to get a continuous phase.
4. Convert phase to displacement:

Δx = Δφ · λ / (4π), with λ = c / 24 GHz ≈ 12.49 mm

The 4π (instead of 2π) is there because the wave goes to the chest and back, so one full phase turn is λ/2 ≈ 6.25 mm of chest movement. Breathing moves the chest a few millimetres, so the samples sweep only part of the circle. The heartbeat adds about 0.1 mm on top of that, which is why the signal processing has to be careful.

![I/Q ellipse correction](results/figures/01_iq_ellipse_correction.png)

A unit test pushes a known sine motion through a deliberately unbalanced fake receiver and checks that the code gets the original motion back.

### 2. Breathing vs heartbeat

The 2 kHz displacement is decimated to 100 Hz (SciPy's zero-phase IIR decimator) and split with zero-phase Butterworth band-pass filters:

| Band | Range | Filter |
|---|---|---|
| Breathing | 0.1–0.5 Hz | order 2 |
| Heartbeat | 0.8–3 Hz | order 4 |

![Breathing and heartbeat bands](results/figures/01_breathing_heartbeat_bands.png)

Small gotcha I found through a unit test: the decimator's passband ripple scales the amplitude by about 2.2% at 1 Hz. Frequency and phase aren't affected, so heart rate isn't either, but displacement amplitudes carry about ±2.5% from this.

### 3. Reference heart rate from the ECG, cross-checked

R-peaks come from NeuroKit2 (run on a 500 Hz copy of the ECG). I use lead 1, unless lead 1's RR intervals look implausible and lead 2's look better, which happened in 19 of 135 recordings.

The ECG reference isn't always right. In GDN0018's resting recording, for example, the detector counts T-waves as beats and reads 130 bpm when the real rate is about 65. So each window gets a second opinion from a completely separate sensor:

- **When BP is available:** the ECG heart rate has to agree within 5 bpm with the pulse rate from the continuous BP waveform (pulse upstrokes found as peaks in dP/dt with an adaptive threshold, which avoids double-counting the dicrotic wave).
- **When BP is missing:** the ECG RR intervals have to be regular instead (coefficient of variation under 0.1).

96% of windows pass. Only those are used for scoring, and the radar never sees this check.

### 4. Windows

Everything is computed on 10-second windows with a 2-second step. Each window's reference heart rate is the mean of the ECG RR intervals that fall inside it (RR between 0.3 and 2.0 s).

### 5. Classic radar heart rate

**Spectral peak:** take the heartbeat-band signal, apply a Hann window, zero-pad to 8192 points, find the strongest peak between 0.8 and 3 Hz, and refine it with parabolic interpolation. On one clean resting subject this gets 0.85 bpm, but across everyone it's 6.35 bpm, mostly because of gross failures such as locking onto a harmonic.

**Peak counting** in the filtered signal was much worse (13.8 bpm), so I dropped it.

**Viterbi tracking:** treat heart rate as a hidden state on a 48–180 bpm grid (0.5 bpm steps). Each window's normalised spectrum is the emission, and the transition is a Gaussian random walk (3 bpm step, emission weight γ = 2), so the tracker prefers smooth heart-rate paths over jumping to whatever peak is biggest. The offline version (Viterbi) gets 4.93 bpm. The causal version (forward algorithm, only past windows) gets 5.41. I tried a few step/γ settings on all subjects (4.63 to 4.99 bpm) and report (3, 2), chosen up front, along with the range.

### 6. Quality features

These are computed from the radar only, per window, and feed the tabular quality models:

| Feature | What it measures |
|---|---|
| `peak_prominence` | How far the HR peak sticks out of the spectrum (dB) |
| `peak_fraction` | Share of heart-band power at the peak |
| `second_peak_ratio` | Strength of the strongest competing peak |
| `spec_entropy` | How spread out the spectrum is |
| `resp_harmonic_dist` | Distance from the HR peak to the nearest breathing harmonic |
| `jump_score` | Biggest sudden displacement step (motion) |
| `disp_range_mm` | Total displacement range |
| `heart_kurtosis` | Spikiness of the heartbeat signal |
| `spec_peak_agree` | Spectral HR vs peak-count HR |
| `temporal_dev` | Difference from neighbouring windows' HR |
| `sub_ratio` | Power at half the HR frequency vs at the HR (wide band 0.4–3.5 Hz) |
| `harm2_ratio` | Power at double the HR frequency vs at the HR |
| `low_heart_ratio` | Power in 0.55–0.8 Hz vs 0.8–3 Hz (catches slow heart rates below the band) |
| `resp_rate`, `hr_spectral` | Breathing rate and the spectral HR itself |

The last three "harmonic" features were added after I found that harmonic locking was the biggest failure. They pushed every booster from about 0.88 to about 0.91 AUC.

The **rule-based score** is the mean percentile rank of four of these indicators, with no training at all. The label for the learned models is "spectral HR within 5 bpm of ECG". The ECG is only used for training labels; at test time the models see radar only.

I also tried feeding the Viterbi track as a feature. AUC stayed the same, but the error at 60% kept got worse (1.98 → 2.21). It turns out when the spectrum locks onto a harmonic, the tracker locks onto it too, so "agrees with the track" looks trustworthy when it isn't. I dropped it. Lesson learned: AUC and error-at-coverage don't always move together, so I make decisions on the error.

### 7. Deep heart-rate models

**Input.** Each 10 s window becomes a 3 × 1000 array (100 Hz), with each channel z-scored:

| Channel | Band |
|---|---|
| 1 | Heartbeat band, 0.8–3 Hz |
| 2 | Wide band, 0.4–3.5 Hz (so the model can see slow heart rates and harmonics) |
| 3 | Displacement, 0.1–3 Hz (breathing plus heartbeat) |

**Output.** Instead of predicting one number, each model outputs a probability distribution over 141 heart-rate bins (40 to 180 bpm, 1 bpm apart). The training target is a Gaussian bump (σ = 2 bpm) centred on the ECG heart rate, and the loss is cross-entropy against that soft target. To get a heart rate back out, I take the arg-max bin and compute the expected value over the 3 bins on either side. That local average keeps a two-peaked output (say, true rate plus a harmonic) from averaging out to something in between.

The best part of this setup is the **confidence for free**: the height of the biggest bin. A sharp single peak means the model is sure, while a flat or split distribution means it isn't. That's what the rejection uses.

**Architectures:**

| Model | Structure |
|---|---|
| Simple CNN | 5 conv blocks (conv → batch norm → ReLU → max-pool), 16 to 64 channels, global average pool |
| ResNet-1D | Stride-2 stem, then 6 residual blocks (kernels 9 → 5, 32 to 128 channels), global average pool |
| InceptionTime | 6 inception modules (parallel kernels 39 / 19 / 9 plus a max-pool branch) with a residual shortcut every 3 modules |
| CNN-Transformer | 4 conv layers bring 1000 samples down to 63 tokens of size 96, then 3 transformer encoder layers (4 heads), mean-pooled |

All of them end with dropout 0.3 and a linear layer to the 141 bins.

**Training** (same for all four): AdamW (lr 2e-3, weight decay 1e-2) with a one-cycle schedule, 12 epochs, batch 256, fp16 mixed precision on the GPU. Augmentation flips the sign of the signal at random, since the chest moving toward or away from the radar is arbitrary, and test-time prediction averages the original and the flipped window.

**Ensemble:** the main system averages the four models' probability distributions (not their heart-rate numbers), then decodes and reads confidence the same way as a single model.

**Label-free threshold:** for each held-out person, the rejection threshold is the 20th percentile of the confidence scores of the other 29 people. So nothing about the test person's ECG is used, and the system keeps about 80% of windows on average. It keeps more for easy people and fewer for hard ones.

### Pre-registration

After the ResNet result came in, and before the simple CNN, transformer and InceptionTime HR models had finished, I wrote down in my notes (26 Dec 2026, 22:05) what the main system would be: the average of all trained deep HR models, with 20% label-free rejection. The ensemble then ended up slightly behind ResNet alone, and I kept it as the main system anyway. All the individual models are reported next to it, so you can see the difference for yourself.

### 8. Validation

Everything is leave-one-subject-out (LOSO): train on 29 people, test on the 30th, repeat 30 times, then pool the predictions. Windows from the same person never end up in both training and testing. That matters a lot here, because windows overlap and a person's heartbeat "looks" similar across their recordings. A random window split would leak and give much rosier numbers.

---

## Reproducibility

- **Seeds** are fixed at 42 everywhere (NumPy, PyTorch, the boosters, `PYTHONHASHSEED`).
- **The GPU is deterministic.** cuDNN runs in deterministic mode with benchmarking off, and every fold re-seeds itself before training.
- **Checkpoints:** each finished fold is saved to `results/cache/folds/`, so if a long run gets killed (mine did, by a Windows Update restart) you can rerun the same command and it carries on where it stopped. A unit test checks that a resumed run gives exactly the same output as an uninterrupted one.
- **Fresh-clone check:** I cloned the repo from GitHub into an empty folder and ran `python run_all.py`. Every output, from the window table up to all five deep-model outputs, came out **byte-for-byte identical** to the committed results.

That fresh-clone run also caught a real bug: `run_all.py` was training the deep models for 15 epochs by default while the reported results used 12. That's fixed now. It's exactly why I run this check.

---

## Repo layout

```
download_data.py          download the Figshare archives, check MD5s, unzip, resume if cut off
run_all.py                the whole pipeline, one command
requirements.txt
pyproject.toml

src/ahm/
  io.py                   load a .mat recording into a Recording dataclass
  demod.py                ellipse fit, I/Q correction, phase unwrap, phase -> displacement
  filters.py              decimation and the breathing / heartbeat band-pass filters
  ecg.py                  R-peak detection (NeuroKit2) and windowed ECG heart rate
  bp.py                   pulse detection in the continuous BP waveform
  pipeline.py             per-recording preprocessing, cached as .npz
  windows.py              builds the 10 s window table with the reference cross-check
  radar_hr.py             spectral and peak-count heart rate
  tracking.py             Viterbi and forward HR tracking
  quality.py              radar-only quality features
  sqi.py                  rule-based quality score and rejection curves
  models.py               logistic regression and the four boosters, LOSO (plain and nested)
  cnn.py                  the original 2-channel quality CNN
  deep.py                 deep HR / quality models, LOSO training, nested tuning, checkpoints
  hr_report.py            deep estimates, ensemble, label-free threshold, estimator table
  report.py               tables and figures for the main results
  ptt.py                  beat-by-beat pulse arrival time for the BP side experiment
  plotstyle.py            shared plot style

scripts/
  preprocess_all.py       demodulate every recording in parallel
  score_quality.py        window table plus the classic quality models
  deep_models.py          train the deep models (--runs arch:task)
  tune_deep_hr.py         nested tuning of the ResNet HR model
  make_report.py          all tables and figures for the HR results
  bp_exploration.py       the BP side experiment

notebooks/
  01_explore_recording.ipynb   one recording, step by step, from raw I/Q to heart rate

tests/                    pytest: demodulation, filters, HR, references, tracking, deep-model helpers
results/figures/          all figures (committed)
results/tables/           all tables as CSV, plus summary.json (committed)
```

## Tests

`pytest` runs 31 tests in about 10 seconds. They check:

- **demodulation:** a synthetic chest motion through a deliberately unbalanced receiver is recovered exactly, and the ellipse fit still works on a short, noisy arc
- **signal chain:** filter bands, decimation gain (within 3%), spectral HR on synthetic signals, ECG windowing, BP pulse detection that ignores the dicrotic wave, BP artefact masking, the rule-based score
- **tracking:** Viterbi ignores single spurious peaks, and the forward tracker never looks at future windows
- **deep-model helpers:** soft labels decode back to the right heart rate, a two-peaked output decodes to the main peak, every architecture gives the right output shape, the label-free threshold only uses other people's scores, and checkpoint resume matches an uninterrupted run

---

## Future work

### 1. Contactless PEP from radar, checked against ICG (recommended next step)

The BP experiment above suggests the radar delay is really measuring the pre-ejection period (PEP), not blood pressure. That's worth testing properly.

- The dataset also has **impedance cardiography (ICG)**, a standard reference for PEP. I loaded it but never used it.
- **The test:** get PEP from the ICG and compare it with the radar delay on unseen people. Then check that it changes the way it should across the five scenarios (tilt up being the big one).
- **What would be new:** a contactless measure of how hard the heart is working, validated against an accepted reference on this dataset. Radar-based PEP has been studied much less than radar heart rate.
- **Effort:** about a day, mostly CPU. It reuses the beat-timing code already in `ptt.py`.

**What I've already checked:**

- **ICG is in all 135 recordings** at 1000 samples per second, recorded by the same monitor as the ECG and BP, so the signals are already time-aligned.
- **The monitor's own beat-by-beat parameter field is empty.** So I'll have to detect the aortic-valve timing (the ICG "B-point") myself. That's a standard procedure, but it's the fiddliest part.

**Estimate:**

| Step | What happens | Time |
|---|---|---|
| 1. Feasibility check | Detect the aortic-valve opening in the ICG on each beat to get the reference PEP. Match it beat by beat to the radar delay, then check the correlation and how it changes across the scenarios. | 1–1.5 h |
| Decision point | If radar matches ICG well, go on. If not, add a short write-up to the BP section and stop there. | – |
| 2. Full experiment | Quality control of ICG beats; agreement on unseen people (error, Bland–Altman); per-scenario and per-person results; figure and table | 2–2.5 h |
| 3. Make it part of the project | Add the script to `run_all.py`, add tests, rerun the CPU part from a fresh clone (no deep-model retraining needed), commit | ~1 h |
| **Total** | | **~1.5 h if it doesn't work, ~4.5–5 h if it does** |

Risks: ICG signals are sometimes noisy, so some beats or recordings will need to be thrown out. The radar delay may also only partly match PEP, since the radar sees the whole chest moving and not just the valve. Either outcome is worth writing up.

### 2. Detect BP changes instead of absolute BP

Getting exact mmHg from radar is very hard. Spotting events is more realistic, for example "BP dropped more than 20 mmHg after standing up". GDN0005's tilt-up recording already shows what looks like a vasovagal drop. Contactless detection of BP falling on standing would be clinically useful, for example for fall risk in older people. Radar PEP (if item 1 works), heart rate, heart-rate variability, breathing, and pulse shape could all feed a classifier, validated LOSO like everything else.

### 3. Calibrated BP trend with the deep model

Reuse the trained ResNet HR model as a starting point and fine-tune it to predict the change in systolic BP from each person's own resting baseline (a one-time calibration, the way commercial cuffless devices work). The HR task already taught the network what a radar heartbeat looks like, so this tests whether that transfers. My honest guess is it might track trends but won't reach the accuracy standard for BP devices (±5 mmHg on average). Worth reporting either way.

### 4. Radar plus a finger sensor

The time from the radar-detected valve opening to a finger pulse is a true pulse transit time along an artery, without the PEP problem. The contact version already did a bit better here (r −0.23 vs −0.03). The catch is it needs one small sensor on the body, so it's no longer fully contactless.

### Beyond BP

- Test on a different dataset or a different radar, ideally with people sitting at a desk or moving around a bit.
- Get more high-heart-rate data (exercise recovery, say) to fix the ceiling around 108 bpm.
- Put the ResNet on a small board next to a real radar module. At 4 ms per window on a laptop CPU, a Raspberry Pi-class device can probably keep up.
- Use beat-to-beat intervals instead of windowed heart rate, which would open up heart-rate variability.

---

## Data and citation

The data is **not** included in this repo. `download_data.py` fetches it from the original source:

> Schellenberger, S., Shi, K., Steigleder, T., Malessa, A., Michler, F., Hameyer, L., Neumann, N., Lurz, F., Weigel, R., Ostgathe, C. & Koelpin, A.
> A dataset of clinically recorded radar vital signs with synchronised reference sensor signals. *Scientific Data* **7**, 291 (2020).
> https://doi.org/10.1038/s41597-020-00629-5 · Data: https://doi.org/10.6084/m9.figshare.12186516

The article is published under CC BY 4.0. No separate licence is stated for the `.mat` data files, so I link to them instead of redistributing them. The authors' MATLAB code (https://gitlab.com/sven_schellenberger/scidata_phase1) was only used as a reference. Everything here is my own Python implementation.

## Author

Devjyoti Das
