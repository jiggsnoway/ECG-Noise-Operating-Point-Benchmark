# Phase 0B — Signal-Processing Protocol

Status: design, pre-registration draft. Changes require an entry in `decision_log.md`.

## 0. Pipeline order (fixed for all models and conditions)

```
PTB-XL records100 (100 Hz, µV→mV)            NSTDB bw/ma/em (360 Hz, uncalibrated)
        │                                            │
        │                              1. temporal partition (train/val/test + guard gaps)
        │                              2. anti-aliased resample 360 → 100 Hz
        │                              3. draw electrode-level segments (10 s, mean-removed)
        │                              4. project electrodes → 12 leads
        └──────────────► 5. SNR scaling on raw signals ◄──┘
                                   │
                         6. model preprocessing (identical for clean and noisy)
                                   │
                                 model
```

Rule: **noise is added before any filtering the model sees.** If the model pipeline high-pass filters at 0.5 Hz, most `bw` noise is removed — that is a real property of the system and must show up in results, not be hidden by filtering before mixing.

## 1. Sampling rate: 100 Hz primary

- Mehari & Strodthoff (2022) found no evidence for 500 Hz over 100 Hz on PTB-XL.
- 10 s × 100 Hz = 1,000 samples per lead. Keeps a pure-PyTorch selective scan within 6 GB (see `computational_feasibility.md`).
- **Known cost:** 100 Hz keeps only 0–50 Hz. Surface EMG (`ma`) has much of its power above 50 Hz, so 100 Hz removes it before the model sees it. Our MA stress test is therefore **milder than at 500 Hz** for the same nominal SNR calibrated after resampling. Mitigation: (a) state this; (b) optional 500 Hz check on one architecture pair on Colab (Phase 3, decision D-05).
- PTB-XL's own 100 Hz files were downsampled by the dataset authors; the filter used is not stated on the page **[UNVERIFIED]**. We do not resample PTB-XL ourselves.

## 2. Resampling NSTDB 360 Hz → 100 Hz

- Ratio 100/360 = **5/18** (exact rational). Use polyphase resampling: `scipy.signal.resample_poly(x, up=5, down=18, window=('kaiser', 5.0))`.
- This upsamples by 5 (to 1,800 Hz), applies a low-pass FIR with cutoff at min(π/5, π/18) = π/18 relative to 1,800 Hz, i.e. **50 Hz**, then decimates by 18.
- Kaiser β = 5.0 gives roughly 50+ dB stopband attenuation (to verify numerically in a Phase 1 unit test: inject a 70 Hz tone at 360 Hz, confirm ≥ 40 dB suppression after resampling).
- Resample **each partition separately** after partitioning, so the FIR transient at partition edges never mixes samples across partitions. Discard 1 s at each partition edge after resampling.
- Output: per record and channel, ~1,805 s × 100 Hz ≈ 180,555 samples before partitioning.

## 3. SNR definition

### 3.1 Primary: record-level power SNR across 12 leads, single gain

For a clean 12-lead record **x** ∈ ℝ^{12×T} and a 12-lead noise realisation **n** ∈ ℝ^{12×T} (after §4 projection), T = 1,000:

```
x̃_l = x_l − mean(x_l)            (per-lead mean removal; no filtering)
P_x  = (1 / (12·T)) Σ_l Σ_t x̃_l(t)²
P_n  = (1 / (12·T)) Σ_l Σ_t n_l(t)²
a    = sqrt( P_x / ( P_n · 10^(SNR_dB/10) ) )
y    = x + a · n
```

- **One scalar gain `a` for all 12 leads** keeps the inter-lead noise geometry from §4 intact (Einthoven relations survive).
- SNR grid: **{−6, 0, 6, 12, 18, 24} dB** plus clean (∞).
- Check after mixing: recompute 10·log10(P_x / P_{a·n}); assert |error| < 0.01 dB (unit test).
- Mean removal (not high-pass filtering) is used in the power estimate so that the definition does not depend on a filter choice. Consequence: native baseline wander in a PTB-XL record counts as signal power. Stated as a limitation.

### 3.2 Why not per-lead SNR or `nst` SNR as primary

| Option | Problem |
|---|---|
| Per-lead SNR (gain a_l per lead) | Breaks lead relations (III = II − I no longer holds for the noise); leads with small QRS (e.g. aVL) get tiny noise. Unphysical. |
| `nst` QRS peak-to-peak SNR | Needs beat annotations; PTB-XL has none, so a QRS detector is needed, and detector failure couples to the label. Also defined per channel. |

Both are run as **sensitivity analyses** on one architecture pair (D-04):
- per-lead SNR variant;
- QRS-based variant with R-peaks from a fixed detector on the **clean** signal: S = (trimmed mean p-p amplitude in ±50 ms windows)²/8, following `nst`.

### 3.3 Interpretation warning (for the manuscript)

ECG is spiky: whole-signal mean power is much smaller than (QRS p-p)²/8. So **"X dB" in our power definition is harsher than "X dB" in NSTDB's `nst` labels.** Never compare our dB values directly to the 118e24…119e_6 records or to papers using `nst`. Report a conversion table (empirical mean offset between the two definitions over Fold 9) in the supplement.

### 3.4 Phase 1 measurement: effective per-lead SNR under the single-gain definition

`experiments/per_lead_snr.py`, 400 Fold-9 records, target 0 dB, val-partition noise. Median per-lead SNR minus target (dB):

| Lead | I | II | III | aVR | aVL | aVF | V1 | V2 | V3 | V4 | V5 | V6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mixed | −4.1 | −3.7 | −5.3 | −3.2 | −5.0 | −4.8 | −0.3 | +3.8 | +3.4 | +2.4 | +1.9 | +0.6 |

Limb leads sit 3–6 dB below the nominal SNR; V2–V5 sit 2–4 dB above it. Two causes: limb leads have smaller QRS amplitude, and bipolar limb-lead noise is a difference of two unit-power sources (variance 2), while precordial noise is e − WCT (variance 4/3). This is physically plausible, but it must be stated in the manuscript next to every SNR value. The per-lead-SNR sensitivity analysis (D-04 / E3) becomes more important. Full table: `results/tables/phase1_per_lead_snr.csv`.

### 3.5 Implementation notes (Phase 1)

- Electrode segments are scaled to unit std before projection (D-15).
- For `mixed`, each noise type's 12-lead realisation is scaled to unit power before summing (equal power per type).
- Eval noise seed = first 8 bytes of sha256(`record_id|noise_type|snr|base_seed`), so the noise is bit-identical across models and runs.

## 4. Mapping 2-channel noise onto 12 leads

### 4.1 Problem

NSTDB gives 2 channels per noise type. Options and their flaws:

| Option | Flaw |
|---|---|
| Copy one channel to all 12 leads | Perfect cross-lead correlation; removable by lead differencing; unrealistic. |
| Independent random segment per lead | Zero correlation; violates III = II − I and aVR + aVL + aVF = 0; a model can learn that noise is "inconsistent" across leads, which never happens in real recordings. |
| **Electrode-level sources projected through lead definitions** (chosen) | Needs an assumption that NSTDB channels can stand in for electrode potentials (see 4.4). |

### 4.2 Chosen method: electrode-level projection

A standard 12-lead ECG uses 9 measuring electrodes: RA, LA, LL, V1–V6 (RL = ground). Draw 9 independent noise segments e_RA, e_LA, e_LL, e_V1…e_V6 (each 10 s at 100 Hz, mean-removed, from the same noise type and the same partition; channel and start offset sampled at random). Then

```
I   = e_LA − e_RA
II  = e_LL − e_RA
III = e_LL − e_LA
aVR = e_RA − (e_LA + e_LL)/2
aVL = e_LA − (e_RA + e_LL)/2
aVF = e_LL − (e_RA + e_LA)/2
WCT = (e_RA + e_LA + e_LL)/3
Vi  = e_Vi − WCT,  i = 1..6
```

Properties: Einthoven (III = II − I) and Goldberger (aVR + aVL + aVF = 0) hold exactly for the noise; precordial leads share the WCT component, giving realistic partial correlation. Unit tests assert both identities to float tolerance.

### 4.3 Spatial correlation variant (sensitivity analysis)

Real motion artifact is partly shared by neighbouring electrodes. Variant: e_k = sqrt(1−ρ)·u_k + sqrt(ρ)·s, with u_k independent and s a shared segment; ρ ∈ {0 (primary), 0.5}. Optionally a separate shared term for V1–V6 only.

### 4.4 Assumption to state

NSTDB channels are bipolar recordings between limb electrodes, not single-electrode potentials. Using them as electrode-level sources roughly doubles their variance in bipolar leads, but this is cancelled by SNR scaling. Spectral shape and non-stationarity — what matters — are kept. This is a **modelling assumption**, logged as D-03.

### 4.5 Mixed noise

Primary noise-aware training uses a mixture: each training sample gets one type from {bw, ma, em} with probability 1/3 each, or a sum of two/three types (each scaled to equal power before the total is scaled to the target SNR). Test conditions: each type alone, plus the equal-power mixture "all".

## 5. Temporal partitioning of NSTDB (noise-disjoint splits)

Per record (both channels share the same cut points, since they are simultaneous):

| Partition | Time range (s), 360 Hz original | Length |
|---|---|---|
| Train | [0, 1,263.9) | 70% |
| Guard | [1,263.9, 1,293.9) | 30 s, discarded |
| Val | [1,293.9, 1,534.7) | ~240.8 s |
| Guard | [1,534.7, 1,564.7) | 30 s, discarded |
| Test | [1,564.7, 1,805.56) | ~240.9 s |

- Guard gaps are wider than any window (10 s) and limit leakage via slow autocorrelation of baseline wander.
- 70/15/15 is applied to the 1,805.56 s; guards are carved from val/test, so val/test are ~13.3% each. Exact sample indices are computed once, saved to `data/splits/nstdb_partitions.json`, hashed, and never recomputed.
- Contiguous blocks make leak-freedom easy to prove. Risk: noise character may drift over the 30 min (non-stationarity). Mitigation: report per-partition PSD and RMS statistics in the supplement; if the test partition differs strongly, consider an interleaved-block design (logged as D-02).
- Pairing rule: train ECG (folds 1–8) ↔ train noise only; Fold 9 ↔ val noise; Fold 10 ↔ test noise. Enforced by a unit test on the data loader.

## 6. Noise realisations at evaluation time

- Test noise is **pre-generated and frozen**: for each Fold 10 record, SNR level and noise type, one fixed noise realisation (seeded), saved to disk with a hash. Every model sees exactly the same noisy test set, enabling paired tests.
- Training noise is generated on the fly (random type, SNR ~ Uniform over the grid or continuous [−6, 24] dB — decided in Phase 1 by Fold 9 performance; logged).

## 6b. Phase 2 status of signal-processing decisions (PI-approved 2026-12-02)

- **Uneven per-lead SNR is an accepted, documented property** of the primary single-gain 12-lead SNR definition (§3.4): limb leads sit 3–6 dB below and V2–V5 2–4 dB above the nominal record-level SNR. Every SNR value in tables and figures must carry the note "record-level 12-lead power SNR; per-lead effective SNR varies (limb leads lower)". The per-lead SNR variant stays a pre-registered sensitivity analysis.
- **Classical filter baseline at 100 Hz = zero-phase 4th-order Butterworth band-pass 0.5–40 Hz** (`src/preprocessing/filters.py`, SOS + `sosfiltfilt`, per record and per lead, applied after noise mixing and before z-scoring, toggled by a flag; cached arrays are never modified). **No notch at 100 Hz** (50 Hz = Nyquist); the 50 Hz notch is reserved for the Phase 7 500 Hz check.
- Phase 2 Fold-9 evaluation conditions per run: clean; mixed-SNR (cycled); mixed at each of −6, 0, 6, 12, 18, 24 dB; and band-pass versions of clean, mixed-SNR, mixed 0 dB and mixed −6 dB.

## 7. Model preprocessing (after mixing, identical for all)

- Convert to mV (PTB-XL is 1 µV/LSB; wfdb returns physical units).
- Per-record, per-lead standardisation (z-score) computed on the **noisy** input itself (no statistics from other splits).
- No band-pass by default. A 0.5–40 Hz band-pass is a preprocessing ablation, not the default, because it would quietly remove most `bw` and `ma` noise.
