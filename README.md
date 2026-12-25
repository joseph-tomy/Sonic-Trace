# SONAR — Audio Integrity & Splicing Forensics

[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.6-3178C6?logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![Plotly](https://img.shields.io/badge/Plotly.js-Interactive%20Telemetry-3F4F75?logo=plotly&logoColor=white)](https://plotly.com/javascript/)
[![Tests](https://img.shields.io/badge/Unittest-57%20Passing-4aba8a)](#10-testing--verification)
[![Benchmark](https://img.shields.io/badge/90--File%20Accuracy-90.0%25%20(F1%200.892)-8b7cf6)](#6-quantitative-benchmark--validation)

**SONAR (Signal-based Origin and Noise Anomaly Recognition)** is an explainable digital audio forensics engine and interactive web workbench built to detect and **timestamp-localize** recording tampering—including hard cuts, external clip splices, smoothed crossfades, copy-move segment cloning, and artificial internal digital silence.

Instead of emitting an opaque file-level binary score, SONAR operates at each recording's **native sample rate**, executes **seven complementary DSP and unsupervised anomaly detectors**, fuses their aligned outputs with a **calibrated gradient-boosted boundary classifier (`HistGradientBoostingClassifier`)**, and explains every flagged timestamp in both plain language and technical forensic detail.

---

## Table of Contents

1. [Workbench Showcase](#1-workbench-showcase)
2. [Problem Scope & Forensic Design Principles](#2-problem-scope--forensic-design-principles)
3. [4-Layer Pipeline Architecture](#3-4-layer-pipeline-architecture)
4. [Signal Processing & ML Detection Engines](#4-signal-processing--ml-detection-engines)
5. [Multi-Cue Fusion, Sensitivity Presets & Scoring](#5-multi-cue-fusion-sensitivity-presets--scoring)
6. [Quantitative Benchmark & Validation](#6-quantitative-benchmark--validation)
7. [REST API Reference & Response Schema](#7-rest-api-reference--response-schema)
8. [Installation, Usage & Model Training](#8-installation-usage--model-training)
9. [Project Structure](#9-project-structure)
10. [Testing & Verification](#10-testing--verification)
11. [Known Scope & Forensic Limitations](#11-known-scope--forensic-limitations)

---

## 1. Workbench Showcase

### Upload, Live Sensitivity Controls, Recent Checks & Verdict Summary
*Drag-and-drop upload (`.wav`, `.flac`, `.ogg`, `.mp3`), live `Strict / Balanced / High` strictness switching, session history of the last 5 checks, and container/signal metadata badges.*

![SONAR UI Overview](docs/screenshots/ui-overview.png)

### Interactive Multi-Track Forensic Signal Timeline
*Synchronized 4-row Plotly telemetry: **Amp** (Waveform Envelope), **Hz** (log-magnitude dB Spectrogram), **Fused** (combined Boundary & Region likelihoods), and **Det Z** (7 toggleable detector Z-score tracks) with click-to-seek playback and highlighted suspicious boundaries.*

![Forensic Signal Timeline](docs/screenshots/signal-timeline.png)

### Timestamped Region Cards & Dual-Level Explanations
*Each flagged region displays exact `t_start – t_end` bounds, confidence score, plain-English interpretation, cue pills, `Listen Here` audio seek, and an expandable `Technical Explanation` drawer.*

![Flagged Regions Cards](docs/screenshots/flagged-regions.png)

---

## 2. Problem Scope & Forensic Design Principles

Audio tampering detection solves a distinct forensic task from whole-file synthetic speech (deepfake) classification: an authentic recording of a real speaker can still be manipulated by deleting phrases (`hard_cut`), inserting speech from another clip (`external_splice` / `crossfade_splice`), cloning an earlier utterance into a later slot (`copy_move`), or muting sensitive words (`digital_silence`).

SONAR adheres to four strict **forensic-safe signal handling rules**:

1. **No Destructive Preprocessing:** Audio is never silence-trimmed, denoised, loudness-normalized, or dynamically compressed prior to analysis—those operations destroy edit clicks, noise-floor jumps, and internal silence cues.
2. **Native Sample Rate Fidelity:** Files are decoded at their original container rate (`8 kHz`, `16 kHz`, `44.1 kHz`, `48 kHz`, etc.) via `soundfile` into contiguous `float32` mono waveforms, retaining stereo side energy `0.5 * (L - R)` in `AudioContext`.
3. **Diagnostic Transparency First:** Raw peak amplitude, RMS, DC offset, clipping ratio, non-finite sample repairs (`NaN`/`Inf`), near-silent flags, and heavy clipping flags are captured in `SignalDiagnostics` before DC centering (`x - mean(x)`).
4. **Codec-Aware Calibration:** Lossy containers (`MP3`, `OGG` / `VORBIS`, `OPUS`) introduce MDCT pre-echo ringing and high-frequency subband zeroing; SONAR explicitly flags `is_lossy` in `AudioMetadata`, dampens raw LPC spike confidence (`×0.70`), and caps high-frequency spectral flatness upper bounds cleanly.

---

## 3. 4-Layer Pipeline Architecture

```text
Input File (.wav | .flac | .ogg | .mp3)
   │
   ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ LAYER 1 — Forensic Ingestion (src/core/)                                │
│  formats.py  ─► inspect_audio()    ─► AudioMetadata (size, fmt, lossy)  │
│  loader.py   ─► decode_audio()     ─► DecodedAudio (mono float32, side) │
│  conditioning.py ─► condition_signal() ─► DC-centered + diagnostics     │
│  ingestion.py    ─► ingest_audio() ─► AudioContext                      │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │ AudioContext
   ┌─────────────────┬───────────────┼───────────────┬──────────────────┐
   ▼                 ▼               ▼               ▼                  ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ LAYER 2 — Seven Complementary Detectors (src/detectors/)                │
│  • lpc_residual.py       • energy_silence.py     • spectral_flux.py     │
│  • mfcc_divergence.py    • isolation_forest      • pitch_continuity.py  │
│  • copy_move.py                                                         │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │ list[DetectorResult]
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ LAYER 3 — Alignment, ML Fusion & Localization (src/fusion/)             │
│  normalize.py ─► 10 ms bin-max pooling + MAD/std Z-scores + weights     │
│  ml_scorer.py ─► 33 leak-free local/spectral/step features + HistGBDT   │
│  localize.py  ─► Path A (structural) + Path B (boundary/interval merge) │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │ AnalysisReport
          ┌──────────────────────────┴──────────────────────────┐
          ▼                                                     ▼
┌───────────────────────────────────┐     ┌───────────────────────────────┐
│ FastAPI Backend (api/)            │     │ React + TypeScript UI         │
│  routes.py + serializers.py       │◄───►│  Vite dev proxy /api -> :8000 │
│  1500-pt timeline + 64×240 dB SFT │     │  Plotly.js + History + Triage │
└───────────────────────────────────┘     └───────────────────────────────┘
```

### Core Data Contracts (`src/core/schemas.py`)
- **`AudioContext`**: Combines `samples` (`float32` 1D array), `sample_rate`, `duration_sec`, optional `side_signal`, `AudioMetadata`, and `SignalDiagnostics`.
- **`DetectorResult`**: Standardized output containing `detector_name`, `times_sec`, `raw_scores`, and discrete `DetectorEvent` objects (`event_type`, `t_start`, `t_end`, `score`, `details`).
- **`AnalysisReport`**: JSON-compatible report packaging `metadata`, `diagnostics`, `AnalysisSummary` (`verdict`, `suspicion_score`, `suspicious_region_count`, `primary_indicators`), `list[SuspiciousRegion]`, and `AnalysisTimeline`.

---

## 4. Signal Processing & ML Detection Engines

### Layer 2 Detectors (`src/detectors/`)

| # | Detector | Frame / Hop | Algorithm & Physical Principle | Primary Targets |
|---|---|---|---|---|
| 1 | **`lpc_residual`** | `12 ms` / `3 ms` | First-order pre-emphasis (`0.97`), Hann-windowed FFT autocorrelation, batched Yule-Walker AR(`10..24`), and top-1 vs. local residual impulse ratio gated by frame RMS (`>= 1e-4`). | Hard cuts, abrupt amplitude/phase jumps |
| 2 | **`energy_silence`** | `20 ms` / `10 ms` | Scans within-frame `std <= 1.5e-5` (immune to global DC offset) across runs `>= 50 ms`; ignores leading/trailing container padding (`start == 0` or `end == n_frames - 1`) while flagging internal flatlines bracketed by active audio. | Artificial muted/erased segments |
| 3 | **`spectral_flux`** | `25 ms` / `10 ms` | Noise-floor-stabilized `log1p(mag / noise_floor)`, full-band L2 unit normalization, and L2 shift between `3`-frame left/right averages across full spectrum (`0.6×`) + upper half-band `> sr/4` (`0.8×`). | Spectral discontinuities, tone/bandwidth cuts |
| 4 | **`mfcc_divergence`** | `25 ms` / `10 ms` | `40`-band Slaney Mel filterbank (`src/detectors/_features.py`), skips `C0` (`C1..C19`) for energy invariance, restricts to active speech frames (`rms >= 0.20 * p75`) to prevent pause false alarms, and computes cosine distance across `w = 40` active frames. | Speaker changes & crossfaded environment shifts |
| 5 | **`isolation_forest`** | `25 ms` / `10 ms` | Standardizes per-file `MFCC` + centroid + spectral flatness + high-frequency flatness (`1.8–5.2 kHz`) + ZCR with `MAD`, smooths over `0.30 s` (`30` active frames), and scores negative `IsolationForest` decision margins. | Foreign acoustic cluster insertions |
| 6 | **`pitch_continuity`** | `30 ms` / `10 ms` | Batched FFT autocorrelation $F_0$ tracker (`65–420 Hz`, voicing `>= 0.42`) converted to semitones with `±12` octave-fold protection, fused with higher-quefrency MFCC (`C5..C19`) cosine shifts (`0.35 * pitch_jump + 3.0 * timbre_dist`). | Crossfaded splices swapping speakers smoothly |
| 7 | **`copy_move`** | `25 ms` / `10 ms` | `24`-band Log-Mel cosine self-similarity matrix scanning off-diagonal lags (`>= 0.45 s` apart, `>= 0.28 s` long); globally periodic stationary tones (`>25%` matching lags) are suppressed, and candidates are verified in time domain via FFT Normalized Cross-Correlation (`NCC >= 0.82`). | Duplicated/repeated audio phrases |

### Layer 3 Alignment, Micro-Step Physics & ML Boundary Scorer (`src/fusion/`)

1. **Spike-Preserving Timeline Alignment (`normalize.py`):**
   - Resamples all 7 detectors onto a unified `10 ms` (`100 Hz`) grid via **bin-max pooling** when native hop `< 7.5 ms` (preserving sharp `3 ms` LPC spikes) and linear interpolation otherwise.
   - Computes non-negative robust Z-scores:
     $$z = \max\left(0,\ \frac{x - \text{median}(\text{ref})}{\max(1.4826 \cdot \text{MAD}(\text{ref}),\ 0.75 \cdot \sigma(\text{ref}),\ \text{scale\_floor})}\right)$$
   - Maps Z-scores to bounded `[0, 1]` confidences via calibrated thresholds:
     - `lpc_residual`: `(floor=0.45, z_low=5.0, z_high=18.0)`, weight `1.0` (`0.70` if lossy/heavily clipped)
     - `spectral_flux`: `(0.03, 4.0, 10.5)`, weight `1.0`
     - `mfcc_divergence`: `(0.08, 3.6, 7.5)`, weight `1.15`
     - `isolation_forest`: `(0.015, 2.5, 6.0)`, weight `0.75`
     - `pitch_continuity`: `(0.25, 2.8, 6.0)`, weight `0.90`
     - `energy_silence` & `copy_move`: structural weights `1.25`

2. **Micro-Step Physics & Leak-Free 33-Feature ML Boundary Scorer (`ml_scorer.py`):**
   - Computes auxiliary high-specificity cues directly on the `10 ms` grid:
     - **`step1`**: 1-sample isolated difference ratio $|x[n] - x[n-1]|$ relative to the max of 6 immediate neighbors plus an utterance-RMS floor (`max(0.002, 0.04 * rms)`).
     - **`step_sc`**: Signed linear-extrapolation discontinuity gap $|(1.5 x[k-1] - 0.5 x[k-2]) - (1.5 x[k] - 0.5 x[k+1])|$ relative to flanking second-difference noise.
     - **`lpc_g`**: Side-RMS-gated LPC residual crest factor (`min(rms_L, rms_R) >= 0.12 * scale`).
     - **`fexc` / `fedge`**: Active-speech high-frequency spectral flatness (`[1800 Hz .. min(5200 Hz, 0.34*sr)]`) excess over file baseline and `0.30 s` left/right shift edge.
   - Feeds **33 strictly local/scale-invariant features** (including `1.2 s` rolling-median prominences and cross-cue interactions, deliberately excluding `duration_sec`, `is_lossy`, and `file_max` ratios) into a trained **`HistGradientBoostingClassifier`** (`models/boundary_clf.joblib`) calibrated on speaker-disjoint clips (`data/train_clean/`).

---

## 5. Multi-Cue Fusion, Sensitivity Presets & Scoring

`localize_and_fuse()` combines two complementary paths:

- **Path A (Structural Events):** Confirmed `digital_silence` and `copy_move_match` detections map directly to interval `SuspiciousRegion` entries (`confidence: 0.75–0.99`).
- **Path B (Multi-Cue & ML Boundary Localization):** Applies local tolerance windows (`±40 ms` for LPC/Flux, `±60 ms` for `step1`, `±100 ms` for Pitch/Isolation Forest, `±150 ms` for MFCC) and requires multi-cue corroboration, strong micro-step isolation, entry/exit MFCC peak pairing (`0.35 s .. 2.80 s`), or calibrated ML confirmation (`ml_only` or `±120 ms` ML + physical cue corroboration). Adjacent boundary hits (`0.35 s .. 2.80 s`) with interior divergence merge into a `splice_interval`.

### Live Sensitivity Presets (`_SENSITIVITY_PRESETS`)

| Preset | `mfcc_micro_z` | `micro_lpc_z` / `flux_z` | `step1` / `step_sc` | `ml_prob_thr` | `ml_combo_thr` | Recommended Use |
|---|---|---|---|---|---|---|
| **`strict`** | `5.40` | `12.0` / `7.8` | `4.45` / `7.20` | `0.985` | `0.88` | Fewest false alarms on expressive clean speech |
| **`balanced`** *(default)* | `5.25` | `9.0` / `7.0` | `4.20` / `6.75` | `0.978` | `0.69` | General forensic screening across all formats |
| **`high`** | `4.20` | `6.5` / `5.8` | `3.80` / `6.10` | `0.860` | `0.55` | Subtle crossfades & low-amplitude splices |

### File-Level Suspicion Score & Verdict Mapping
- **No regions flagged:** `Verdict = "Clean"`, `suspicion_score = clip(bg_peak * 25.0, 0.0, 22.0)`
- **Regions flagged:** `suspicion_score = clip(max_conf * 85.0 + min(12, 4 * (n_cues - 1)) + min(8, 4 * (n_regions - 1)), 25.0, 99.0)`
  - `25.0 – 49.99` → **Low Suspicion**
  - `50.0 – 74.99` → **Moderate Suspicion**
  - `75.0 – 99.00` → **High Suspicion**

---

## 6. Quantitative Benchmark & Validation

### Supervised ML Training (Disjoint Speaker Split)
- **Dataset:** `data/train_clean/` (`48` clips across `9` disjoint speakers; zero speaker overlap with `data/clean/` or `data/tampered/`).
- **Training Frames:** `120,987` 10 ms frames (`5,460` boundary positives across `.wav`, `.flac`, `.ogg`, `.mp3`).
- **Speaker-Grouped Validation:** `val_roc_auc = 0.8497` | `val_pr_auc = 0.5116`.

### Unseen 90-File Layer 5A Benchmark (`balanced` default, `tol = ±250 ms`, `30.65 s` runtime)

#### Overall Metrics
| Metric | Value |
|---|---|
| **Overall File Accuracy** | **90.0%** (`0.900`) |
| **Precision** | **0.861** |
| **Recall** | **0.925** (`37 / 40` manipulated files detected) |
| **F1 Score** | **0.892** |
| **Clean False Positive Rate** | **12.0%** (`6 / 50` clean files flagged) |
| **Boundary Recall (`±250 ms`)** | **0.611** |
| **Mean Interval IoU** | **0.405** |

#### Breakdown by Tampering Mechanism
| Tamper Type | Files | Flagged | Boundary Recall | Mean Error (ms) | Mean IoU | Frame F1 |
|---|---|---|---|---|---|---|
| `clean` | 50 | `6` (`12.0% FPR`) | — | — | — | — |
| `copy_move` | 8 | **8 / 8 (`100.0%`)** | `0.625` | `71.0` | `0.585` | `0.709` |
| `digital_silence` | 8 | **8 / 8 (`100.0%`)** | `1.000` | `10.4` | `0.939` | `0.968` |
| `hard_cut` | 8 | **8 / 8 (`100.0%`)** | `0.750` | `71.7` | — | — |
| `external_splice` | 8 | **7 / 8 (`87.5%`)** | `0.250` | `73.3` | `0.035` | `0.065` |
| `crossfade_splice` | 8 | **6 / 8 (`75.0%`)** | `0.500` | `68.9` | `0.060` | `0.108` |

#### Breakdown by Container Format
| Format | Files | Accuracy | F1 | Clean FPR | Boundary Recall | Mean IoU |
|---|---|---|---|---|---|---|
| `WAV` (Lossless) | 35 | **91.4%** | `0.939` | `10.0%` | `0.644` | `0.424` |
| `MP3` (Lossy) | 10 | **90.0%** | `0.909` | `20.0%` | `0.667` | `0.417` |
| `OGG` (Lossy) | 10 | **90.0%** | `0.909` | `20.0%` | `0.444` | `0.316` |
| `FLAC` (Lossless) | 35 | **88.6%** | `0.667` | `10.0%` | `0.556` | `0.385` |

---

## 7. REST API Reference & Response Schema

### Endpoints

| Method | Path | Parameters | Description |
|---|---|---|---|
| `GET` | `/api/health` | — | Service health, supported formats, and active detector list (7 detectors). |
| `POST` | `/api/analyze` | `file` (form-data), `sensitivity` (`strict` \| `balanced` \| `high`) | Runs full Layers 1–3 pipeline; returns JSON report, downsampled `1500`-pt timeline, and `64×240` dB spectrogram. |
| `GET` | `/api/benchmark` | — | Returns cached `data/evaluation_report.json` summary when present (`{"available": false}` otherwise). |

### Example Request
```bash
curl -X POST "http://127.0.0.1:8000/api/analyze?sensitivity=high" \
  -F "file=@crossfade_splice_03.ogg"
```

### Example Response Structure (Abbreviated)
```json
{
  "metadata": {
    "filename": "crossfade_splice_03.ogg",
    "audio_format": "OGG",
    "subtype": "VORBIS",
    "sample_rate": 16000,
    "frames": 61760,
    "channels": 1,
    "duration_sec": 3.86,
    "is_lossy": true,
    "file_size_bytes": 41280
  },
  "diagnostics": {
    "raw_peak": 0.6231,
    "raw_rms": 0.0942,
    "dc_offset": -0.00012,
    "clipping_ratio": 0.0,
    "non_finite_count": 0,
    "is_near_silent": false,
    "is_heavily_clipped": false
  },
  "summary": {
    "verdict": "High Suspicion",
    "suspicion_score": 87.7,
    "suspicious_region_count": 2,
    "primary_indicators": ["mfcc_divergence", "ml_boundary_classifier", "pitch_continuity"]
  },
  "suspicious_regions": [
    {
      "region_id": 1,
      "region_type": "boundary_cut",
      "t_start": 1.575,
      "t_end": 1.575,
      "peak_time": 1.575,
      "confidence": 0.89,
      "evidence": ["mfcc_divergence", "ml_boundary_classifier"],
      "notes": "Localized discontinuity at 1.58s (mfcc_divergence, ml_boundary_classifier)"
    }
  ],
  "timeline": {
    "times_sec": [0.005, 0.015, "..."],
    "waveform_envelope": [0.001, 0.002, "..."],
    "fused_boundary_score": [0.04, 0.05, "..."],
    "fused_region_score": [0.0, 0.0, "..."],
    "detector_scores": { "lpc_residual": ["..."], "pitch_continuity": ["..."] }
  },
  "spectrogram": {
    "times_sec": [0.0125, "..."],
    "freqs_hz": [125.0, "..."],
    "z_db": [["..."]]
  }
}
```

### Error Handling Matrix
| HTTP Status | Condition |
|---|---|
| `400 Bad Request` | Empty 0-byte upload, corrupt container header, invalid geometry, or duration `< 0.5 s`. |
| `413 Payload Too Large` | File size exceeds `100 MB` (`DEFAULT_MAX_FILE_SIZE_BYTES`). |
| `415 Unsupported Media Type` | Extension not in `{.wav, .flac, .ogg, .mp3}`. |
| `422 Unprocessable Entity` | `sensitivity` query parameter not in `strict | balanced | high`. |

---

## 8. Installation, Usage & Model Training

### Prerequisites
- **Python 3.12+** (with virtual environment recommended)
- **Node.js 18+** and **npm**

### Backend Setup & Launch
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

### Frontend Setup & Launch
```bash
cd frontend
npm install
npm run dev -- --host 127.0.0.1 --port 5173
```
Open **`http://127.0.0.1:5173/`**. Vite's dev proxy automatically routes `/api/*` to `http://127.0.0.1:8000`.

### Python Library & CLI Tools
```python
from src.core.pipeline import analyze_audio

report = analyze_audio("sample.flac", sensitivity="balanced")
print(report.summary)
```

```bash
# Run Layer 5A offline benchmark against labeled CSV manifests
python -m src.evaluation.benchmark \
  --clean-dir data/clean \
  --tampered-dir data/tampered \
  --tolerance 0.250 \
  --out data/evaluation_report.json

# Retrain HistGradientBoostingClassifier strictly on disjoint clean speech clips
python -m src.training.train_boundary_model \
  --clean-dir data/train_clean \
  --out models/boundary_clf.joblib \
  --seed 42
```

---

## 9. Project Structure

```text
AUDIO PRO/
├── api/
│   ├── main.py                  # FastAPI entrypoint, CORS & custom exception handlers
│   ├── routes.py                # REST endpoints: /api/health, /api/analyze, /api/benchmark
│   └── serializers.py           # Bin-max timeline downsampling (1500 pts) & 64×240 dB spectrogram
├── docs/
│   └── screenshots/             # Workbench screenshots embedded in README
│       ├── ui-overview.png
│       ├── signal-timeline.png
│       └── flagged-regions.png
├── frontend/
│   ├── index.html
│   ├── package.json
│   ├── vite.config.ts           # /api proxy configuration -> 127.0.0.1:8000
│   └── src/
│       ├── App.tsx              # Upload, sensitivity presets, history, Plotly layout, cards
│       ├── explanations.ts      # Dual plain-English & technical detector dictionaries
│       ├── styles.css           # Calm matte graphite & slate-indigo studio theme
│       ├── types.ts             # TypeScript API & UI state contracts
│       └── components/
│           └── PlotlyChart.tsx  # Responsive Plotly wrapper with click-to-seek handler
├── models/
│   └── boundary_clf.joblib      # Trained HistGradientBoostingClassifier artifact
├── src/
│   ├── core/
│   │   ├── conditioning.py      # Non-finite repair, DC centering, diagnostics
│   │   ├── formats.py           # Container validation & AudioMetadata inspection
│   │   ├── ingestion.py         # Layer 1 orchestration facade -> AudioContext
│   │   ├── loader.py            # Native-rate soundfile decode & stereo side extraction
│   │   ├── pipeline.py          # End-to-end analyze_audio(path, sensitivity=...)
│   │   └── schemas.py           # Immutable cross-layer dataclasses & JSON helpers
│   ├── detectors/
│   │   ├── _features.py         # Shared Slaney-style Mel filterbank builder
│   │   ├── copy_move.py         # Detector 7: Mel self-similarity + FFT NCC verification
│   │   ├── energy_silence.py    # Detector 2: DC-invariant internal flatline detection
│   │   ├── lpc_residual.py      # Detector 1: Yule-Walker LPC prediction residual impulse check
│   │   ├── mfcc_divergence.py   # Detectors 4 & 5: Active MFCC divergence & Isolation Forest
│   │   ├── pitch_continuity.py  # Detector 6: Octave-safe autocorrelation F0 & timbre shifts
│   │   └── spectral_flux.py     # Detector 3: Full-band & >sr/4 log-STFT discontinuity flux
│   ├── evaluation/
│   │   ├── benchmark.py         # Layer 5A CLI benchmark runner
│   │   └── metrics.py           # File accuracy/F1, ±tol boundary recall, interval IoU, frame F1
│   ├── fusion/
│   │   ├── localize.py          # Multi-cue fusion, sensitivity presets & region pairing
│   │   ├── ml_scorer.py         # 33-feature extractor, step1/step_sc micro-cues & ML scoring
│   │   └── normalize.py         # 10 ms timeline alignment & MAD+std Z-score normalization
│   └── training/
│       └── train_boundary_model.py  # Speaker-disjoint synthetic splice generator & GBDT trainer
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 10. Testing & Verification

The automated test suite (`57` tests across Layer 1, every Layer 2 detector, Layer 3 fusion, E2E multi-format pipelines, ML scorer fallbacks, evaluation metrics, and FastAPI upload validation) and production frontend build both pass cleanly:

```bash
# Run full Python unit & integration test suite (57 tests)
python -m unittest discover -s tests -v

# Type-check and build optimized frontend bundle
npm --prefix frontend run build
```

Verified behaviors include:
- Exact timestamp accuracy across `.wav` (`PCM_16`, `PCM_24`, `FLOAT`), `.flac`, `.ogg`, and `.mp3` at `16 kHz` and `48 kHz` stereo/mono.
- Zero false alarms on pure stationary tones, near-silent recordings, DC-biased waveforms, and leading/trailing container zero padding.
- Graceful HTTP `400`, `413`, `415`, and `422` responses on empty, corrupt (`.wav`, `.ogg`, `.mp3`), short (`< 0.5 s`), oversized, or unsupported uploads, plus graceful fallback when `boundary_clf.joblib` is absent.

---

## 11. Known Scope & Forensic Limitations

- **Statistical Precision/Recall Trade-Off:** Natural expressive speech contains stop consonants (`/p, t, k/`), glottal clicks, and breath pauses that can activate boundary cues (`12.0%` clean FPR in `balanced` mode), while crossfaded splices between similar acoustic environments can sit below `balanced` thresholds (`75.0%` crossfade detection in `balanced`). Use **`Strict`** for high-precision screening or **`High`** for deep forensic inspection.
- **Copy-Move Duration Floor:** `detect_copy_move()` enforces a minimum clone duration of `0.28 s` and minimum source-to-target separation of `0.45 s` to reject natural periodic vocal harmonics.
- **Upload Limits:** Files must be at least `0.5 s` long and at most `100 MB`.
- **Verification Scope:** SONAR provides quantitative forensic cues and localized evidence for human analyst review rather than legally standalone proof of tampering.
