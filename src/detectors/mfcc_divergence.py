"""Detector 4: Macro sliding-window MFCC divergence and unsupervised Isolation Forest."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.fft import dct
from sklearn.ensemble import IsolationForest

from src.core.schemas import AudioContext, DetectorEvent, DetectorResult
from src.detectors._features import build_mel_filterbank


@dataclass(frozen=True)
class _AcousticFeatures:
    times_sec: np.ndarray
    rms: np.ndarray
    mfcc: np.ndarray
    centroid: np.ndarray
    flatness: np.ndarray
    flat_hf: np.ndarray
    zcr: np.ndarray
    active_indices: np.ndarray


def _extract_acoustic_features(
    context: AudioContext,
    *,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
    n_mfcc: int = 20,
) -> _AcousticFeatures | None:
    """Extract frame-level MFCCs (C1..C_n-1), centroid, flatness, and ZCR."""
    x = context.samples
    sr = context.sample_rate
    win_len = max(32, int(round(frame_ms * 1e-3 * sr)))
    hop_len = max(1, int(round(hop_ms * 1e-3 * sr)))
    if x.size < win_len or context.diagnostics.is_near_silent:
        return None

    n_frames = 1 + (x.size - win_len) // hop_len
    frame_starts = np.arange(n_frames, dtype=np.int64)[:, None] * hop_len
    idx = frame_starts + np.arange(win_len, dtype=np.int64)[None, :]
    frames = x[idx].astype(np.float64)

    rms = np.sqrt(np.mean(np.square(frames), axis=1))
    times_sec = (np.arange(n_frames, dtype=np.float64) * hop_len + 0.5 * win_len) / float(sr)

    hann = np.hanning(win_len)
    n_fft = 1 << (win_len - 1).bit_length()
    mag = np.abs(np.fft.rfft(frames * hann[None, :], n=n_fft, axis=1))
    power = np.square(mag) + 1e-12

    fb = build_mel_filterbank(sr, n_fft, n_mels=40)
    mel_energy = np.log(power @ fb.T + 1e-10)
    # Skip C0 (overall loudness) so environment/timbre tracking stays energy-invariant.
    mfcc = dct(mel_energy, type=2, axis=1, norm="ortho")[:, 1:n_mfcc]

    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
    mag_sum = np.sum(mag, axis=1) + 1e-12
    centroid = (mag @ freqs) / (mag_sum * (sr / 2.0))
    flatness = np.exp(np.mean(np.log(power), axis=1)) / np.mean(power, axis=1)
    hf_mask = (freqs >= 1800.0) & (freqs <= min(5200.0, 0.34 * float(sr)))
    if not np.any(hf_mask):
        hf_mask = freqs >= 0.25 * float(sr)
    sub_hf = np.square(mag[:, hf_mask]) + 1e-12
    flat_hf = np.exp(np.mean(np.log(sub_hf), axis=1)) / np.mean(sub_hf, axis=1)
    signs = frames >= 0.0
    zcr = np.mean(signs[:, 1:] != signs[:, :-1], axis=1)

    active_thresh = max(1e-4, 0.20 * float(np.percentile(rms, 75)))
    active_indices = np.flatnonzero(rms >= active_thresh)

    return _AcousticFeatures(
        times_sec=times_sec,
        rms=rms,
        mfcc=mfcc,
        centroid=centroid,
        flatness=flatness,
        flat_hf=flat_hf,
        zcr=zcr,
        active_indices=active_indices,
    )


def _extract_events(
    times_sec: np.ndarray,
    raw_scores: np.ndarray,
    *,
    event_type: str,
    z_threshold: float,
    min_raw_score: float,
    min_scale: float,
    merge_gap_sec: float,
    min_duration_sec: float = 0.0,
) -> list[DetectorEvent]:
    """Convert continuous score peaks above robust Z and raw thresholds into events."""
    if raw_scores.size == 0:
        return []
    nz = raw_scores[raw_scores > 0.0]
    med = float(np.median(nz)) if nz.size else 0.0
    mad = float(np.median(np.abs(nz - med))) if nz.size else 0.0
    scale = max(1.4826 * mad, min_scale)
    z = np.maximum(0.0, (raw_scores - med) / scale)

    hits = np.flatnonzero((z >= z_threshold) & (raw_scores >= min_raw_score))
    if hits.size == 0:
        return []

    events: list[DetectorEvent] = []
    start = int(hits[0])
    end = int(hits[0])
    for idx in hits[1:]:
        i = int(idx)
        if (times_sec[i] - times_sec[end]) <= merge_gap_sec:
            end = i
        else:
            t0 = round(float(times_sec[start]), 4)
            t1 = round(float(times_sec[end]), 4)
            if (t1 - t0) >= min_duration_sec:
                peak_i = start + int(np.argmax(raw_scores[start : end + 1]))
                events.append(
                    DetectorEvent(
                        event_type=event_type,
                        t_start=t0,
                        t_end=t1,
                        score=round(float(z[peak_i]), 4),
                        details={"raw_score": round(float(raw_scores[peak_i]), 4)},
                    )
                )
            start = i
            end = i

    t0 = round(float(times_sec[start]), 4)
    t1 = round(float(times_sec[end]), 4)
    if (t1 - t0) >= min_duration_sec:
        peak_i = start + int(np.argmax(raw_scores[start : end + 1]))
        events.append(
            DetectorEvent(
                event_type=event_type,
                t_start=t0,
                t_end=t1,
                score=round(float(z[peak_i]), 4),
                details={"raw_score": round(float(raw_scores[peak_i]), 4)},
            )
        )
    return events


def detect_mfcc_divergence(
    context: AudioContext,
    *,
    window_active_frames: int = 40,
    event_z_threshold: float = 2.5,
    min_raw_score: float = 0.25,
) -> DetectorResult:
    """Detect macro acoustic-environment shifts via active-speech MFCC window divergence.

    Restricts comparison to active speech/signal frames so natural breath pauses
    do not cause speech-vs-silence false spikes, then measures cosine distance
    between left and right macro MFCC mean vectors. Effective even when a
    crossfade smooths away micro waveform clicks.

    Args:
        context: Layer 1 ``AudioContext``.
        window_active_frames: Nominal half-window size in active frames (~0.40 s).
        event_z_threshold: Robust Z-score threshold for boundary shift events.
        min_raw_score: Minimum cosine divergence required to emit an event.

    Returns:
        ``DetectorResult`` with ``detector_name="mfcc_divergence"``.
    """
    feats = _extract_acoustic_features(context)
    if feats is None or feats.active_indices.size < 16:
        times = np.array([round(context.duration_sec * 0.5, 4)], dtype=np.float64)
        return DetectorResult(
            detector_name="mfcc_divergence",
            times_sec=times,
            raw_scores=np.array([0.0], dtype=np.float64),
        )

    am = feats.mfcc[feats.active_indices]
    n_act, d = am.shape
    w = min(window_active_frames, max(6, n_act // 5))
    div_act = np.zeros(n_act, dtype=np.float64)

    if n_act > 2 * w:
        cs = np.zeros((n_act + 1, d), dtype=np.float64)
        np.cumsum(am, axis=0, out=cs[1:])
        idx = np.arange(w, n_act - w)
        mu_left = (cs[idx] - cs[idx - w]) / float(w)
        mu_right = (cs[idx + w] - cs[idx]) / float(w)
        u_left = mu_left / np.maximum(np.linalg.norm(mu_left, axis=1, keepdims=True), 1e-9)
        u_right = mu_right / np.maximum(np.linalg.norm(mu_right, axis=1, keepdims=True), 1e-9)
        div_act[idx] = np.clip(1.0 - np.sum(u_left * u_right, axis=1), 0.0, 2.0)

    raw_scores = np.interp(feats.times_sec, feats.times_sec[feats.active_indices], div_act)
    events = _extract_events(
        feats.times_sec,
        raw_scores,
        event_type="mfcc_environment_shift",
        z_threshold=event_z_threshold,
        min_raw_score=min_raw_score,
        min_scale=0.05,
        merge_gap_sec=0.25,
    )
    return DetectorResult(
        detector_name="mfcc_divergence",
        times_sec=feats.times_sec,
        raw_scores=raw_scores,
        events=events,
    )


def detect_isolation_forest(
    context: AudioContext,
    *,
    block_frames: int = 30,
    random_state: int = 42,
    event_z_threshold: float = 3.0,
    min_raw_score: float = 0.04,
) -> DetectorResult:
    """Detect segments deviating from the file's dominant acoustic cluster via Isolation Forest.

    Fits an unsupervised ``IsolationForest`` on rolling-mean acoustic feature
    blocks (MFCCs + spectral centroid + flatness + ZCR) within this single
    recording alone—requiring no external training dataset.

    Args:
        context: Layer 1 ``AudioContext``.
        block_frames: Rolling-average smoothing width in active frames (~0.20 s).
        random_state: Seed for deterministic Isolation Forest results.
        event_z_threshold: Robust Z-score threshold for outlier region events.
        min_raw_score: Minimum positive anomaly margin required for events.

    Returns:
        ``DetectorResult`` with ``detector_name="isolation_forest"``.
    """
    feats = _extract_acoustic_features(context)
    if feats is None or feats.active_indices.size < 20:
        times = np.array([round(context.duration_sec * 0.5, 4)], dtype=np.float64)
        return DetectorResult(
            detector_name="isolation_forest",
            times_sec=times,
            raw_scores=np.array([0.0], dtype=np.float64),
        )

    act = feats.active_indices
    feature_mat = np.column_stack(
        [
            feats.mfcc[act],
            feats.centroid[act],
            feats.flatness[act],
            feats.flat_hf[act],
            feats.zcr[act],
        ]
    )
    # If raw acoustic features barely vary across the file, the signal is stationary.
    if float(np.max(np.std(feature_mat[:, :-4], axis=0))) < 0.25:
        return DetectorResult(
            detector_name="isolation_forest",
            times_sec=feats.times_sec,
            raw_scores=np.zeros_like(feats.times_sec),
        )

    # Standardize each feature dimension within the file before smoothing/fitting.
    col_med = np.median(feature_mat, axis=0)
    col_mad = np.median(np.abs(feature_mat - col_med), axis=0)
    col_scale = np.maximum(1.4826 * col_mad, 0.1)
    norm_mat = (feature_mat - col_med) / col_scale

    n_act, d = norm_mat.shape
    k = min(block_frames, max(4, n_act // 6))
    cs = np.zeros((n_act + 1, d), dtype=np.float64)
    np.cumsum(norm_mat, axis=0, out=cs[1:])
    smoothed = (cs[k:] - cs[:-k]) / float(k)

    if smoothed.shape[0] < 8:
        return DetectorResult(
            detector_name="isolation_forest",
            times_sec=feats.times_sec,
            raw_scores=np.zeros_like(feats.times_sec),
        )

    model = IsolationForest(
        n_estimators=100,
        contamination="auto",
        random_state=random_state,
    )
    model.fit(smoothed)
    margin = np.maximum(0.0, -model.decision_function(smoothed))

    anom_act = np.zeros(n_act, dtype=np.float64)
    offset = k // 2
    anom_act[offset : offset + margin.size] = margin
    raw_scores = np.interp(feats.times_sec, feats.times_sec[act], anom_act)

    events = _extract_events(
        feats.times_sec,
        raw_scores,
        event_type="acoustic_cluster_outlier",
        z_threshold=event_z_threshold,
        min_raw_score=min_raw_score,
        min_scale=0.015,
        merge_gap_sec=0.25,
        min_duration_sec=0.15,
    )
    return DetectorResult(
        detector_name="isolation_forest",
        times_sec=feats.times_sec,
        raw_scores=raw_scores,
        events=events,
    )
