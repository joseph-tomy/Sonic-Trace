"""Detector 3: STFT high-frequency and spectral discontinuity detection."""

from __future__ import annotations

import numpy as np

from src.core.schemas import AudioContext, DetectorEvent, DetectorResult


def _window_mean(arr: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute left [i-w, i) and right [i, i+w) mean vectors along axis 0 in O(N)."""
    n, d = arr.shape
    csum = np.zeros((n + 1, d), dtype=np.float64)
    np.cumsum(arr, axis=0, out=csum[1:])
    left = np.zeros_like(arr, dtype=np.float64)
    right = np.zeros_like(arr, dtype=np.float64)
    if n > 2 * width:
        idx = np.arange(width, n - width)
        left[idx] = (csum[idx] - csum[idx - width]) / float(width)
        right[idx] = (csum[idx + width] - csum[idx]) / float(width)
    return left, right


def _extract_spectral_events(
    times_sec: np.ndarray,
    raw_scores: np.ndarray,
    z_threshold: float,
    min_raw_score: float = 0.25,
    merge_gap_sec: float = 0.06,
) -> list[DetectorEvent]:
    """Group adjacent high-Z-score spectral flux frames into discrete boundary events."""
    if raw_scores.size == 0:
        return []
    med = float(np.median(raw_scores))
    mad = float(np.median(np.abs(raw_scores - med)))
    scale = max(1.4826 * mad, 0.02)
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
            peak_i = start + int(np.argmax(raw_scores[start : end + 1]))
            events.append(
                DetectorEvent(
                    event_type="spectral_discontinuity",
                    t_start=round(float(times_sec[start]), 4),
                    t_end=round(float(times_sec[end]), 4),
                    score=round(float(z[peak_i]), 4),
                    details={"raw_score": round(float(raw_scores[peak_i]), 4)},
                )
            )
            start = i
            end = i

    peak_i = start + int(np.argmax(raw_scores[start : end + 1]))
    events.append(
        DetectorEvent(
            event_type="spectral_discontinuity",
            t_start=round(float(times_sec[start]), 4),
            t_end=round(float(times_sec[end]), 4),
            score=round(float(z[peak_i]), 4),
            details={"raw_score": round(float(raw_scores[peak_i]), 4)},
        )
    )
    return events


def detect_spectral_flux(
    context: AudioContext,
    *,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
    smooth_frames: int = 3,
    min_frame_rms: float = 1e-4,
    event_z_threshold: float = 4.0,
) -> DetectorResult:
    """Detect abrupt spectral and high-frequency shifts via STFT spectral flux.

    Computes noise-floor-stabilized log-magnitude STFT spectra, normalizes each
    frame by its full-band L2 norm (preventing empty high-frequency bands from
    amplifying quantization noise), and measures the L2 distance between
    short left and right local spectral averages across both full-band and
    upper-half-band (``> sr / 4``) bins.

    Args:
        context: Layer 1 ``AudioContext``.
        frame_ms: STFT window duration in milliseconds.
        hop_ms: Frame hop in milliseconds.
        smooth_frames: Number of frames averaged on each side of ``t`` to suppress
            frame-to-frame stochastic noise jitter.
        min_frame_rms: Quiet-frame floor below which spectral flux is zeroed.
        event_z_threshold: Robust Z-score threshold for candidate boundary events.

    Returns:
        ``DetectorResult`` with ``detector_name="spectral_flux"``.
    """
    x = context.samples
    sr = context.sample_rate
    win_len = max(32, int(round(frame_ms * 1e-3 * sr)))
    hop_len = max(1, int(round(hop_ms * 1e-3 * sr)))

    if x.size < win_len or context.diagnostics.is_near_silent:
        times = np.array([round(context.duration_sec * 0.5, 4)], dtype=np.float64)
        return DetectorResult(
            detector_name="spectral_flux",
            times_sec=times,
            raw_scores=np.array([0.0], dtype=np.float64),
        )

    n_frames = 1 + (x.size - win_len) // hop_len
    frame_starts = np.arange(n_frames, dtype=np.int64)[:, None] * hop_len
    idx = frame_starts + np.arange(win_len, dtype=np.int64)[None, :]
    raw_frames = x[idx].astype(np.float64)

    rms = np.sqrt(np.mean(np.square(raw_frames), axis=1))
    hann = np.hanning(win_len)
    n_fft = 1 << (win_len - 1).bit_length()
    mag = np.abs(np.fft.rfft(raw_frames * hann[None, :], n=n_fft, axis=1))

    active_rms = rms[rms > min_frame_rms]
    noise_floor = max(1e-4, 0.05 * float(np.median(active_rms))) if active_rms.size else 1e-4
    log_spec = np.log1p(mag / noise_floor)

    # Full-band unit normalization avoids boosting empty HF quantization dust.
    norms = np.linalg.norm(log_spec, axis=1, keepdims=True)
    unit_spec = np.where(norms > 1e-6, log_spec / np.maximum(norms, 1e-6), 0.0)

    w = max(1, int(smooth_frames))
    left_spec, right_spec = _window_mean(unit_spec, w)
    hf_start = max(1, unit_spec.shape[1] // 2)

    diff = right_spec - left_spec
    full_flux = np.linalg.norm(diff, axis=1)
    hf_flux = np.linalg.norm(diff[:, hf_start:], axis=1)

    raw_scores = np.where(rms >= min_frame_rms, 0.6 * full_flux + 0.8 * hf_flux, 0.0)
    if n_frames > 2 * w:
        raw_scores[:w] = 0.0
        raw_scores[-w:] = 0.0

    times_sec = (np.arange(n_frames, dtype=np.float64) * hop_len + 0.5 * win_len) / float(sr)
    events = _extract_spectral_events(times_sec, raw_scores, z_threshold=event_z_threshold)

    return DetectorResult(
        detector_name="spectral_flux",
        times_sec=times_sec,
        raw_scores=raw_scores,
        events=events,
    )
