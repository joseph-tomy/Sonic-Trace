"""Detector 1: Micro-discontinuity and phase/click detection via LPC residual."""

from __future__ import annotations

import numpy as np

from src.core.schemas import AudioContext, DetectorEvent, DetectorResult


def _robust_z_scores(values: np.ndarray, min_scale: float = 0.25) -> np.ndarray:
    """Compute non-negative robust Z-scores using median and MAD with a scale floor."""
    if values.size == 0:
        return values
    med = float(np.median(values))
    mad = float(np.median(np.abs(values - med)))
    scale = max(1.4826 * mad, float(np.std(values)), min_scale)
    return np.maximum(0.0, (values - med) / scale)


def _extract_peak_events(
    times_sec: np.ndarray,
    raw_scores: np.ndarray,
    z_threshold: float,
    min_raw_score: float = 3.0,
    merge_gap_sec: float = 0.05,
) -> list[DetectorEvent]:
    """Group adjacent high-Z-score frames into discrete spike events."""
    z = _robust_z_scores(raw_scores)
    hits = np.flatnonzero((z >= z_threshold) & (raw_scores >= min_raw_score))
    if hits.size == 0:
        return []

    events: list[DetectorEvent] = []
    group_start = hits[0]
    group_end = hits[0]

    for idx in hits[1:]:
        if (times_sec[idx] - times_sec[group_end]) <= merge_gap_sec:
            group_end = idx
        else:
            peak_idx = group_start + int(np.argmax(raw_scores[group_start : group_end + 1]))
            events.append(
                DetectorEvent(
                    event_type="lpc_discontinuity",
                    t_start=round(float(times_sec[group_start]), 4),
                    t_end=round(float(times_sec[group_end]), 4),
                    score=round(float(z[peak_idx]), 4),
                    details={"raw_score": round(float(raw_scores[peak_idx]), 4)},
                )
            )
            group_start = idx
            group_end = idx

    peak_idx = group_start + int(np.argmax(raw_scores[group_start : group_end + 1]))
    events.append(
        DetectorEvent(
            event_type="lpc_discontinuity",
            t_start=round(float(times_sec[group_start]), 4),
            t_end=round(float(times_sec[group_end]), 4),
            score=round(float(z[peak_idx]), 4),
            details={"raw_score": round(float(raw_scores[peak_idx]), 4)},
        )
    )
    return events


def detect_lpc_residual(
    context: AudioContext,
    *,
    frame_ms: float = 12.0,
    hop_ms: float = 3.0,
    lpc_order: int | None = None,
    pre_emphasis: float = 0.97,
    min_frame_rms: float = 1e-4,
    event_z_threshold: float = 4.0,
) -> DetectorResult:
    """Detect abrupt sample/phase discontinuities using Linear Predictive Coding residual spikes.

    Fits an autoregressive LPC filter per short overlapping frame via batched
    Yule-Walker equations, computes the sample-level prediction residual ``e[n]``,
    and scores isolated impulse spikes (top-1 residual over local top-k mean) that
    characterize unsmoothed cuts and splice edges.

    Args:
        context: Layer 1 ``AudioContext`` containing DC-centered float32 mono samples.
        frame_ms: Analysis window duration in milliseconds.
        hop_ms: Step between consecutive frames in milliseconds.
        lpc_order: Autoregressive filter order. Defaults to ~1 per kHz (clamped 10..24).
        pre_emphasis: First-order pre-emphasis factor emphasizing high-frequency jumps.
        min_frame_rms: Quiet-frame energy floor below which residual spikes are zeroed.
        event_z_threshold: Robust Z-score threshold for emitting candidate spike events.

    Returns:
        ``DetectorResult`` with ``detector_name="lpc_residual"``.
    """
    x = context.samples
    sr = context.sample_rate

    order = lpc_order if lpc_order is not None else max(10, min(24, int(round(sr / 1000.0))))
    win_len = max(order + 16, int(round(frame_ms * 1e-3 * sr)))
    hop_len = max(1, int(round(hop_ms * 1e-3 * sr)))

    if x.size < win_len:
        times = np.array([round(context.duration_sec * 0.5, 4)], dtype=np.float64)
        scores = np.array([0.0], dtype=np.float64)
        return DetectorResult(detector_name="lpc_residual", times_sec=times, raw_scores=scores)

    # Pre-emphasis amplifies high-frequency sample step discontinuities without adding a y[0] edge jump.
    y = x[1:].astype(np.float64) - pre_emphasis * x[:-1].astype(np.float64)

    n_frames = 1 + (y.size - win_len) // hop_len
    frame_starts = np.arange(n_frames, dtype=np.int64)[:, None] * hop_len
    idx = frame_starts + np.arange(win_len, dtype=np.int64)[None, :]
    frames = y[idx]

    # Autocorrelation via zero-padded FFT for fast batched Yule-Walker LPC estimation.
    hann = np.hanning(win_len)
    windowed = frames * hann[None, :]
    n_fft = 1 << (2 * win_len - 1).bit_length()
    spec = np.fft.rfft(windowed, n=n_fft, axis=1)
    acf = np.fft.irfft(spec * np.conj(spec), n=n_fft, axis=1)[:, : order + 1]

    r0 = np.maximum(acf[:, 0], 1e-12)
    lag_diff = np.abs(np.arange(order)[:, None] - np.arange(order)[None, :])
    eye = np.eye(order, dtype=np.float64)[None, :, :]
    toeplitz_r = acf[:, lag_diff] + (1e-6 * r0)[:, None, None] * eye
    a_tail = np.linalg.solve(toeplitz_r, (-acf[:, 1:])[..., None])[..., 0]

    # Evaluate prediction error on unwindowed frame interior [order .. win_len-1].
    lagged_views = np.lib.stride_tricks.sliding_window_view(frames, order, axis=1)[:, :-1, ::-1]
    pred = np.einsum("fp,fmp->fm", a_tail, lagged_views)
    residual = frames[:, order:] + pred

    # Isolated impulse ratio: peak |e| vs. next-largest residuals in the same frame.
    sorted_abs = np.sort(np.abs(residual), axis=1)[:, ::-1]
    k_end = min(10, sorted_abs.shape[1])
    k_start = min(2, k_end - 1)
    ref_level = np.mean(sorted_abs[:, k_start:k_end], axis=1)
    impulse_ratio = sorted_abs[:, 0] / (ref_level + 1e-4)

    frame_rms = np.sqrt(np.mean(np.square(frames), axis=1))
    raw_scores = np.where(frame_rms >= min_frame_rms, impulse_ratio, 0.0)
    times_sec = (np.arange(n_frames, dtype=np.float64) * hop_len + 0.5 * win_len) / float(sr)

    events = _extract_peak_events(times_sec, raw_scores, z_threshold=event_z_threshold)
    return DetectorResult(
        detector_name="lpc_residual",
        times_sec=times_sec,
        raw_scores=raw_scores,
        events=events,
    )
