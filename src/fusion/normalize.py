"""Layer 3 Step 1: Time-grid alignment, spike-safe resampling, and robust normalization."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.core.schemas import AudioContext, DetectorEvent, DetectorResult

DEFAULT_GRID_DT_SEC: float = 0.010

# Normalization specs for continuous MAD-Z-scored detectors: (scale_floor, z_low, z_high)
# Calibrated against clean speech percentiles so normal plosives/vowels stay near 0..0.3.
_CONTINUOUS_SPECS: dict[str, tuple[float, float, float]] = {
    "lpc_residual": (0.45, 5.0, 18.0),
    "spectral_flux": (0.03, 4.0, 10.5),
    "mfcc_divergence": (0.08, 3.6, 7.5),
    "isolation_forest": (0.015, 2.5, 6.0),
    "pitch_continuity": (0.25, 2.8, 6.0),
}


@dataclass(frozen=True)
class NormalizedSignals:
    """All Layer 2 detector outputs aligned onto a shared 10 ms timeline."""

    times_sec: np.ndarray
    waveform_envelope: np.ndarray
    aligned_raw: dict[str, np.ndarray]
    z_scores: dict[str, np.ndarray]
    confidence_curves: dict[str, np.ndarray]
    detector_events: dict[str, list[DetectorEvent]]
    weights: dict[str, float]


def _compute_waveform_envelope(
    samples: np.ndarray,
    sample_rate: int,
    n_bins: int,
    dt_sec: float,
) -> np.ndarray:
    """Compute max absolute amplitude per grid bin for visualization."""
    if samples.size == 0 or n_bins <= 0:
        return np.zeros(n_bins, dtype=np.float64)

    bin_len = max(1, int(round(dt_sec * float(sample_rate))))
    usable = min(samples.size, n_bins * bin_len)
    trimmed = np.abs(samples[:usable].astype(np.float64))
    full_bins = usable // bin_len

    env = np.zeros(n_bins, dtype=np.float64)
    if full_bins > 0:
        reshaped = trimmed[: full_bins * bin_len].reshape(full_bins, bin_len)
        env[:full_bins] = np.max(reshaped, axis=1)
    rem = usable - full_bins * bin_len
    if rem > 0 and full_bins < n_bins:
        env[full_bins] = float(np.max(trimmed[full_bins * bin_len :]))
    return env


def _align_curve_to_grid(
    times_in: np.ndarray,
    scores_in: np.ndarray,
    target_times: np.ndarray,
    dt_sec: float,
) -> np.ndarray:
    """Resample detector curve onto ``target_times`` without losing sharp spikes."""
    n_bins = target_times.size
    if times_in.size == 0 or n_bins == 0:
        return np.zeros(n_bins, dtype=np.float64)
    if times_in.size == 1:
        return np.full(n_bins, float(scores_in[0]), dtype=np.float64)

    native_dt = float(np.median(np.diff(times_in)))
    if native_dt > 0.0 and native_dt < 0.75 * dt_sec:
        # Bin-max pooling preserves narrow 3 ms LPC impulse spikes on a 10 ms grid.
        bin_idx = np.clip(np.floor(times_in / dt_sec).astype(np.int64), 0, n_bins - 1)
        pooled = np.zeros(n_bins, dtype=np.float64)
        counts = np.zeros(n_bins, dtype=np.int64)
        np.maximum.at(pooled, bin_idx, scores_in)
        np.add.at(counts, bin_idx, 1)
        if np.any(counts == 0):
            interp_vals = np.interp(target_times, times_in, scores_in)
            pooled = np.where(counts > 0, pooled, interp_vals)
        return pooled

    return np.interp(target_times, times_in, scores_in)


def _robust_z_curve(values: np.ndarray, scale_floor: float) -> np.ndarray:
    """Compute non-negative Median + MAD robust Z-scores."""
    if values.size == 0:
        return values
    nz = values[values > 0.0]
    if nz.size == 0:
        return np.zeros_like(values)
    # Use overall array when mostly active, or non-zero median when sparse edges are zeroed.
    ref = values if (nz.size >= 0.6 * values.size) else nz
    med = float(np.median(ref))
    mad = float(np.median(np.abs(ref - med)))
    scale = max(1.4826 * mad, 0.75 * float(np.std(ref)), scale_floor)
    return np.maximum(0.0, (values - med) / scale)


def _normalize_confidence(
    name: str,
    aligned_raw: np.ndarray,
    *,
    is_lossy: bool,
    is_heavily_clipped: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (z_like_curve, bounded_confidence_0_to_1) for a detector."""
    if name in _CONTINUOUS_SPECS:
        scale_floor, z_low, z_high = _CONTINUOUS_SPECS[name]
        z = _robust_z_curve(aligned_raw, scale_floor=scale_floor)
        conf = np.clip((z - z_low) / (z_high - z_low), 0.0, 1.0)
        if name == "lpc_residual" and (is_lossy or is_heavily_clipped):
            # Lossy MDCT ringing and clipping create micro-clicks; dampen weight slightly.
            conf = conf * 0.70
        return z, conf

    if name == "energy_silence":
        # Internal flatlines carry raw score in [8.0, 12.0]; speech energy steps stay < 3.0.
        conf = np.where(
            aligned_raw >= 7.5,
            np.clip(0.70 + 0.30 * ((aligned_raw - 8.0) / 4.0), 0.0, 1.0),
            0.0,
        )
        z = np.maximum(0.0, aligned_raw - 2.0)
        return z, conf

    if name == "copy_move":
        # Raw copy_move score = 10.0 * NCC on verified clones (>= 8.2), 0.0 otherwise.
        conf = np.where(
            aligned_raw >= 8.0,
            np.clip(0.70 + 0.30 * ((aligned_raw - 8.2) / 1.8), 0.0, 1.0),
            0.0,
        )
        z = aligned_raw.copy()
        return z, conf

    # Generic fallback for any custom detector
    z = _robust_z_curve(aligned_raw, scale_floor=0.1)
    conf = np.clip((z - 2.0) / 4.0, 0.0, 1.0)
    return z, conf


def normalize_and_align(
    context: AudioContext,
    detector_results: list[DetectorResult],
    *,
    grid_dt_sec: float = DEFAULT_GRID_DT_SEC,
) -> NormalizedSignals:
    """Align all Layer 2 detector results onto a shared 10 ms timeline and normalize scores.

    Args:
        context: Layer 1 ``AudioContext``.
        detector_results: List of ``DetectorResult`` outputs from Layer 2.
        grid_dt_sec: Common timeline step in seconds (default ``0.010`` = 100 Hz).

    Returns:
        ``NormalizedSignals`` ready for multi-cue fusion and localization.
    """
    n_bins = max(1, int(np.ceil(context.duration_sec / grid_dt_sec)))
    times_sec = np.arange(n_bins, dtype=np.float64) * grid_dt_sec + 0.5 * grid_dt_sec
    waveform_envelope = _compute_waveform_envelope(
        context.samples, context.sample_rate, n_bins=n_bins, dt_sec=grid_dt_sec
    )

    is_lossy = context.metadata.is_lossy
    is_clipped = context.diagnostics.is_heavily_clipped

    aligned_raw: dict[str, np.ndarray] = {}
    z_scores: dict[str, np.ndarray] = {}
    confidence_curves: dict[str, np.ndarray] = {}
    detector_events: dict[str, list[DetectorEvent]] = {}

    for res in detector_results:
        aligned = _align_curve_to_grid(res.times_sec, res.raw_scores, times_sec, grid_dt_sec)
        z, conf = _normalize_confidence(
            res.detector_name,
            aligned,
            is_lossy=is_lossy,
            is_heavily_clipped=is_clipped,
        )
        aligned_raw[res.detector_name] = aligned
        z_scores[res.detector_name] = z
        confidence_curves[res.detector_name] = conf
        detector_events[res.detector_name] = list(res.events)

    weights = {
        "lpc_residual": 0.70 if (is_lossy or is_clipped) else 1.0,
        "spectral_flux": 1.0,
        "mfcc_divergence": 1.15,
        "isolation_forest": 0.75,
        "pitch_continuity": 0.90,
        "energy_silence": 1.25,
        "copy_move": 1.25,
    }

    return NormalizedSignals(
        times_sec=times_sec,
        waveform_envelope=waveform_envelope,
        aligned_raw=aligned_raw,
        z_scores=z_scores,
        confidence_curves=confidence_curves,
        detector_events=detector_events,
        weights=weights,
    )
