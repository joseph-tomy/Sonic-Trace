"""Forensic-safe signal conditioning and baseline quality diagnostics for Layer 1."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.core.formats import DEFAULT_MIN_DURATION_SEC, AudioValidationError

DEFAULT_CLIPPING_THRESHOLD: float = 0.999
DEFAULT_NEAR_SILENT_RMS: float = 1e-4
DEFAULT_HEAVY_CLIPPING_RATIO: float = 0.01


@dataclass(frozen=True)
class SignalDiagnostics:
    """Baseline waveform quality metrics captured prior to feature extraction."""

    sample_rate: int
    sample_count: int
    duration_sec: float
    raw_peak: float
    raw_rms: float
    dc_offset: float
    clipping_ratio: float
    non_finite_count: int
    is_near_silent: bool
    is_heavily_clipped: bool


@dataclass(frozen=True)
class ConditionedSignal:
    """DC-centered contiguous float32 waveform paired with baseline diagnostics."""

    samples: np.ndarray
    diagnostics: SignalDiagnostics


def condition_signal(
    samples: np.ndarray,
    sample_rate: int,
    *,
    min_duration_sec: float = DEFAULT_MIN_DURATION_SEC,
    clipping_threshold: float = DEFAULT_CLIPPING_THRESHOLD,
    near_silent_rms_threshold: float = DEFAULT_NEAR_SILENT_RMS,
    heavy_clipping_ratio: float = DEFAULT_HEAVY_CLIPPING_RATIO,
) -> ConditionedSignal:
    """Sanitize a 1D waveform and extract baseline forensic diagnostics.

    Applies only forensic-safe conditioning:
    - Replaces non-finite (NaN/Inf) samples while recording their count.
    - Measures raw amplitude, DC offset, and clipping before any modification.
    - Subtracts the global mean (DC offset) so local splice step jumps remain intact.

    Never trims silence, resamples, denoises, or compresses dynamics.

    Args:
        samples: 1D mono float array (typically in [-1.0, +1.0]).
        sample_rate: Sample rate in Hz.
        min_duration_sec: Minimum required signal duration in seconds.
        clipping_threshold: Absolute amplitude at or above which samples count as clipped.
        near_silent_rms_threshold: RMS below which the recording is flagged near-silent.
        heavy_clipping_ratio: Fraction of clipped samples flagging heavy distortion.

    Returns:
        ConditionedSignal containing DC-centered float32 samples and SignalDiagnostics.

    Raises:
        AudioValidationError: If sample_rate <= 0, array is not 1D/non-empty, or
            duration is below ``min_duration_sec``.
    """
    if sample_rate <= 0:
        raise AudioValidationError(f"Sample rate must be positive, got {sample_rate}")

    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim != 1 or arr.size == 0:
        raise AudioValidationError(
            f"Expected a non-empty 1D mono waveform, got shape {arr.shape}"
        )

    duration_sec = float(arr.size) / float(sample_rate)
    if duration_sec < min_duration_sec:
        raise AudioValidationError(
            f"Signal duration {duration_sec:.3f}s is below minimum {min_duration_sec:.3f}s"
        )

    finite_mask = np.isfinite(arr)
    non_finite_count = int(arr.size - int(np.count_nonzero(finite_mask)))
    if non_finite_count > 0:
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0).astype(
            np.float32, copy=False
        )

    abs_arr = np.abs(arr)
    raw_peak = float(np.max(abs_arr))
    raw_rms = float(np.sqrt(np.mean(np.square(arr, dtype=np.float64))))
    dc_offset = float(np.mean(arr, dtype=np.float64))
    clipping_ratio = float(np.mean(abs_arr >= clipping_threshold))

    centered = np.ascontiguousarray(arr - np.float32(dc_offset), dtype=np.float32)

    diagnostics = SignalDiagnostics(
        sample_rate=int(sample_rate),
        sample_count=int(arr.size),
        duration_sec=round(duration_sec, 6),
        raw_peak=round(raw_peak, 6),
        raw_rms=round(raw_rms, 6),
        dc_offset=round(dc_offset, 6),
        clipping_ratio=round(clipping_ratio, 6),
        non_finite_count=non_finite_count,
        is_near_silent=raw_rms < near_silent_rms_threshold,
        is_heavily_clipped=clipping_ratio >= heavy_clipping_ratio,
    )

    return ConditionedSignal(samples=centered, diagnostics=diagnostics)
