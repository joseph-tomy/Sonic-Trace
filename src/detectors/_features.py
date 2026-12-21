"""Shared internal DSP helpers for Layer 2 detectors."""

from __future__ import annotations

import numpy as np


def build_mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int = 40,
    fmin: float = 20.0,
) -> np.ndarray:
    """Create a triangular Slaney-style Mel filterbank matrix."""
    fmax = sample_rate / 2.0
    mel_min = 2595.0 * np.log10(1.0 + fmin / 700.0)
    mel_max = 2595.0 * np.log10(1.0 + fmax / 700.0)
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = 700.0 * (np.power(10.0, mel_points / 2595.0) - 1.0)
    fft_bins = np.floor((n_fft + 1) * hz_points / float(sample_rate)).astype(int)

    n_freqs = n_fft // 2 + 1
    fb = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for m in range(1, n_mels + 1):
        left, center, right = fft_bins[m - 1], fft_bins[m], fft_bins[m + 1]
        if center > left:
            fb[m - 1, left:center] = (np.arange(left, center) - left) / float(center - left)
        if right > center:
            fb[m - 1, center:right] = (right - np.arange(center, right)) / float(right - center)
    return fb
