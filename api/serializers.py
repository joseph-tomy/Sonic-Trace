"""Report serialization, spike-preserving downsampling, and compact spectrogram extraction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.core.ingestion import ingest_audio
from src.core.schemas import AnalysisReport


def _downsample_max_pool(times: np.ndarray, values: np.ndarray, max_points: int) -> tuple[np.ndarray, np.ndarray]:
    """Reduce timeline arrays to <= max_points while preserving narrow anomaly peaks."""
    n = times.size
    if n <= max_points or max_points <= 0:
        return times, values

    step = int(np.ceil(n / float(max_points)))
    usable = (n // step) * step
    t_head = times[:usable].reshape(-1, step)
    v_head = values[:usable].reshape(-1, step)
    t_out = np.mean(t_head, axis=1)
    v_out = np.max(v_head, axis=1)

    if usable < n:
        t_out = np.append(t_out, float(np.mean(times[usable:])))
        v_out = np.append(v_out, float(np.max(values[usable:])))
    return t_out, v_out


def compute_compact_spectrogram(
    audio_path: str | Path,
    *,
    max_time_bins: int = 240,
    n_freq_bins: int = 64,
) -> dict[str, Any]:
    """Compute a lightweight log-magnitude spectrogram (dB) for Plotly heatmaps."""
    ctx = ingest_audio(audio_path)
    x = ctx.samples.astype(np.float64)
    sr = ctx.sample_rate

    win_len = max(64, int(round(0.025 * sr)))
    n_fft = 1 << (win_len - 1).bit_length()
    hop_len = max(win_len // 2, int(np.ceil(max(1, x.size - win_len) / float(max_time_bins))))
    n_frames = max(1, 1 + max(0, x.size - win_len) // hop_len)

    if x.size < win_len:
        padded = np.zeros(win_len, dtype=np.float64)
        padded[: x.size] = x
        frames = padded[None, :]
    else:
        starts = np.arange(n_frames, dtype=np.int64)[:, None] * hop_len
        idx = starts + np.arange(win_len, dtype=np.int64)[None, :]
        frames = x[idx]

    hann = np.hanning(win_len)
    mag = np.abs(np.fft.rfft(frames * hann[None, :], n=n_fft, axis=1))
    log_mag = 20.0 * np.log10(mag + 1e-6)  # shape: (T, F)

    # Pool frequency bins down to n_freq_bins for fast browser heatmap rendering.
    n_raw_f = log_mag.shape[1]
    bins_per_group = max(1, n_raw_f // n_freq_bins)
    usable_f = (n_raw_f // bins_per_group) * bins_per_group
    pooled_f = log_mag[:, :usable_f].reshape(log_mag.shape[0], -1, bins_per_group).mean(axis=2)

    freqs_raw = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))[:usable_f]
    freqs_hz = freqs_raw.reshape(-1, bins_per_group).mean(axis=1)
    times_sec = (np.arange(log_mag.shape[0], dtype=np.float64) * hop_len + 0.5 * win_len) / float(sr)

    return {
        "times_sec": [round(float(v), 4) for v in times_sec],
        "freqs_hz": [round(float(v), 1) for v in freqs_hz],
        # Z matrix shape: (F, T) for Plotly heatmap
        "z_db": [[round(float(val), 2) for val in row] for row in pooled_f.T],
    }


def serialize_report(
    report: AnalysisReport,
    audio_path: str | Path,
    *,
    display_filename: str | None = None,
    max_timeline_points: int = 1500,
) -> dict[str, Any]:
    """Serialize an ``AnalysisReport`` into a compact frontend-ready JSON payload."""
    payload = report.to_dict()
    if display_filename:
        payload["metadata"]["filename"] = display_filename
        payload["metadata"]["path"] = display_filename
    else:
        payload["metadata"]["filename"] = Path(payload["metadata"]["path"]).name

    times = report.timeline.times_sec
    ds_times, ds_env = _downsample_max_pool(times, report.timeline.waveform_envelope, max_timeline_points)
    _, ds_bound = _downsample_max_pool(times, report.timeline.fused_boundary_score, max_timeline_points)
    _, ds_region = _downsample_max_pool(times, report.timeline.fused_region_score, max_timeline_points)

    ds_detectors: dict[str, list[float]] = {}
    for name, arr in report.timeline.detector_scores.items():
        _, ds_arr = _downsample_max_pool(times, arr, max_timeline_points)
        ds_detectors[name] = [round(float(v), 4) for v in ds_arr]

    payload["timeline"] = {
        "times_sec": [round(float(v), 4) for v in ds_times],
        "waveform_envelope": [round(float(v), 4) for v in ds_env],
        "fused_boundary_score": [round(float(v), 4) for v in ds_bound],
        "fused_region_score": [round(float(v), 4) for v in ds_region],
        "detector_scores": ds_detectors,
    }
    payload["spectrogram"] = compute_compact_spectrogram(audio_path)
    return payload
