"""Detector 2: Energy envelope anomalies and internal digital-silence detection."""

from __future__ import annotations

import numpy as np

from src.core.schemas import AudioContext, DetectorEvent, DetectorResult


def _find_contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return inclusive (start_idx, end_idx) pairs for contiguous True runs."""
    hits = np.flatnonzero(mask)
    if hits.size == 0:
        return []

    runs: list[tuple[int, int]] = []
    start = int(hits[0])
    prev = int(hits[0])
    for idx in hits[1:]:
        i = int(idx)
        if i == prev + 1:
            prev = i
        else:
            runs.append((start, prev))
            start = i
            prev = i
    runs.append((start, prev))
    return runs


def detect_energy_silence(
    context: AudioContext,
    *,
    frame_ms: float = 20.0,
    hop_ms: float = 10.0,
    flatline_std_threshold: float = 1.5e-5,
    min_flatline_ms: float = 50.0,
) -> DetectorResult:
    """Detect unnatural internal digital silence and abrupt energy transitions.

    Uses within-frame standard deviation (``std``) rather than raw amplitude so
    detection remains invariant to any global DC bias. Leading and trailing
    zero-padding (touching frame 0 or the final frame) is ignored, whereas
    internal flatlines bracketed by active audio on both sides are flagged.

    Args:
        context: Layer 1 ``AudioContext``.
        frame_ms: Frame length in milliseconds.
        hop_ms: Frame step in milliseconds.
        flatline_std_threshold: Within-frame std below which a frame counts as flatline.
        min_flatline_ms: Minimum sustained flatline duration to emit an event.

    Returns:
        ``DetectorResult`` with ``detector_name="energy_silence"``.
    """
    x = context.samples
    sr = context.sample_rate
    win_len = max(16, int(round(frame_ms * 1e-3 * sr)))
    hop_len = max(1, int(round(hop_ms * 1e-3 * sr)))

    if x.size < win_len:
        times = np.array([round(context.duration_sec * 0.5, 4)], dtype=np.float64)
        return DetectorResult(
            detector_name="energy_silence",
            times_sec=times,
            raw_scores=np.array([0.0], dtype=np.float64),
        )

    n_frames = 1 + (x.size - win_len) // hop_len
    frame_starts = np.arange(n_frames, dtype=np.int64)[:, None] * hop_len
    idx = frame_starts + np.arange(win_len, dtype=np.int64)[None, :]
    frames = x[idx].astype(np.float64)

    frame_std = np.std(frames, axis=1)
    frame_rms = np.sqrt(np.mean(np.square(frames), axis=1))
    times_sec = (np.arange(n_frames, dtype=np.float64) * hop_len + 0.5 * win_len) / float(sr)

    # Abrupt frame-to-frame log-RMS energy step score (baseline curve).
    log_rms = np.log10(frame_rms + 1e-5)
    energy_step = np.zeros(n_frames, dtype=np.float64)
    if n_frames >= 3:
        energy_step[1:-1] = np.abs(log_rms[2:] - log_rms[:-2])

    raw_scores = energy_step.copy()
    events: list[DetectorEvent] = []

    if context.diagnostics.is_near_silent:
        return DetectorResult(
            detector_name="energy_silence",
            times_sec=times_sec,
            raw_scores=np.zeros(n_frames, dtype=np.float64),
            events=[],
        )

    flatline_mask = frame_std <= flatline_std_threshold
    min_frames = max(2, int(np.ceil((min_flatline_ms - frame_ms) / hop_ms)) + 1)

    for start_idx, end_idx in _find_contiguous_runs(flatline_mask):
        # Ignore leading or trailing container silence padding; require active audio on both sides.
        if start_idx == 0 or end_idx == n_frames - 1:
            continue
        if (end_idx - start_idx + 1) < min_frames:
            continue

        # Convert frame span to approximate sample-boundary timestamps.
        t_start = round((start_idx * hop_len) / float(sr), 4)
        t_end = round((end_idx * hop_len + win_len) / float(sr), 4)
        run_stds = frame_std[start_idx : end_idx + 1]
        min_std = float(np.min(run_stds))

        # Strong sustained region score in [8.0, 12.0] for internal flatlines.
        flat_bonus = 8.0 + 4.0 * (1.0 - np.clip(run_stds / flatline_std_threshold, 0.0, 1.0))
        raw_scores[start_idx : end_idx + 1] = np.maximum(
            raw_scores[start_idx : end_idx + 1], flat_bonus
        )

        events.append(
            DetectorEvent(
                event_type="digital_silence",
                t_start=t_start,
                t_end=t_end,
                score=round(float(np.max(flat_bonus)), 4),
                details={
                    "min_frame_std": round(min_std, 9),
                    "duration_ms": round((t_end - t_start) * 1000.0, 2),
                },
            )
        )

    return DetectorResult(
        detector_name="energy_silence",
        times_sec=times_sec,
        raw_scores=raw_scores,
        events=events,
    )
