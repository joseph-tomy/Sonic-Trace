"""Detector 5: Intra-file self-similarity and cross-correlation copy-move detection."""

from __future__ import annotations

import numpy as np

from src.core.schemas import AudioContext, DetectorEvent, DetectorResult
from src.detectors._features import build_mel_filterbank


def _max_normalized_cross_correlation(template: np.ndarray, target: np.ndarray) -> float:
    """Compute maximum normalized cross-correlation of ``template`` sliding inside ``target``."""
    la, lb = template.size, target.size
    if la == 0 or lb < la:
        return 0.0

    a0 = template - np.mean(template)
    norm_a = float(np.linalg.norm(a0))
    if norm_a < 1e-6:
        return 0.0

    n_fft = 1 << (la + lb - 1).bit_length()
    corr = np.fft.irfft(
        np.fft.rfft(target, n=n_fft) * np.conj(np.fft.rfft(a0, n=n_fft)),
        n=n_fft,
    )
    valid = corr[: lb - la + 1]

    cs1 = np.concatenate([[0.0], np.cumsum(target)])
    cs2 = np.concatenate([[0.0], np.cumsum(np.square(target))])
    idx = np.arange(valid.size)
    sum_b = cs1[idx + la] - cs1[idx]
    sum_b2 = cs2[idx + la] - cs2[idx]
    var_b = sum_b2 - np.square(sum_b) / float(la)

    denom = norm_a * np.sqrt(np.maximum(var_b, 1e-12))
    ncc = np.where(var_b > 1e-6, valid / denom, 0.0)
    return float(np.max(ncc))


def _deduplicate_matches(
    raw_matches: list[tuple[int, int, int, int, float]],
    sr: int,
    hop_len: int,
    win_len: int,
) -> list[tuple[int, int, int, int, float]]:
    """Merge overlapping diagonal clone runs with similar lag into distinct events."""
    if not raw_matches:
        return []

    # Sort descending by NCC score, then keep non-overlapping (dst) intervals.
    ordered = sorted(raw_matches, key=lambda m: (m[4], m[1] - m[0]), reverse=True)
    kept: list[tuple[int, int, int, int, float]] = []
    tol_frames = max(3, int(round(0.15 * sr / hop_len)))

    for m in ordered:
        s0, s1, d0, d1, _ = m
        overlaps = any(
            not (d1 < kd0 - tol_frames or d0 > kd1 + tol_frames)
            and not (s1 < ks0 - tol_frames or s0 > ks1 + tol_frames)
            for ks0, ks1, kd0, kd1, _ in kept
        )
        if not overlaps:
            kept.append(m)

    kept.sort(key=lambda m: m[2])
    return kept


def detect_copy_move(
    context: AudioContext,
    *,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
    min_separation_sec: float = 0.45,
    min_clone_sec: float = 0.28,
    coarse_cos_threshold: float = 0.88,
    ncc_threshold: float = 0.82,
) -> DetectorResult:
    """Detect duplicated/cloned segments inside the same recording (copy-move tampering).

    Stage 1 builds a frame-level Log-Mel cosine self-similarity matrix and scans
    off-diagonal lags (separated by at least ``min_separation_sec``) for sustained
    high-similarity runs. Stage 2 verifies each candidate pair in the time domain
    via FFT Normalized Cross-Correlation (NCC) within a small alignment margin.

    Globally periodic signals (e.g., stationary pure tones where >25% of off-diagonal
    lags match everywhere) are suppressed so they do not trigger clone false alarms.

    Args:
        context: Layer 1 ``AudioContext``.
        frame_ms: STFT frame duration in milliseconds.
        hop_ms: Frame step in milliseconds.
        min_separation_sec: Minimum time offset between source and cloned target.
        min_clone_sec: Minimum cloned segment duration in seconds.
        coarse_cos_threshold: Frame-level Mel cosine similarity threshold.
        ncc_threshold: Time-domain normalized cross-correlation threshold.

    Returns:
        ``DetectorResult`` with ``detector_name="copy_move"``.
    """
    x = context.samples
    sr = context.sample_rate
    win_len = max(32, int(round(frame_ms * 1e-3 * sr)))
    hop_len = max(1, int(round(hop_ms * 1e-3 * sr)))

    if x.size < win_len or context.diagnostics.is_near_silent:
        times = np.array([round(context.duration_sec * 0.5, 4)], dtype=np.float64)
        return DetectorResult(
            detector_name="copy_move",
            times_sec=times,
            raw_scores=np.array([0.0], dtype=np.float64),
        )

    n_frames = 1 + (x.size - win_len) // hop_len
    frame_starts = np.arange(n_frames, dtype=np.int64)[:, None] * hop_len
    idx = frame_starts + np.arange(win_len, dtype=np.int64)[None, :]
    frames = x[idx].astype(np.float64)

    rms = np.sqrt(np.mean(np.square(frames), axis=1))
    times_sec = (np.arange(n_frames, dtype=np.float64) * hop_len + 0.5 * win_len) / float(sr)

    hann = np.hanning(win_len)
    n_fft = 1 << (win_len - 1).bit_length()
    mag = np.abs(np.fft.rfft(frames * hann[None, :], n=n_fft, axis=1))
    mel = np.log1p((mag @ build_mel_filterbank(sr, n_fft, n_mels=24).T) / 1e-3)

    mel_centered = mel - np.mean(mel, axis=1, keepdims=True)
    mel_norms = np.linalg.norm(mel_centered, axis=1, keepdims=True)
    unit_mel = np.where(mel_norms > 1e-9, mel_centered / np.maximum(mel_norms, 1e-9), 0.0)
    sim = unit_mel @ unit_mel.T

    active_thresh = max(2e-4, 0.08 * float(np.percentile(rms, 75)))
    active = rms >= active_thresh

    min_lag = max(1, int(round(min_separation_sec / (hop_len / float(sr)))))
    min_run = max(4, int(round(min_clone_sec / (hop_len / float(sr)))))
    margin = int(round(0.025 * sr))

    if n_frames <= min_lag + min_run:
        return DetectorResult(
            detector_name="copy_move",
            times_sec=times_sec,
            raw_scores=np.zeros(n_frames, dtype=np.float64),
        )

    # Check if signal is globally periodic (almost every lag looks identical).
    candidate_lags = range(min_lag, n_frames - min_run)
    high_sim_lag_count = 0
    raw_matches: list[tuple[int, int, int, int, float]] = []

    x64 = x.astype(np.float64)
    for lag in candidate_lags:
        diag_sim = np.diag(sim, k=lag)
        hit = (rms[:-lag] >= 1e-4) & (rms[lag:] >= 1e-4) & (diag_sim >= coarse_cos_threshold)
        hit_idx = np.flatnonzero(hit)
        if hit_idx.size < min_run:
            continue

        lag_had_match = False
        splits = np.where(np.diff(hit_idx) > 4)[0] + 1
        for grp in np.split(hit_idx, splits):
            if int(grp[-1] - grp[0] + 1) < min_run:
                continue
            if int(np.sum(active[grp])) < max(3, int(0.6 * min_run)):
                continue

            i0, i1 = int(grp[0]), int(grp[-1])
            s_a0 = i0 * hop_len
            s_a1 = min(x.size, i1 * hop_len + win_len)
            s_b0 = max(0, (i0 + lag) * hop_len - margin)
            s_b1 = min(x.size, (i1 + lag) * hop_len + win_len + margin)
            if (s_b1 - s_b0) < (s_a1 - s_a0):
                continue

            ncc = _max_normalized_cross_correlation(x64[s_a0:s_a1], x64[s_b0:s_b1])
            if ncc >= ncc_threshold:
                raw_matches.append((i0, i1, i0 + lag, i1 + lag, ncc))
                lag_had_match = True

        if lag_had_match:
            high_sim_lag_count += 1

    # Suppress globally periodic stationary tones where many lags match simultaneously.
    total_lags = max(1, (n_frames - min_run) - min_lag)
    if (high_sim_lag_count / float(total_lags)) > 0.25:
        return DetectorResult(
            detector_name="copy_move",
            times_sec=times_sec,
            raw_scores=np.zeros(n_frames, dtype=np.float64),
        )

    merged = _deduplicate_matches(raw_matches, sr, hop_len, win_len)
    raw_scores = np.zeros(n_frames, dtype=np.float64)
    events: list[DetectorEvent] = []

    for s0, s1, d0, d1, ncc in merged:
        # Scale verified NCC [0.82..1.0] strongly on destination (and source) frames.
        score_val = 10.0 * ncc
        raw_scores[d0 : min(n_frames, d1 + 1)] = np.maximum(
            raw_scores[d0 : min(n_frames, d1 + 1)], score_val
        )
        raw_scores[s0 : min(n_frames, s1 + 1)] = np.maximum(
            raw_scores[s0 : min(n_frames, s1 + 1)], 0.5 * score_val
        )

        src_t0 = round((s0 * hop_len) / float(sr), 4)
        src_t1 = round(min(context.duration_sec, (s1 * hop_len + win_len) / float(sr)), 4)
        dst_t0 = round((d0 * hop_len) / float(sr), 4)
        dst_t1 = round(min(context.duration_sec, (d1 * hop_len + win_len) / float(sr)), 4)

        events.append(
            DetectorEvent(
                event_type="copy_move_match",
                t_start=dst_t0,
                t_end=dst_t1,
                score=round(ncc, 4),
                details={
                    "source_t_start": src_t0,
                    "source_t_end": src_t1,
                    "ncc": round(ncc, 4),
                },
            )
        )

    return DetectorResult(
        detector_name="copy_move",
        times_sec=times_sec,
        raw_scores=raw_scores,
        events=events,
    )
