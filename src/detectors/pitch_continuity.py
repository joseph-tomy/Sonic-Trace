"""Detector 6 (Fix 2): Pitch (F0) and voice-timbre continuity detector for crossfaded splices."""

from __future__ import annotations

import numpy as np
from scipy.fft import dct

from src.core.schemas import AudioContext, DetectorEvent, DetectorResult
from src.detectors._features import build_mel_filterbank


def _estimate_pitch_and_voicing(
    frames: np.ndarray,
    sample_rate: int,
    *,
    fmin_hz: float = 65.0,
    fmax_hz: float = 420.0,
    voicing_threshold: float = 0.42,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate per-frame F0 (Hz) and voiced mask via batched FFT autocorrelation."""
    n_frames, win_len = frames.shape
    lag_min = max(2, int(np.floor(float(sample_rate) / fmax_hz)))
    lag_max = min(win_len - 2, int(np.ceil(float(sample_rate) / fmin_hz)))
    if lag_max <= lag_min:
        return np.zeros(n_frames, dtype=np.float64), np.zeros(n_frames, dtype=bool)

    centered = frames - np.mean(frames, axis=1, keepdims=True)
    n_fft = 1 << (2 * win_len - 1).bit_length()
    spec = np.fft.rfft(centered, n=n_fft, axis=1)
    acf = np.fft.irfft(spec * np.conj(spec), n=n_fft, axis=1)[:, : win_len]
    r0 = np.maximum(acf[:, 0], 1e-12)
    norm_acf = acf / r0[:, None]

    search = norm_acf[:, lag_min : lag_max + 1]
    rel_idx = np.argmax(search, axis=1)
    peak_lag = lag_min + rel_idx
    peak_val = search[np.arange(n_frames), rel_idx]

    f0 = float(sample_rate) / np.maximum(peak_lag.astype(np.float64), 1.0)
    voiced = (peak_val >= voicing_threshold) & (r0 > 1e-7)
    return f0, voiced


def _octave_safe_semitone_diff(s1: np.ndarray, s2: np.ndarray) -> np.ndarray:
    """Compute semitone distance while suppressing octave-doubling/halving artifacts."""
    diff = np.abs(s1 - s2)
    # Remove +/- 12 semitone octave flips common in autocorrelation pitch trackers.
    oct_fold = np.abs(diff - 12.0)
    return np.where(oct_fold < 1.5, oct_fold, diff)


def detect_pitch_continuity(
    context: AudioContext,
    *,
    frame_ms: float = 30.0,
    hop_ms: float = 10.0,
    window_voiced_frames: int = 25,
    event_z_threshold: float = 3.2,
    min_raw_score: float = 1.6,
) -> DetectorResult:
    """Detect abrupt pitch (F0) and voice-timbre shifts across smoothed splices.

    A 25 ms crossfade hides sample-level clicks, but cannot hide an abrupt shift
    in vocal pitch or higher-quefrency vocal-tract timbre when one speaker or
    recording is blended into another.

    Args:
        context: Layer 1 ``AudioContext``.
        frame_ms: Frame size in milliseconds (30 ms covers >=2 pitch periods at 70 Hz).
        hop_ms: Hop size in milliseconds.
        window_voiced_frames: Half-window length in voiced frames (~0.25 s).
        event_z_threshold: Robust Z-score threshold for pitch/timbre shift events.
        min_raw_score: Minimum physical raw score required to emit an event.

    Returns:
        ``DetectorResult`` with ``detector_name="pitch_continuity"``.
    """
    x = context.samples
    sr = context.sample_rate
    win_len = max(64, int(round(frame_ms * 1e-3 * sr)))
    hop_len = max(1, int(round(hop_ms * 1e-3 * sr)))

    if x.size < win_len or context.diagnostics.is_near_silent:
        times = np.array([round(context.duration_sec * 0.5, 4)], dtype=np.float64)
        return DetectorResult(
            detector_name="pitch_continuity",
            times_sec=times,
            raw_scores=np.array([0.0], dtype=np.float64),
        )

    n_frames = 1 + (x.size - win_len) // hop_len
    starts = np.arange(n_frames, dtype=np.int64)[:, None] * hop_len
    frames = x[starts + np.arange(win_len, dtype=np.int64)[None, :]].astype(np.float64)
    times_sec = (np.arange(n_frames, dtype=np.float64) * hop_len + 0.5 * win_len) / float(sr)

    rms = np.sqrt(np.mean(np.square(frames), axis=1))
    active_floor = max(1e-4, 0.15 * float(np.percentile(rms, 75)))

    f0, voiced = _estimate_pitch_and_voicing(frames, sr)
    voiced &= rms >= active_floor

    if int(np.count_nonzero(voiced)) < 12:
        return DetectorResult(
            detector_name="pitch_continuity",
            times_sec=times_sec,
            raw_scores=np.zeros(n_frames, dtype=np.float64),
        )

    # Higher-quefrency MFCCs (C5..C19) capture speaker vocal-tract timbre beyond vowel F1/F2.
    hann = np.hanning(win_len)
    n_fft = 1 << (win_len - 1).bit_length()
    mag = np.abs(np.fft.rfft(frames * hann[None, :], n=n_fft, axis=1))
    mel = np.log(np.square(mag) @ build_mel_filterbank(sr, n_fft, n_mels=40).T + 1e-10)
    mfcc_hi = dct(mel, type=2, axis=1, norm="ortho")[:, 5:20]

    v_idx = np.flatnonzero(voiced)
    semitones = 12.0 * np.log2(np.maximum(f0[v_idx], 40.0) / 55.0)
    vt = mfcc_hi[v_idx]
    n_v, d_v = vt.shape

    w = min(window_voiced_frames, max(5, n_v // 5))
    score_v = np.zeros(n_v, dtype=np.float64)

    if n_v > 2 * w:
        cs_s = np.concatenate([[0.0], np.cumsum(semitones)])
        cs_t = np.zeros((n_v + 1, d_v), dtype=np.float64)
        np.cumsum(vt, axis=0, out=cs_t[1:])

        idx = np.arange(w, n_v - w)
        s_left = (cs_s[idx] - cs_s[idx - w]) / float(w)
        s_right = (cs_s[idx + w] - cs_s[idx]) / float(w)
        pitch_jump = _octave_safe_semitone_diff(s_left, s_right)

        t_left = (cs_t[idx] - cs_t[idx - w]) / float(w)
        t_right = (cs_t[idx + w] - cs_t[idx]) / float(w)
        u_l = t_left / np.maximum(np.linalg.norm(t_left, axis=1, keepdims=True), 1e-9)
        u_r = t_right / np.maximum(np.linalg.norm(t_right, axis=1, keepdims=True), 1e-9)
        timbre_dist = np.clip(1.0 - np.sum(u_l * u_r, axis=1), 0.0, 2.0)

        score_v[idx] = 0.35 * pitch_jump + 3.0 * timbre_dist

    raw_scores = np.interp(times_sec, times_sec[v_idx], score_v)

    nz = raw_scores[raw_scores > 0.0]
    med = float(np.median(nz)) if nz.size else 0.0
    mad = float(np.median(np.abs(nz - med))) if nz.size else 0.0
    scale = max(1.4826 * mad, 0.25)
    z = np.maximum(0.0, (raw_scores - med) / scale)

    hits = np.flatnonzero((z >= event_z_threshold) & (raw_scores >= min_raw_score))
    events: list[DetectorEvent] = []
    if hits.size > 0:
        start = int(hits[0])
        end = int(hits[0])
        for h in hits[1:]:
            hi = int(h)
            if (times_sec[hi] - times_sec[end]) <= 0.20:
                end = hi
            else:
                pi = start + int(np.argmax(raw_scores[start : end + 1]))
                events.append(
                    DetectorEvent(
                        event_type="pitch_timbre_shift",
                        t_start=round(float(times_sec[start]), 4),
                        t_end=round(float(times_sec[end]), 4),
                        score=round(float(z[pi]), 4),
                        details={"raw_score": round(float(raw_scores[pi]), 4)},
                    )
                )
                start = hi
                end = hi
        pi = start + int(np.argmax(raw_scores[start : end + 1]))
        events.append(
            DetectorEvent(
                event_type="pitch_timbre_shift",
                t_start=round(float(times_sec[start]), 4),
                t_end=round(float(times_sec[end]), 4),
                score=round(float(z[pi]), 4),
                details={"raw_score": round(float(raw_scores[pi]), 4)},
            )
        )

    return DetectorResult(
        detector_name="pitch_continuity",
        times_sec=times_sec,
        raw_scores=raw_scores,
        events=events,
    )
