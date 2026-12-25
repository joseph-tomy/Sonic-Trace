"""Layer 3 ML Boundary Scorer: leak-free local/spectral feature extraction and classifier inference."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.ndimage import maximum_filter1d, median_filter

from src.core.schemas import AudioContext
from src.fusion.normalize import NormalizedSignals

DEFAULT_BOUNDARY_MODEL_PATH: Path = (
    Path(__file__).resolve().parent.parent.parent / "models" / "boundary_clf.joblib"
)

FEATURE_NAMES: tuple[str, ...] = (
    "lpc_now",
    "lpc_40ms",
    "lpc_raw",
    "lpc_prom",
    "lpc_gated_40ms",
    "step1_now",
    "step1_40ms",
    "step_sc_now",
    "step_sc_40ms",
    "flux_now",
    "flux_40ms",
    "flux_raw",
    "flux_prom",
    "mfcc_now",
    "mfcc_150ms",
    "mfcc_raw",
    "mfcc_prom",
    "pitch_now",
    "pitch_150ms",
    "pitch_raw",
    "pitch_prom",
    "iso_now",
    "iso_150ms",
    "energy_step_now",
    "flat_hf_exc",
    "flat_hf_edge",
    "flat_hf_edge_150ms",
    "mfcc_x_flux",
    "mfcc_x_pitch",
    "flux_x_step1",
    "lpcg_x_flux",
    "flatedge_x_mfcc",
    "flatexc_x_mfcc",
)


def compute_aux_boundary_cues(
    context: AudioContext,
    times_sec: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute band-capped active HF flatness and micro-step cues aligned to ``times_sec``.

    Returns ``(flat_hf_exc, flat_hf_edge, step1, step_sc, lpc_gated)``.
    """
    n_bins = times_sec.size
    if n_bins == 0 or context.samples.size < 32 or context.diagnostics.is_near_silent:
        z = np.zeros(n_bins, dtype=np.float64)
        return z, z.copy(), z.copy(), z.copy(), z.copy()

    x = context.samples.astype(np.float64)
    sr = context.sample_rate
    win = max(32, int(round(0.025 * sr)))
    hop = max(1, int(round(0.010 * sr)))
    nf = 1 + max(0, x.size - win) // hop

    if nf < 8 or x.size < win:
        z = np.zeros(n_bins, dtype=np.float64)
        return z, z.copy(), z.copy(), z.copy(), z.copy()

    starts = np.arange(nf, dtype=np.int64)[:, None] * hop
    fr = x[starts + np.arange(win, dtype=np.int64)[None, :]]
    rms = np.sqrt(np.mean(np.square(fr), axis=1))
    hann = np.hanning(win)
    nfft = 1 << (win - 1).bit_length()
    mag2 = np.square(np.abs(np.fft.rfft(fr * hann[None, :], n=nfft, axis=1)))
    freqs = np.fft.rfftfreq(nfft, d=1.0 / float(sr))

    # Band capped at min(5200 Hz, 0.34*sr) so lossy MP3 quantization above ~6 kHz stays harmless.
    fmask = (freqs >= 1800.0) & (freqs <= min(5200.0, 0.34 * float(sr)))
    if not np.any(fmask):
        fmask = freqs >= 0.25 * float(sr)

    act_mask = rms >= max(0.0015, 0.10 * float(np.percentile(rms, 75)))
    sub = mag2[:, fmask] + 1e-12
    flat = np.exp(np.mean(np.log(sub), axis=1)) / np.mean(sub, axis=1)

    cs_f = np.concatenate([[0.0], np.cumsum(flat * act_mask)])
    cs_c = np.concatenate([[0.0], np.cumsum(act_mask.astype(np.float64))])

    hw = 20
    roll = np.zeros(nf, dtype=np.float64)
    if nf > 2 * hw:
        idx = np.arange(hw, nf - hw)
        cnt = cs_c[idx + hw] - cs_c[idx - hw]
        roll[idx] = np.where(cnt >= 8, (cs_f[idx + hw] - cs_f[idx - hw]) / np.maximum(cnt, 1.0), 0.0)
    base_flat = float(np.median(flat[act_mask])) if np.any(act_mask) else 0.0
    fexc = np.where(roll > 0.0, np.maximum(0.0, roll - base_flat), 0.0)

    fedge = np.zeros(nf, dtype=np.float64)
    w2 = 30
    if nf > 2 * w2:
        idx2 = np.arange(w2, nf - w2)
        cl = cs_c[idx2] - cs_c[idx2 - w2]
        cr = cs_c[idx2 + w2] - cs_c[idx2]
        ml = (cs_f[idx2] - cs_f[idx2 - w2]) / np.maximum(cl, 1.0)
        mr = (cs_f[idx2 + w2] - cs_f[idx2]) / np.maximum(cr, 1.0)
        fedge[idx2] = np.where((cl >= 10) & (cr >= 10), np.abs(mr - ml), 0.0)

    # Micro sample-level cut metrics (bin-max pooled per 10 ms frame)
    utt_rms = float(np.sqrt(np.mean(np.square(x))))
    dx = np.abs(np.diff(x))
    nd = dx.size
    step1 = np.zeros(nf, dtype=np.float64)
    if nd > 20:
        p = np.pad(dx, (3, 3), mode="edge")
        nb_max = np.maximum.reduce([p[0:nd], p[1 : nd + 1], p[2 : nd + 2], p[4 : nd + 4], p[5 : nd + 5], p[6 : nd + 6]])
        r1 = dx / (nb_max + max(0.002, 0.04 * utt_rms))
        f_starts = np.arange(nf, dtype=np.int64) * hop
        for fi in range(nf):
            s0 = int(f_starts[fi])
            s1 = min(nd, s0 + win)
            if s1 > s0:
                step1[fi] = float(np.max(r1[s0:s1]))

    step_sc = np.zeros(nf, dtype=np.float64)
    if x.size >= 40:
        gap = np.abs((1.5 * x[1:-2] - 0.5 * x[:-3]) - (1.5 * x[2:-1] - 0.5 * x[3:]))
        d2 = np.abs(np.diff(x, n=2))
        cs2 = np.concatenate([[0.0], np.cumsum(d2)])
        ig = np.arange(gap.size) + 1
        valid = (ig >= 18) & (ig + 18 < d2.size)
        ll = np.zeros(gap.size, dtype=np.float64)
        lr = np.zeros(gap.size, dtype=np.float64)
        iv = ig[valid]
        ll[valid] = (cs2[iv - 2] - cs2[iv - 18]) / 16.0
        lr[valid] = (cs2[iv + 18] - cs2[iv + 2]) / 16.0
        sc_s = np.where(valid, gap / (np.maximum(ll, lr) + max(0.003, 0.08 * utt_rms)), 0.0)
        f_starts = np.arange(nf, dtype=np.int64) * hop
        for fi in range(nf):
            s0 = int(f_starts[fi])
            s1 = min(sc_s.size, s0 + win)
            if s1 > s0:
                step_sc[fi] = float(np.max(sc_s[s0:s1]))

    # Side-RMS-gated LPC crest (captures phase/step discontinuities inside voiced speech)
    wl = max(24, int(round(0.012 * sr)))
    hl = max(1, int(round(0.003 * sr)))
    ord_l = max(10, min(20, int(round(sr / 1000.0))))
    y = x[1:] - 0.97 * x[:-1]
    nfl = 1 + max(0, y.size - wl) // hl
    lpc_g = np.zeros(nfl, dtype=np.float64)
    tsl = (np.arange(nfl, dtype=np.float64) * hl + 0.5 * wl) / float(sr)
    if nfl > 0 and y.size >= wl:
        sl = np.arange(nfl, dtype=np.int64)[:, None] * hl
        fl = y[sl + np.arange(wl, dtype=np.int64)[None, :]]
        rfl = x[1:][sl + np.arange(wl, dtype=np.int64)[None, :]]
        rms_fl = np.sqrt(np.mean(np.square(rfl), axis=1))
        act_r = rms_fl[rms_fl > 1e-4]
        us = max(1e-4, 0.25 * float(np.percentile(act_r, 50))) if act_r.size else 1e-3
        hann_l = np.hanning(wl)
        nfft_l = 1 << (2 * wl - 1).bit_length()
        sp_l = np.fft.rfft(fl * hann_l[None, :], n=nfft_l, axis=1)
        acf = np.fft.irfft(sp_l * np.conj(sp_l), n=nfft_l, axis=1)[:, : ord_l + 1]
        r0 = np.maximum(acf[:, 0], 1e-12)
        lag = np.abs(np.arange(ord_l)[:, None] - np.arange(ord_l)[None, :])
        toe = acf[:, lag] + (1e-6 * r0)[:, None, None] * np.eye(ord_l, dtype=np.float64)[None, :, :]
        a = np.linalg.solve(toe, (-acf[:, 1:])[..., None])[..., 0]
        lv = np.lib.stride_tricks.sliding_window_view(fl, ord_l, axis=1)[:, :-1, ::-1]
        res = fl[:, ord_l:] + np.einsum("fp,fmp->fm", a, lv)
        q75 = np.percentile(np.abs(res), 75, axis=1)
        l_r = np.sqrt(np.mean(np.square(rfl[:, : wl // 2]), axis=1))
        r_r = np.sqrt(np.mean(np.square(rfl[:, wl // 2 :]), axis=1))
        lpc_g = np.where(
            np.minimum(l_r, r_r) >= 0.12 * us,
            np.max(np.abs(res), axis=1) / (q75 + 0.15 * us),
            0.0,
        )

    ts = (np.arange(nf, dtype=np.float64) * hop + 0.5 * win) / float(sr)
    lpc_g_i = np.interp(times_sec, tsl, lpc_g) if nfl > 0 and tsl.size > 1 else np.zeros(n_bins, dtype=np.float64)
    return (
        np.interp(times_sec, ts, fexc),
        np.interp(times_sec, ts, fedge),
        np.interp(times_sec, ts, step1),
        np.interp(times_sec, ts, step_sc),
        lpc_g_i,
    )


def extract_boundary_features_with_aux(
    context: AudioContext,
    signals: NormalizedSignals,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Build (T, 33) feature matrix and also return auxiliary cues tuple."""
    times_sec = signals.times_sec
    n_bins = times_sec.size
    zeros = np.zeros(n_bins, dtype=np.float64)

    z = signals.z_scores
    r = signals.aligned_raw

    zl = z.get("lpc_residual", zeros)
    rl = r.get("lpc_residual", zeros)
    zf = z.get("spectral_flux", zeros)
    rf = r.get("spectral_flux", zeros)
    zm = z.get("mfcc_divergence", zeros)
    rm = r.get("mfcc_divergence", zeros)
    zp = z.get("pitch_continuity", zeros)
    rp = r.get("pitch_continuity", zeros)
    zi = z.get("isolation_forest", zeros)
    ze = np.clip(z.get("energy_silence", zeros), 0.0, 5.0)

    aux = compute_aux_boundary_cues(context, times_sec)
    fexc, fedge, step1, step_sc, lpc_g = aux

    l40 = maximum_filter1d(zl, size=9)
    f40 = maximum_filter1d(zf, size=9)
    m150 = maximum_filter1d(zm, size=31)
    p150 = maximum_filter1d(zp, size=31)
    i150 = maximum_filter1d(zi, size=31)
    fe150 = maximum_filter1d(fedge, size=31)
    st40 = maximum_filter1d(step1, size=9)
    sc40 = maximum_filter1d(step_sc, size=9)
    lg40 = maximum_filter1d(lpc_g, size=9)

    l_prom = l40 - median_filter(zl, size=121)
    f_prom = f40 - median_filter(zf, size=121)
    m_prom = m150 - median_filter(zm, size=121)
    p_prom = p150 - median_filter(zp, size=121)

    feats = np.column_stack(
        [
            zl,
            l40,
            rl,
            l_prom,
            lg40,
            step1,
            st40,
            step_sc,
            sc40,
            zf,
            f40,
            rf,
            f_prom,
            zm,
            m150,
            rm,
            m_prom,
            zp,
            p150,
            rp,
            p_prom,
            zi,
            i150,
            ze,
            fexc,
            fedge,
            fe150,
            m150 * f40,
            m150 * p150,
            f40 * st40,
            lg40 * f40,
            fe150 * m150,
            fexc * m150,
        ]
    ).astype(np.float32)
    return feats, aux


def extract_boundary_features(
    context: AudioContext,
    signals: NormalizedSignals,
) -> np.ndarray:
    """Build a leak-free (T, 33) local/spectral feature matrix on the 10 ms grid."""
    feats, _ = extract_boundary_features_with_aux(context, signals)
    return feats


@lru_cache(maxsize=2)
def _load_model_cached(resolved_path: str) -> Any | None:
    path = Path(resolved_path)
    if not path.is_file():
        return None
    return joblib.load(path)


def clear_model_cache() -> None:
    """Clear cached ML model (useful after retraining)."""
    _load_model_cached.cache_clear()


def predict_ml_and_aux(
    context: AudioContext,
    signals: NormalizedSignals,
    *,
    model_path: Path | None = None,
) -> tuple[np.ndarray | None, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Return ``(ml_prob_or_None, aux_cues)`` without computing auxiliary cues twice."""
    features, aux = extract_boundary_features_with_aux(context, signals)
    target = (model_path or DEFAULT_BOUNDARY_MODEL_PATH).resolve()
    artifact = _load_model_cached(str(target))
    if artifact is None:
        return None, aux

    model = artifact["model"] if isinstance(artifact, dict) else artifact
    if features.shape[0] == 0:
        return np.zeros(0, dtype=np.float64), aux

    probs = model.predict_proba(features)[:, 1]
    return np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0), aux


def predict_ml_boundary_proba(
    context: AudioContext,
    signals: NormalizedSignals,
    *,
    model_path: Path | None = None,
) -> np.ndarray | None:
    """Return per-frame tampering boundary probability in [0, 1], or None if no model exists."""
    probs, _ = predict_ml_and_aux(context, signals, model_path=model_path)
    return probs
