"""Layer 3 Step 2: Multi-cue fusion, change-point localization, and verdict generation."""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.ndimage import maximum_filter1d

from src.core.schemas import (
    AnalysisReport,
    AnalysisSummary,
    AnalysisTimeline,
    AudioContext,
    SuspiciousRegion,
)
from src.fusion.ml_scorer import predict_ml_and_aux
from src.fusion.normalize import NormalizedSignals

SensitivityMode = Literal["strict", "balanced", "high"]

# (mfcc_micro_z, micro_lpc_z, micro_flux_z, pair_mfcc_z, boundary_score_thr, single_cue_ov_conf, ml_prob_thr, ml_combo_thr, step1_thr, step_sc_thr, pitch_thr)
_SENSITIVITY_PRESETS: dict[
    SensitivityMode,
    tuple[float, float, float, float, float, float, float, float, float, float, float],
] = {
    "strict": (5.40, 12.0, 7.8, 4.2, 0.44, 0.98, 0.985, 0.88, 4.45, 7.20, 4.8),
    "balanced": (5.25, 9.0, 7.0, 3.6, 0.38, 0.96, 0.978, 0.69, 4.20, 6.75, 4.4),
    "high": (4.20, 6.5, 5.8, 3.0, 0.28, 0.86, 0.860, 0.55, 3.80, 6.10, 3.9),
}


def _merge_true_runs(times: np.ndarray, mask: np.ndarray, merge_gap_sec: float = 0.20) -> list[tuple[int, int]]:
    """Group active indices separated by <= merge_gap_sec into (start_idx, end_idx) spans."""
    hits = np.flatnonzero(mask)
    if hits.size == 0:
        return []
    runs: list[tuple[int, int]] = []
    start = int(hits[0])
    prev = int(hits[0])
    for idx in hits[1:]:
        i = int(idx)
        if (times[i] - times[prev]) <= merge_gap_sec:
            prev = i
        else:
            runs.append((start, prev))
            start = i
            prev = i
    runs.append((start, prev))
    return runs


def _collect_evidence_tags(
    idx0: int,
    idx1: int,
    aligned_confs: dict[str, np.ndarray],
    aligned_z: dict[str, np.ndarray] | None = None,
    ml_prob: np.ndarray | None = None,
    micro_step_mask: np.ndarray | None = None,
    min_conf: float = 0.20,
    ml_thr: float = 0.72,
) -> list[str]:
    """Return sorted detector names active in [idx0, idx1]."""
    tags: list[str] = []
    for name, arr in aligned_confs.items():
        if float(np.max(arr[idx0 : idx1 + 1])) >= min_conf:
            tags.append(name)
    if not tags and aligned_z:
        for name, z_arr in aligned_z.items():
            if float(np.max(z_arr[idx0 : idx1 + 1])) >= 2.5:
                tags.append(name)
    if micro_step_mask is not None and bool(np.any(micro_step_mask[idx0 : idx1 + 1])):
        tags.append("lpc_residual")
    if ml_prob is not None and float(np.max(ml_prob[idx0 : idx1 + 1])) >= ml_thr:
        tags.append("ml_boundary_classifier")
    return sorted(set(tags))


def _find_entry_exit_pair_mask(
    times: np.ndarray,
    mz_al: np.ndarray,
    fz_al: np.ndarray,
    lz_al: np.ndarray,
    *,
    pair_mfcc_z: float,
) -> np.ndarray:
    """Flag pairs of MFCC peaks (0.35s..2.80s apart) where >=1 edge has spectral/LPC support."""
    out = np.zeros(times.size, dtype=bool)
    runs = _merge_true_runs(times, mz_al >= pair_mfcc_z, merge_gap_sec=0.22)
    if len(runs) < 2:
        return out

    peaks: list[tuple[int, float, bool]] = []
    for r0, r1 in runs:
        pi = r0 + int(np.argmax(mz_al[r0 : r1 + 1]))
        has_micro = bool(
            float(np.max(fz_al[r0 : r1 + 1])) >= 4.2 or float(np.max(lz_al[r0 : r1 + 1])) >= 5.0
        )
        peaks.append((pi, float(times[pi]), has_micro))

    for i in range(len(peaks)):
        pi1, t1, m1 = peaks[i]
        for j in range(i + 1, len(peaks)):
            pi2, t2, m2 = peaks[j]
            span = t2 - t1
            if span < 0.35:
                continue
            if span > 2.80:
                break
            if m1 or m2:
                out[max(0, pi1 - 2) : min(times.size, pi1 + 3)] = True
                out[max(0, pi2 - 2) : min(times.size, pi2 + 3)] = True
    return out


def localize_and_fuse(
    context: AudioContext,
    signals: NormalizedSignals,
    *,
    sensitivity: SensitivityMode = "balanced",
    cue_active_conf: float = 0.28,
    boundary_score_threshold: float | None = None,
    single_cue_override_conf: float | None = None,
    merge_gap_sec: float = 0.22,
) -> AnalysisReport:
    """Fuse aligned detector curves, ML boundary probabilities, and micro-cut physics.

    Args:
        context: Layer 1 ``AudioContext``.
        signals: Layer 3 ``NormalizedSignals`` from ``normalize_and_align()``.
        sensitivity: Detection strictness (``"strict"``, ``"balanced"``, or ``"high"``).
        cue_active_conf: Minimum confidence for a detector to count as active.
        boundary_score_threshold: Optional override for fused DSP boundary score threshold.
        single_cue_override_conf: Optional override for standalone MFCC override confidence.
        merge_gap_sec: Gap within which nearby boundary hits merge into one detection.

    Returns:
        Complete ``AnalysisReport``.
    """
    if sensitivity not in _SENSITIVITY_PRESETS:
        raise ValueError(f"Unsupported sensitivity '{sensitivity}'. Choose from strict, balanced, high.")
    (
        mfcc_micro_z,
        micro_lpc_z,
        micro_flux_z,
        pair_mfcc_z,
        preset_b_thr,
        preset_ov_conf,
        ml_prob_thr,
        ml_combo_thr,
        step1_thr,
        step_sc_thr,
        pitch_thr,
    ) = _SENSITIVITY_PRESETS[sensitivity]
    b_thr = preset_b_thr if boundary_score_threshold is None else boundary_score_threshold
    ov_conf = preset_ov_conf if single_cue_override_conf is None else single_cue_override_conf

    times = signals.times_sec
    n_bins = times.size
    zeros = np.zeros(n_bins, dtype=np.float64)

    confs = signals.confidence_curves
    lpc_raw_c = confs.get("lpc_residual", zeros)
    flux_raw_c = confs.get("spectral_flux", zeros)
    mfcc_raw_c = confs.get("mfcc_divergence", zeros)
    iso_raw_c = confs.get("isolation_forest", zeros)
    pitch_raw_c = confs.get("pitch_continuity", zeros)
    sil_raw_c = confs.get("energy_silence", zeros)
    cm_raw_c = confs.get("copy_move", zeros)

    # Local alignment tolerances on 10 ms grid: ±40 ms (size=9), ±100 ms (21), ±150 ms (31)
    lpc_al = maximum_filter1d(lpc_raw_c, size=9)
    flux_al = maximum_filter1d(flux_raw_c, size=9)
    mfcc_al = maximum_filter1d(mfcc_raw_c, size=31)
    iso_al = maximum_filter1d(iso_raw_c, size=21)
    pitch_al = maximum_filter1d(pitch_raw_c, size=21)

    w = signals.weights
    w_sum = (
        w.get("lpc_residual", 1.0)
        + w.get("spectral_flux", 1.0)
        + w.get("mfcc_divergence", 1.15)
        + 0.5 * w.get("pitch_continuity", 0.90)
    )
    dsp_boundary = (
        w.get("lpc_residual", 1.0) * lpc_al
        + w.get("spectral_flux", 1.0) * flux_al
        + w.get("mfcc_divergence", 1.15) * mfcc_al
        + 0.5 * w.get("pitch_continuity", 0.90) * pitch_al
    ) / max(w_sum, 1e-6)
    dsp_boundary = np.clip(dsp_boundary + 0.12 * iso_al, 0.0, 1.0)

    ml_prob, (fexc_raw, _fedge, step1_raw, step_sc_raw, _lpc_g) = predict_ml_and_aux(context, signals)
    s1_al = maximum_filter1d(step1_raw, size=13)
    ssc_al = maximum_filter1d(step_sc_raw, size=9)
    fexc_al = maximum_filter1d(fexc_raw, size=21)

    fused_region = np.clip(
        np.maximum.reduce([sil_raw_c, cm_raw_c, 0.70 * iso_raw_c]),
        0.0,
        1.0,
    )

    regions: list[SuspiciousRegion] = []
    aligned_map = {
        "lpc_residual": lpc_al,
        "spectral_flux": flux_al,
        "mfcc_divergence": mfcc_al,
        "isolation_forest": iso_al,
        "pitch_continuity": pitch_al,
        "energy_silence": sil_raw_c,
        "copy_move": cm_raw_c,
    }

    # --- Path A: High-specificity structural detections (digital_silence & copy_move) ---
    structural_spans: list[tuple[float, float]] = []
    for ev in signals.detector_events.get("energy_silence", []):
        if ev.event_type != "digital_silence":
            continue
        i0 = int(np.searchsorted(times, ev.t_start))
        i1 = min(n_bins - 1, max(i0, int(np.searchsorted(times, ev.t_end))))
        ev_tags = sorted(set(["energy_silence"] + _collect_evidence_tags(i0, i1, aligned_map, min_conf=0.25)))
        conf = round(float(np.clip(0.82 + 0.04 * (ev.score - 8.0), 0.75, 0.99)), 3)
        regions.append(
            SuspiciousRegion(
                region_id=0,
                region_type="digital_silence",
                t_start=round(ev.t_start, 4),
                t_end=round(ev.t_end, 4),
                peak_time=round(0.5 * (ev.t_start + ev.t_end), 4),
                confidence=conf,
                evidence=ev_tags,
                notes=f"Internal digital silence flatline ({ev.details.get('duration_ms', 0)} ms)",
            )
        )
        structural_spans.append((ev.t_start - 0.10, ev.t_end + 0.10))

    for ev in signals.detector_events.get("copy_move", []):
        if ev.event_type != "copy_move_match":
            continue
        i0 = int(np.searchsorted(times, ev.t_start))
        i1 = min(n_bins - 1, max(i0, int(np.searchsorted(times, ev.t_end))))
        ev_tags = sorted(set(["copy_move"] + _collect_evidence_tags(i0, i1, aligned_map, min_conf=0.25)))
        ncc_val = float(ev.details.get("ncc", ev.score))
        conf = round(float(np.clip(ncc_val, 0.75, 0.99)), 3)
        src0 = ev.details.get("source_t_start", "?")
        src1 = ev.details.get("source_t_end", "?")
        regions.append(
            SuspiciousRegion(
                region_id=0,
                region_type="copy_move",
                t_start=round(ev.t_start, 4),
                t_end=round(ev.t_end, 4),
                peak_time=round(0.5 * (ev.t_start + ev.t_end), 4),
                confidence=conf,
                evidence=ev_tags,
                notes=f"Cloned segment matching source {src0}s–{src1}s (NCC={ncc_val:.3f})",
            )
        )
        structural_spans.append((ev.t_start - 0.10, ev.t_end + 0.10))

    # --- Path B: Multi-cue boundary, micro-step cut, & ML splice localization ---
    lz_al = maximum_filter1d(signals.z_scores.get("lpc_residual", zeros), size=9)
    fz_al = maximum_filter1d(signals.z_scores.get("spectral_flux", zeros), size=9)
    mz_al = maximum_filter1d(signals.z_scores.get("mfcc_divergence", zeros), size=31)
    iz_al = maximum_filter1d(signals.z_scores.get("isolation_forest", zeros), size=21)
    pz_al = maximum_filter1d(signals.z_scores.get("pitch_continuity", zeros), size=21)

    aligned_z_map = {
        "lpc_residual": lz_al,
        "spectral_flux": fz_al,
        "mfcc_divergence": mz_al,
        "isolation_forest": iz_al,
        "pitch_continuity": pz_al,
    }

    max_single_cue = np.maximum.reduce([lpc_al, flux_al, mfcc_al, pitch_al])
    macro_plus_micro = (mz_al >= mfcc_micro_z) & (
        (fz_al >= 4.0) | (lz_al >= 5.0) | (iz_al >= 2.5) | (pz_al >= 3.5)
    )
    strong_micro_joint = (lz_al >= micro_lpc_z) & (fz_al >= micro_flux_z)
    lz_mid = maximum_filter1d(signals.z_scores.get("lpc_residual", zeros), size=25)
    fz_mid = maximum_filter1d(signals.z_scores.get("spectral_flux", zeros), size=25)
    micro_step_hit = (s1_al >= step1_thr) | (ssc_al >= step_sc_thr) | ((s1_al >= 3.7) & (lz_mid >= 14.0))
    pitch_strong = (pz_al >= pitch_thr) & ((mz_al >= 2.2) | (fz_al >= 3.5) | (lz_al >= 5.0))
    entry_exit_pairs = _find_entry_exit_pair_mask(
        times, mz_al, fz_al, lz_al, pair_mfcc_z=pair_mfcc_z
    )

    if ml_prob is not None and ml_prob.size == n_bins:
        ml_only = ml_prob >= ml_prob_thr
        ml_corr = (
            (ml_prob >= ml_combo_thr)
            & (
                (s1_al >= 3.5)
                | (ssc_al >= 4.5)
                | (lz_mid >= 9.0)
                | (fz_mid >= 7.0)
                | (pz_al >= 3.8)
                | (mz_al >= 4.2)
            )
        ) | ((ml_prob >= 0.90) & (fexc_al >= 0.28))
        ml_hit = ml_only | ml_corr
        fused_boundary = np.maximum(dsp_boundary, 0.90 * ml_prob)
    else:
        ml_hit = np.zeros(n_bins, dtype=bool)
        fused_boundary = dsp_boundary

    # Boost timeline fused_boundary around strong isolated micro-steps so peaks land accurately.
    step_conf = np.clip(
        np.maximum((s1_al - 3.2) / 2.2, (ssc_al - 5.0) / 3.5),
        0.0,
        0.95,
    )
    fused_boundary = np.maximum(fused_boundary, np.where(micro_step_hit, step_conf, 0.0))

    corroborated = (
        macro_plus_micro
        | strong_micro_joint
        | micro_step_hit
        | pitch_strong
        | entry_exit_pairs
        | ml_hit
        | (
            (dsp_boundary >= b_thr)
            & (mfcc_al >= cue_active_conf)
            & ((lpc_al >= cue_active_conf) | (flux_al >= cue_active_conf) | (pitch_al >= cue_active_conf))
        )
        | (mfcc_al >= ov_conf)
    )

    raw_boundaries: list[tuple[float, float, list[str]]] = []
    for r0, r1 in _merge_true_runs(times, corroborated, merge_gap_sec=merge_gap_sec):
        peak_i = r0 + int(np.argmax(fused_boundary[r0 : r1 + 1]))
        peak_t = round(float(times[peak_i]), 4)
        # Skip boundary peaks that merely mark the edge of an already-captured structural region.
        if any(s0 <= peak_t <= s1 for s0, s1 in structural_spans):
            continue

        tags = _collect_evidence_tags(
            r0,
            r1,
            aligned_map,
            aligned_z=aligned_z_map,
            ml_prob=ml_prob,
            micro_step_mask=micro_step_hit,
            min_conf=cue_active_conf,
            ml_thr=ml_combo_thr,
        )
        ml_peak = float(ml_prob[peak_i]) if (ml_prob is not None and ml_prob.size == n_bins) else 0.0
        step_peak = float(step_conf[peak_i]) if bool(micro_step_hit[peak_i]) else 0.0
        peak_score = float(max(fused_boundary[peak_i], 0.80 * max_single_cue[peak_i], ml_peak, step_peak))
        conf = round(float(np.clip(peak_score, 0.40, 0.96)), 3)
        raw_boundaries.append((peak_t, conf, tags))

    # Pair adjacent boundary peaks (0.35s .. 2.80s apart) when interior shows environment divergence.
    used = [False] * len(raw_boundaries)
    for i, (t1, c1, tags1) in enumerate(raw_boundaries):
        if used[i]:
            continue
        paired = False
        if i + 1 < len(raw_boundaries) and not used[i + 1]:
            t2, c2, tags2 = raw_boundaries[i + 1]
            span = t2 - t1
            if 0.35 <= span <= 2.80:
                idx1 = int(np.searchsorted(times, t1))
                idx2 = min(n_bins - 1, int(np.searchsorted(times, t2)))
                interior_iso = float(np.mean(iso_al[idx1 : idx2 + 1])) if idx2 >= idx1 else 0.0
                if interior_iso >= 0.12 or ("mfcc_divergence" in tags1 and "mfcc_divergence" in tags2):
                    used[i] = True
                    used[i + 1] = True
                    paired = True
                    merged_tags = sorted(set(tags1 + tags2))
                    conf = round(float(np.clip(max(c1, c2) + 0.08, 0.45, 0.97)), 3)
                    regions.append(
                        SuspiciousRegion(
                            region_id=0,
                            region_type="splice_interval",
                            t_start=t1,
                            t_end=t2,
                            peak_time=t1 if c1 >= c2 else t2,
                            confidence=conf,
                            evidence=merged_tags,
                            notes=f"Acoustic discontinuity span ({', '.join(merged_tags)})",
                        )
                    )
        if not paired:
            used[i] = True
            regions.append(
                SuspiciousRegion(
                    region_id=0,
                    region_type="boundary_cut",
                    t_start=t1,
                    t_end=t1,
                    peak_time=t1,
                    confidence=c1,
                    evidence=tags1,
                    notes=f"Localized discontinuity at {t1:.2f}s ({', '.join(tags1)})",
                )
            )

    # Sort chronologically and assign sequential IDs.
    regions.sort(key=lambda r: (r.t_start, r.t_end))
    numbered_regions = [
        SuspiciousRegion(
            region_id=idx + 1,
            region_type=r.region_type,
            t_start=r.t_start,
            t_end=r.t_end,
            peak_time=r.peak_time,
            confidence=r.confidence,
            evidence=r.evidence,
            notes=r.notes,
        )
        for idx, r in enumerate(regions)
    ]

    # File-level summary & verdict
    if not numbered_regions:
        bg_peak = float(max(np.max(dsp_boundary), np.max(fused_region)))
        suspicion_score = round(float(np.clip(bg_peak * 25.0, 0.0, 22.0)), 2)
        verdict = "Clean"
        primary_indicators: list[str] = []
    else:
        max_conf = max(r.confidence for r in numbered_regions)
        all_tags = sorted({tag for r in numbered_regions for tag in r.evidence})
        cue_bonus = min(12.0, 4.0 * max(0, len(all_tags) - 1))
        region_bonus = min(8.0, 4.0 * max(0, len(numbered_regions) - 1))
        suspicion_score = round(float(np.clip(max_conf * 85.0 + cue_bonus + region_bonus, 25.0, 99.0)), 2)
        if suspicion_score >= 75.0:
            verdict = "High Suspicion"
        elif suspicion_score >= 50.0:
            verdict = "Moderate Suspicion"
        else:
            verdict = "Low Suspicion"
        primary_indicators = all_tags

    summary = AnalysisSummary(
        verdict=verdict,
        suspicion_score=suspicion_score,
        suspicious_region_count=len(numbered_regions),
        primary_indicators=primary_indicators,
    )

    timeline = AnalysisTimeline(
        times_sec=times,
        waveform_envelope=signals.waveform_envelope,
        fused_boundary_score=fused_boundary,
        fused_region_score=fused_region,
        detector_scores=signals.z_scores,
    )

    return AnalysisReport(
        metadata=context.metadata,
        diagnostics=context.diagnostics,
        summary=summary,
        suspicious_regions=numbered_regions,
        timeline=timeline,
    )
