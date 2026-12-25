"""Layer 3 Step 2: Multi-cue fusion, change-point localization, and verdict generation."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter1d

from src.core.schemas import (
    AnalysisReport,
    AnalysisSummary,
    AnalysisTimeline,
    AudioContext,
    DetectorResult,
    SuspiciousRegion,
)
from src.fusion.normalize import NormalizedSignals, normalize_and_align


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
    min_conf: float = 0.20,
) -> list[str]:
    """Return sorted detector names whose aligned confidence is active in [idx0, idx1]."""
    tags: list[str] = []
    for name, arr in aligned_confs.items():
        if float(np.max(arr[idx0 : idx1 + 1])) >= min_conf:
            tags.append(name)
    return sorted(tags)


def localize_and_fuse(
    context: AudioContext,
    signals: NormalizedSignals,
    *,
    cue_active_conf: float = 0.28,
    boundary_score_threshold: float = 0.36,
    single_cue_override_conf: float = 0.96,
    merge_gap_sec: float = 0.22,
) -> AnalysisReport:
    """Fuse aligned detector curves into suspicious regions and an AnalysisReport.

    Uses two complementary decision paths:
    1. **Structural path:** Verified ``digital_silence`` (``energy_silence``) and
       ``copy_move_match`` (``copy_move``) events carry high standalone specificity
       and become direct region detections.
    2. **Multi-cue boundary path:** Applies local tolerance windows (``±40 ms`` for
       LPC/Spectral Flux, ``±150 ms`` for MFCC divergence, ``±100 ms`` for Isolation
       Forest) so detectors catching the same edit reinforce each other, while
       suppressing single-cue speech consonant spikes unless overwhelmingly strong.

    Args:
        context: Layer 1 ``AudioContext``.
        signals: Layer 3 ``NormalizedSignals`` from ``normalize_and_align()``.
        cue_active_conf: Minimum confidence for a detector to count as active.
        boundary_score_threshold: Minimum fused boundary score to trigger a candidate.
        single_cue_override_conf: Confidence at which a single boundary cue can trigger alone.
        merge_gap_sec: Gap within which nearby boundary hits merge into one detection.

    Returns:
        Complete ``AnalysisReport``.
    """
    times = signals.times_sec
    n_bins = times.size
    zeros = np.zeros(n_bins, dtype=np.float64)

    confs = signals.confidence_curves
    lpc_raw_c = confs.get("lpc_residual", zeros)
    flux_raw_c = confs.get("spectral_flux", zeros)
    mfcc_raw_c = confs.get("mfcc_divergence", zeros)
    iso_raw_c = confs.get("isolation_forest", zeros)
    sil_raw_c = confs.get("energy_silence", zeros)
    cm_raw_c = confs.get("copy_move", zeros)

    # Local alignment tolerances on 10 ms grid: ±40 ms (size=9), ±100 ms (21), ±150 ms (31)
    lpc_al = maximum_filter1d(lpc_raw_c, size=9)
    flux_al = maximum_filter1d(flux_raw_c, size=9)
    mfcc_al = maximum_filter1d(mfcc_raw_c, size=31)
    iso_al = maximum_filter1d(iso_raw_c, size=21)

    w = signals.weights
    w_sum = w.get("lpc_residual", 1.0) + w.get("spectral_flux", 1.0) + w.get("mfcc_divergence", 1.15)
    fused_boundary = (
        w.get("lpc_residual", 1.0) * lpc_al
        + w.get("spectral_flux", 1.0) * flux_al
        + w.get("mfcc_divergence", 1.15) * mfcc_al
    ) / max(w_sum, 1e-6)
    fused_boundary = np.clip(fused_boundary + 0.12 * iso_al, 0.0, 1.0)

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
        ev_tags = sorted(set(["energy_silence"] + _collect_evidence_tags(i0, i1, aligned_map, 0.25)))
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
        ev_tags = sorted(set(["copy_move"] + _collect_evidence_tags(i0, i1, aligned_map, 0.25)))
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

    # --- Path B: Multi-cue boundary & splice localization ---
    # Normal speech plosives routinely spike LPC + Spectral Flux together at moderate Z;
    # require either MFCC macro corroboration, strong LPC+Flux joint strength, or extreme LPC spike.
    lz_al = maximum_filter1d(signals.z_scores.get("lpc_residual", zeros), size=9)
    fz_al = maximum_filter1d(signals.z_scores.get("spectral_flux", zeros), size=9)
    mz_al = maximum_filter1d(signals.z_scores.get("mfcc_divergence", zeros), size=31)
    iz_al = maximum_filter1d(signals.z_scores.get("isolation_forest", zeros), size=21)

    max_single_cue = np.maximum.reduce([lpc_al, flux_al, mfcc_al])
    macro_plus_micro = (mz_al >= 4.8) & ((fz_al >= 3.5) | (lz_al >= 4.0) | (iz_al >= 2.5))
    strong_micro_joint = (lz_al >= 6.0) & (fz_al >= 6.0)
    extreme_lpc = (lz_al >= 18.0) & (not context.metadata.is_lossy)

    corroborated = (
        macro_plus_micro
        | strong_micro_joint
        | extreme_lpc
        | ((fused_boundary >= boundary_score_threshold) & (mfcc_al >= cue_active_conf) & ((lpc_al >= cue_active_conf) | (flux_al >= cue_active_conf)))
        | (mfcc_al >= single_cue_override_conf)
    )

    raw_boundaries: list[tuple[float, float, list[str]]] = []
    for r0, r1 in _merge_true_runs(times, corroborated, merge_gap_sec=merge_gap_sec):
        peak_i = r0 + int(np.argmax(fused_boundary[r0 : r1 + 1]))
        peak_t = round(float(times[peak_i]), 4)
        # Skip boundary peaks that merely mark the edge of an already-captured structural region.
        if any(s0 <= peak_t <= s1 for s0, s1 in structural_spans):
            continue

        tags = _collect_evidence_tags(r0, r1, aligned_map, min_conf=cue_active_conf)
        peak_score = float(max(fused_boundary[peak_i], 0.80 * max_single_cue[peak_i]))
        conf = round(float(np.clip(peak_score, 0.35, 0.96)), 3)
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
        bg_peak = float(max(np.max(fused_boundary), np.max(fused_region)))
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
