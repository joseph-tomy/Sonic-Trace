"""Quantitative evaluation metrics for file, boundary, and interval tampering detection."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Callable

import numpy as np

from src.core.schemas import AnalysisReport


@dataclass(frozen=True)
class GroundTruthSegment:
    """One labeled row from a ground_truth.csv file."""

    filename: str
    start_time: float
    end_time: float
    label: str
    tamper_type: str


@dataclass(frozen=True)
class FileEvaluation:
    """Evaluation summary for a single analyzed audio recording."""

    filename: str
    audio_format: str
    ground_truth_type: str
    is_tampered_gt: bool
    is_flagged_pred: bool
    verdict: str
    suspicion_score: float
    boundary_hits: int
    boundary_total: int
    mean_boundary_error_ms: float | None
    interval_iou: float | None
    frame_f1: float | None
    runtime_sec: float


@dataclass(frozen=True)
class AggregateMetrics:
    """Aggregated detection and localization metrics over a set of files."""

    total_files: int
    tampered_files: int
    clean_files: int
    accuracy: float
    precision: float
    recall: float
    f1: float
    clean_fpr: float | None
    boundary_recall: float | None
    mean_boundary_error_ms: float | None
    mean_interval_iou: float | None
    mean_frame_f1: float | None
    mean_runtime_sec: float


def _safe_div(num: float, den: float) -> float:
    return float(num) / float(den) if den > 0 else 0.0


def evaluate_file(
    filename: str,
    segments: list[GroundTruthSegment],
    report: AnalysisReport,
    runtime_sec: float,
    *,
    boundary_tolerance_sec: float = 0.250,
) -> FileEvaluation:
    """Score a single ``AnalysisReport`` against its ground-truth segments."""
    manipulated = [s for s in segments if s.label == "manipulated"]
    is_tampered_gt = len(manipulated) > 0
    gt_type = manipulated[0].tamper_type if manipulated else "clean"
    is_flagged_pred = len(report.suspicious_regions) > 0

    # Unique ground-truth boundary timestamps (deduplicates hard_cut where start == end).
    gt_boundaries = sorted(
        {round(pt, 6) for seg in manipulated for pt in (seg.start_time, seg.end_time)}
    )
    pred_points = [
        pt
        for r in report.suspicious_regions
        for pt in (r.t_start, r.t_end, r.peak_time)
    ]

    boundary_hits = 0
    errors_ms: list[float] = []
    if gt_boundaries and pred_points:
        pred_arr = np.asarray(pred_points, dtype=np.float64)
        for gt_t in gt_boundaries:
            min_err = float(np.min(np.abs(pred_arr - gt_t)))
            if min_err <= boundary_tolerance_sec:
                boundary_hits += 1
                errors_ms.append(min_err * 1000.0)

    mean_err_ms = round(float(np.mean(errors_ms)), 2) if errors_ms else None

    # Interval IoU & 10 ms grid frame-F1 for non-zero-width tampered spans.
    span_segments = [s for s in manipulated if (s.end_time - s.start_time) > 1e-4]
    interval_iou: float | None = None
    frame_f1: float | None = None

    if span_segments:
        times = report.timeline.times_sec
        gt_mask = np.zeros(times.size, dtype=bool)
        for s in span_segments:
            gt_mask |= (times >= s.start_time) & (times <= s.end_time)

        pred_mask = np.zeros(times.size, dtype=bool)
        for r in report.suspicious_regions:
            if (r.t_end - r.t_start) > 1e-4:
                pred_mask |= (times >= r.t_start) & (times <= r.t_end)
            else:
                # Point boundary prediction covers a ±50 ms frame window for mask comparison.
                pred_mask |= np.abs(times - r.peak_time) <= 0.050

        inter = int(np.count_nonzero(gt_mask & pred_mask))
        union = int(np.count_nonzero(gt_mask | pred_mask))
        gt_sum = int(np.count_nonzero(gt_mask))
        pred_sum = int(np.count_nonzero(pred_mask))
        interval_iou = round(_safe_div(inter, union), 4)
        frame_f1 = round(_safe_div(2 * inter, gt_sum + pred_sum), 4)

    return FileEvaluation(
        filename=filename,
        audio_format=report.metadata.audio_format,
        ground_truth_type=gt_type,
        is_tampered_gt=is_tampered_gt,
        is_flagged_pred=is_flagged_pred,
        verdict=report.summary.verdict,
        suspicion_score=report.summary.suspicion_score,
        boundary_hits=boundary_hits,
        boundary_total=len(gt_boundaries),
        mean_boundary_error_ms=mean_err_ms,
        interval_iou=interval_iou,
        frame_f1=frame_f1,
        runtime_sec=round(runtime_sec, 4),
    )


def aggregate_evaluations(evals: list[FileEvaluation]) -> AggregateMetrics:
    """Compute file-level, boundary, and interval metrics over a list of FileEvaluations."""
    if not evals:
        return AggregateMetrics(
            total_files=0,
            tampered_files=0,
            clean_files=0,
            accuracy=0.0,
            precision=0.0,
            recall=0.0,
            f1=0.0,
            clean_fpr=None,
            boundary_recall=None,
            mean_boundary_error_ms=None,
            mean_interval_iou=None,
            mean_frame_f1=None,
            mean_runtime_sec=0.0,
        )

    tp = sum(1 for e in evals if e.is_tampered_gt and e.is_flagged_pred)
    fp = sum(1 for e in evals if not e.is_tampered_gt and e.is_flagged_pred)
    tn = sum(1 for e in evals if not e.is_tampered_gt and not e.is_flagged_pred)
    fn = sum(1 for e in evals if e.is_tampered_gt and not e.is_flagged_pred)

    accuracy = round(_safe_div(tp + tn, len(evals)), 4)
    precision = round(_safe_div(tp, tp + fp), 4)
    recall = round(_safe_div(tp, tp + fn), 4)
    f1 = round(_safe_div(2 * precision * recall, precision + recall), 4)
    clean_total = fp + tn
    clean_fpr = round(_safe_div(fp, clean_total), 4) if clean_total > 0 else None

    b_hits = sum(e.boundary_hits for e in evals)
    b_tot = sum(e.boundary_total for e in evals)
    boundary_recall = round(_safe_div(b_hits, b_tot), 4) if b_tot > 0 else None

    b_errs = [e.mean_boundary_error_ms for e in evals if e.mean_boundary_error_ms is not None]
    mean_b_err = round(float(np.mean(b_errs)), 2) if b_errs else None

    ious = [e.interval_iou for e in evals if e.interval_iou is not None]
    mean_iou = round(float(np.mean(ious)), 4) if ious else None

    f1s = [e.frame_f1 for e in evals if e.frame_f1 is not None]
    mean_frame_f1 = round(float(np.mean(f1s)), 4) if f1s else None

    mean_rt = round(float(np.mean([e.runtime_sec for e in evals])), 4)

    return AggregateMetrics(
        total_files=len(evals),
        tampered_files=tp + fn,
        clean_files=clean_total,
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        f1=f1,
        clean_fpr=clean_fpr,
        boundary_recall=boundary_recall,
        mean_boundary_error_ms=mean_b_err,
        mean_interval_iou=mean_iou,
        mean_frame_f1=mean_frame_f1,
        mean_runtime_sec=mean_rt,
    )


def summarize_by(
    evals: list[FileEvaluation],
    key_fn: Callable[[FileEvaluation], str],
) -> dict[str, AggregateMetrics]:
    """Group ``evals`` by ``key_fn`` and compute ``AggregateMetrics`` per group."""
    groups: dict[str, list[FileEvaluation]] = defaultdict(list)
    for ev in evals:
        groups[key_fn(ev)].append(ev)
    return {k: aggregate_evaluations(groups[k]) for k in sorted(groups)}
