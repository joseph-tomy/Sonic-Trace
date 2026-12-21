"""Shared cross-layer data contracts for Layer 1, Layer 2 detectors, Layer 3 fusion, and API output."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from src.core.conditioning import SignalDiagnostics
from src.core.formats import AudioMetadata
from src.core.ingestion import AudioContext


def _to_json_compatible(value: Any) -> Any:
    """Recursively convert Path, NumPy scalars/arrays, and containers to JSON-safe Python types."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _to_json_compatible(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_compatible(v) for v in value]
    return value


@dataclass(frozen=True)
class DetectorEvent:
    """Discrete forensic cue emitted by a Layer 2 detector."""

    event_type: str
    t_start: float
    t_end: float
    score: float
    details: dict[str, str | int | float] = field(default_factory=dict)


@dataclass(frozen=True)
class DetectorResult:
    """Standardized output produced by every Layer 2 forensic detector."""

    detector_name: str
    times_sec: np.ndarray
    raw_scores: np.ndarray
    events: list[DetectorEvent] = field(default_factory=list)

    def __post_init__(self) -> None:
        times = np.asarray(self.times_sec, dtype=np.float64)
        scores = np.asarray(self.raw_scores, dtype=np.float64)
        if times.ndim != 1 or scores.ndim != 1:
            raise ValueError(
                f"DetectorResult '{self.detector_name}' requires 1D arrays, "
                f"got times={times.shape}, scores={scores.shape}"
            )
        if times.shape != scores.shape:
            raise ValueError(
                f"DetectorResult '{self.detector_name}' shape mismatch: "
                f"times={times.shape} != scores={scores.shape}"
            )
        object.__setattr__(self, "times_sec", np.ascontiguousarray(times))
        object.__setattr__(self, "raw_scores", np.ascontiguousarray(scores))


@dataclass(frozen=True)
class SuspiciousRegion:
    """Localized tampering boundary or interval produced by Layer 3 fusion."""

    region_id: int
    region_type: str
    t_start: float
    t_end: float
    peak_time: float
    confidence: float
    evidence: list[str] = field(default_factory=list)
    notes: str = ""


@dataclass(frozen=True)
class AnalysisSummary:
    """File-level forensic summary and overall suspicion score."""

    verdict: str
    suspicion_score: float
    suspicious_region_count: int
    primary_indicators: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class AnalysisTimeline:
    """Aligned timeline arrays for plotting and downstream evaluation."""

    times_sec: np.ndarray
    waveform_envelope: np.ndarray
    fused_boundary_score: np.ndarray
    fused_region_score: np.ndarray
    detector_scores: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass(frozen=True)
class AnalysisReport:
    """Complete end-to-end forensic report returned by the pipeline and API."""

    metadata: AudioMetadata
    diagnostics: SignalDiagnostics
    summary: AnalysisSummary
    suspicious_regions: list[SuspiciousRegion]
    timeline: AnalysisTimeline

    def to_dict(self) -> dict[str, Any]:
        """Convert the full report (including NumPy arrays and Paths) into JSON-ready dicts."""
        return _to_json_compatible(asdict(self))


__all__ = [
    "AnalysisReport",
    "AnalysisSummary",
    "AnalysisTimeline",
    "AudioContext",
    "AudioMetadata",
    "DetectorEvent",
    "DetectorResult",
    "SignalDiagnostics",
    "SuspiciousRegion",
]
