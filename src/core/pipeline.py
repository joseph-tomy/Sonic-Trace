"""End-to-end audio forensic analysis pipeline wiring Layer 1 -> Layer 2 -> Layer 3."""

from __future__ import annotations

from pathlib import Path

from src.core.ingestion import ingest_audio
from src.core.schemas import AnalysisReport, DetectorResult
from src.detectors.copy_move import detect_copy_move
from src.detectors.energy_silence import detect_energy_silence
from src.detectors.lpc_residual import detect_lpc_residual
from src.detectors.mfcc_divergence import detect_isolation_forest, detect_mfcc_divergence
from src.detectors.pitch_continuity import detect_pitch_continuity
from src.detectors.spectral_flux import detect_spectral_flux
from src.fusion.localize import SensitivityMode, localize_and_fuse
from src.fusion.normalize import normalize_and_align


def analyze_audio(
    path: str | Path,
    *,
    sensitivity: SensitivityMode = "balanced",
) -> AnalysisReport:
    """Run full Layer 1–3 tampering and splicing analysis on an audio file.

    Args:
        path: Path to an audio file (.wav, .flac, .ogg, .mp3).
        sensitivity: Detection strictness (``"strict"``, ``"balanced"``, or ``"high"``).

    Returns:
        ``AnalysisReport`` containing metadata, diagnostics, file verdict,
        localized suspicious regions, and aligned timeline arrays.
    """
    context = ingest_audio(path)

    detector_results: list[DetectorResult] = [
        detect_lpc_residual(context),
        detect_energy_silence(context),
        detect_spectral_flux(context),
        detect_mfcc_divergence(context),
        detect_isolation_forest(context),
        detect_pitch_continuity(context),
        detect_copy_move(context),
    ]

    signals = normalize_and_align(context, detector_results)
    return localize_and_fuse(context, signals, sensitivity=sensitivity)
