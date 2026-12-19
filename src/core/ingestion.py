"""Layer 1 orchestration facade wiring validation, decoding, and conditioning."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.core.conditioning import (
    DEFAULT_CLIPPING_THRESHOLD,
    DEFAULT_HEAVY_CLIPPING_RATIO,
    DEFAULT_NEAR_SILENT_RMS,
    SignalDiagnostics,
    condition_signal,
)
from src.core.formats import (
    DEFAULT_MAX_FILE_SIZE_BYTES,
    DEFAULT_MIN_DURATION_SEC,
    AudioMetadata,
    inspect_audio,
)
from src.core.loader import decode_audio


@dataclass(frozen=True)
class AudioContext:
    """Complete Layer 1 output passed to downstream forensic detectors."""

    samples: np.ndarray
    sample_rate: int
    duration_sec: float
    side_signal: np.ndarray | None
    metadata: AudioMetadata
    diagnostics: SignalDiagnostics


def ingest_audio(
    path: str | Path,
    *,
    max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
    min_duration_sec: float = DEFAULT_MIN_DURATION_SEC,
    clipping_threshold: float = DEFAULT_CLIPPING_THRESHOLD,
    near_silent_rms_threshold: float = DEFAULT_NEAR_SILENT_RMS,
    heavy_clipping_ratio: float = DEFAULT_HEAVY_CLIPPING_RATIO,
) -> AudioContext:
    """Run full Layer 1 ingestion: inspect -> decode -> condition.

    Args:
        path: Path to an audio file (.wav, .flac, .ogg, .mp3).
        max_file_size_bytes: Maximum allowed file size in bytes.
        min_duration_sec: Minimum required audio duration in seconds.
        clipping_threshold: Amplitude threshold for clipping diagnostics.
        near_silent_rms_threshold: RMS threshold below which audio is flagged near-silent.
        heavy_clipping_ratio: Clipped sample fraction threshold for heavy distortion.

    Returns:
        AudioContext containing DC-centered float32 mono samples, native sample
        rate, optional stereo side signal, container metadata, and diagnostics.
    """
    metadata = inspect_audio(
        path,
        max_file_size_bytes=max_file_size_bytes,
        min_duration_sec=min_duration_sec,
    )
    decoded = decode_audio(metadata, min_duration_sec=min_duration_sec)
    conditioned = condition_signal(
        decoded.samples,
        decoded.sample_rate,
        min_duration_sec=min_duration_sec,
        clipping_threshold=clipping_threshold,
        near_silent_rms_threshold=near_silent_rms_threshold,
        heavy_clipping_ratio=heavy_clipping_ratio,
    )

    return AudioContext(
        samples=conditioned.samples,
        sample_rate=decoded.sample_rate,
        duration_sec=conditioned.diagnostics.duration_sec,
        side_signal=decoded.side_signal,
        metadata=metadata,
        diagnostics=conditioned.diagnostics,
    )
