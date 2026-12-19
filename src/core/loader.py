"""Audio waveform decoding and channel separation for Layer 1."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from src.core.formats import (
    DEFAULT_MIN_DURATION_SEC,
    AudioMetadata,
    AudioValidationError,
    inspect_audio,
)


@dataclass(frozen=True)
class DecodedAudio:
    """Decoded 1D float32 mono waveform paired with optional stereo side channel."""

    metadata: AudioMetadata
    samples: np.ndarray
    side_signal: np.ndarray | None
    sample_rate: int
    duration_sec: float


def decode_audio(
    source: str | Path | AudioMetadata,
    *,
    min_duration_sec: float = DEFAULT_MIN_DURATION_SEC,
) -> DecodedAudio:
    """Decode a validated audio file at its native sample rate into float32 mono.

    Args:
        source: File path or pre-inspected AudioMetadata from ``inspect_audio()``.
        min_duration_sec: Minimum decoded duration required after reading frames.

    Returns:
        DecodedAudio containing contiguous float32 mono samples in [-1.0, +1.0],
        an optional stereo side signal ``0.5 * (L - R)``, and native sample rate.

    Raises:
        FileNotFoundError: If ``source`` is a path that does not exist.
        UnsupportedFormatError: If the file extension/container is unsupported.
        AudioValidationError: If decoding fails, decoded samples are empty, or
            actual decoded duration falls below ``min_duration_sec``.
    """
    metadata = source if isinstance(source, AudioMetadata) else inspect_audio(
        source, min_duration_sec=min_duration_sec
    )

    try:
        data, sr = sf.read(str(metadata.path), dtype="float32", always_2d=True)
    except sf.LibsndfileError as exc:
        raise AudioValidationError(
            f"Failed to decode audio samples from {metadata.path}: {exc}"
        ) from exc

    if data.size == 0 or data.shape[0] == 0:
        raise AudioValidationError(f"Decoded waveform contains 0 samples: {metadata.path}")

    actual_duration = float(data.shape[0]) / float(sr)
    if actual_duration < min_duration_sec:
        raise AudioValidationError(
            f"Decoded duration {actual_duration:.3f}s is below minimum "
            f"{min_duration_sec:.3f}s: {metadata.path}"
        )

    channels = data.shape[1]
    if channels == 1:
        mono = data[:, 0]
        side_signal: np.ndarray | None = None
    elif channels == 2:
        mono = 0.5 * (data[:, 0] + data[:, 1])
        side_signal = np.ascontiguousarray(0.5 * (data[:, 0] - data[:, 1]), dtype=np.float32)
    else:
        mono = data.mean(axis=1, dtype=np.float32)
        side_signal = None

    return DecodedAudio(
        metadata=metadata,
        samples=np.ascontiguousarray(mono, dtype=np.float32),
        side_signal=side_signal,
        sample_rate=int(sr),
        duration_sec=round(actual_duration, 6),
    )
