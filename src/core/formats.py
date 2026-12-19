"""Pre-decode audio validation and container metadata inspection for Layer 1."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import soundfile as sf

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".wav", ".flac", ".ogg", ".mp3"})
LOSSY_FORMATS: frozenset[str] = frozenset({"MP3", "OGG"})
LOSSY_SUBTYPES: frozenset[str] = frozenset(
    {"VORBIS", "OPUS", "MPEG_LAYER_I", "MPEG_LAYER_II", "MPEG_LAYER_III"}
)

DEFAULT_MAX_FILE_SIZE_BYTES: int = 100 * 1024 * 1024  # 100 MB
DEFAULT_MIN_DURATION_SEC: float = 0.5


class AudioValidationError(ValueError):
    """Raised when an input file fails size, duration, or integrity checks."""


class UnsupportedFormatError(AudioValidationError):
    """Raised when an input file has an unsupported audio extension or container."""


@dataclass(frozen=True)
class AudioMetadata:
    """Validated container and codec metadata extracted prior to waveform decoding."""

    path: Path
    file_size_bytes: int
    audio_format: str
    subtype: str
    sample_rate: int
    frames: int
    channels: int
    duration_sec: float
    is_lossy: bool
    decoder_backend: str = "soundfile"


def inspect_audio(
    path: str | Path,
    *,
    max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
    min_duration_sec: float = DEFAULT_MIN_DURATION_SEC,
) -> AudioMetadata:
    """Validate an audio file and extract container metadata without decoding samples.

    Args:
        path: Path to the audio file on disk.
        max_file_size_bytes: Maximum allowed file size before rejecting upload/read.
        min_duration_sec: Minimum required duration so downstream sliding windows can run.

    Returns:
        AudioMetadata describing the validated container, sample rate, and lossiness.

    Raises:
        FileNotFoundError: If the file does not exist.
        UnsupportedFormatError: If the extension or container cannot be handled.
        AudioValidationError: If the file is empty, oversized, corrupt, or too short.
    """
    audio_path = Path(path)
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    ext = audio_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise UnsupportedFormatError(
            f"Unsupported extension '{ext or '<none>'}'. Supported formats: {supported}"
        )

    file_size = audio_path.stat().st_size
    if file_size <= 0:
        raise AudioValidationError(f"Audio file is empty (0 bytes): {audio_path}")
    if file_size > max_file_size_bytes:
        raise AudioValidationError(
            f"Audio file exceeds max size ({file_size} > {max_file_size_bytes} bytes): {audio_path}"
        )

    try:
        info = sf.info(str(audio_path))
    except sf.LibsndfileError as exc:
        raise AudioValidationError(f"Corrupt or unreadable audio header in {audio_path}: {exc}") from exc

    if info.samplerate <= 0 or info.channels <= 0 or info.frames <= 0:
        raise AudioValidationError(
            f"Invalid stream geometry (sr={info.samplerate}, ch={info.channels}, frames={info.frames}) "
            f"in {audio_path}"
        )

    duration_sec = float(info.frames) / float(info.samplerate)
    if duration_sec < min_duration_sec:
        raise AudioValidationError(
            f"Audio duration {duration_sec:.3f}s is below minimum {min_duration_sec:.3f}s: {audio_path}"
        )

    audio_format = (info.format or "").upper()
    subtype = (info.subtype or "").upper()
    is_lossy = audio_format in LOSSY_FORMATS or subtype in LOSSY_SUBTYPES

    return AudioMetadata(
        path=audio_path,
        file_size_bytes=file_size,
        audio_format=audio_format,
        subtype=subtype,
        sample_rate=int(info.samplerate),
        frames=int(info.frames),
        channels=int(info.channels),
        duration_sec=round(duration_sec, 6),
        is_lossy=is_lossy,
        decoder_backend="soundfile",
    )
