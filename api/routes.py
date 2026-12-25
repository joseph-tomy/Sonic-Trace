"""FastAPI REST endpoints for SONAR audio tampering detection."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, HTTPException, Query, UploadFile

from api.serializers import serialize_report
from src.core.formats import (
    DEFAULT_MAX_FILE_SIZE_BYTES,
    SUPPORTED_EXTENSIONS,
    AudioValidationError,
    UnsupportedFormatError,
)
from src.core.pipeline import analyze_audio
from src.fusion.localize import SensitivityMode

router = APIRouter(prefix="/api", tags=["analysis"])

DATA_ROOT = Path(__file__).resolve().parent.parent / "data"


@router.get("/health")
def health() -> dict[str, Any]:
    """Service health and supported audio capabilities."""
    return {
        "status": "ok",
        "supported_formats": sorted(SUPPORTED_EXTENSIONS),
        "detectors": [
            "lpc_residual",
            "energy_silence",
            "spectral_flux",
            "mfcc_divergence",
            "isolation_forest",
            "pitch_continuity",
            "copy_move",
        ],
    }


@router.post("/analyze")
async def analyze_upload(
    file: UploadFile = File(...),
    sensitivity: SensitivityMode = Query("balanced"),
) -> dict[str, Any]:
    """Analyze an uploaded audio file and return the full forensic JSON report."""
    orig_name = Path(file.filename or "upload.wav").name
    suffix = Path(orig_name).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise UnsupportedFormatError(
            f"Unsupported extension '{suffix or '<none>'}'. Supported formats: {supported}"
        )

    total_bytes = 0
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_path = Path(tmp.name)
            while True:
                chunk = await file.read(1024 * 256)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > DEFAULT_MAX_FILE_SIZE_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds {DEFAULT_MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB limit.",
                    )
                tmp.write(chunk)

        if total_bytes == 0:
            raise AudioValidationError(f"Uploaded audio file is empty (0 bytes): {orig_name}")

        report = analyze_audio(tmp_path, sensitivity=sensitivity)
        return serialize_report(report, tmp_path, display_filename=orig_name)
    finally:
        await file.close()
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


@router.get("/benchmark")
def get_benchmark() -> dict[str, Any]:
    """Return Layer 5A offline benchmark summary if evaluation_report.json exists."""
    report_path = DATA_ROOT / "evaluation_report.json"
    if not report_path.is_file():
        return {"available": False}
    data = json.loads(report_path.read_text(encoding="utf-8"))
    return {
        "available": True,
        "total_runtime_sec": data.get("total_runtime_sec"),
        "boundary_tolerance_sec": data.get("boundary_tolerance_sec"),
        "overall": data.get("overall"),
        "by_tamper_type": data.get("by_tamper_type"),
        "by_format": data.get("by_format"),
    }
