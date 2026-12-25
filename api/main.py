"""FastAPI application entrypoint for SONAR Audio Integrity."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.routes import router
from src.core.formats import AudioValidationError, UnsupportedFormatError

app = FastAPI(
    title="SONAR — Audio Integrity API",
    description="Forensic audio tampering and splicing detection engine.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(UnsupportedFormatError)
async def unsupported_format_handler(_: Request, exc: UnsupportedFormatError) -> JSONResponse:
    return JSONResponse(status_code=415, content={"detail": str(exc)})


@app.exception_handler(AudioValidationError)
async def audio_validation_handler(_: Request, exc: AudioValidationError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(FileNotFoundError)
async def file_not_found_handler(_: Request, exc: FileNotFoundError) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": str(exc)})


app.include_router(router)
