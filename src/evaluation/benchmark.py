"""Layer 5A benchmark runner evaluating analyze_audio() against ground_truth.csv files."""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

from src.core.pipeline import analyze_audio
from src.evaluation.metrics import (
    FileEvaluation,
    GroundTruthSegment,
    aggregate_evaluations,
    evaluate_file,
    summarize_by,
)


def load_ground_truth_csv(csv_path: str | Path) -> dict[str, list[GroundTruthSegment]]:
    """Load ground truth rows grouped by audio filename."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Ground truth CSV not found: {path}")

    grouped: dict[str, list[GroundTruthSegment]] = defaultdict(list)
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            grouped[row["filename"]].append(
                GroundTruthSegment(
                    filename=row["filename"],
                    start_time=float(row["start_time"]),
                    end_time=float(row["end_time"]),
                    label=row["label"].strip().lower(),
                    tamper_type=row.get("tamper_type", "none").strip().lower(),
                )
            )
    return dict(grouped)


def run_benchmark(
    dataset_pairs: list[tuple[Path, Path]],
    *,
    boundary_tolerance_sec: float = 0.250,
    output_json: Path | None = None,
) -> dict[str, Any]:
    """Run ``analyze_audio()`` over all labeled datasets and compute aggregate metrics."""
    file_evals: list[FileEvaluation] = []
    t_start_all = time.perf_counter()

    for audio_dir, gt_csv in dataset_pairs:
        grouped = load_ground_truth_csv(gt_csv)
        for filename, segments in sorted(grouped.items()):
            audio_path = audio_dir / filename
            t0 = time.perf_counter()
            report = analyze_audio(audio_path)
            elapsed = time.perf_counter() - t0
            file_evals.append(
                evaluate_file(
                    filename=f"{audio_dir.name}/{filename}",
                    segments=segments,
                    report=report,
                    runtime_sec=elapsed,
                    boundary_tolerance_sec=boundary_tolerance_sec,
                )
            )

    total_time = round(time.perf_counter() - t_start_all, 3)
    overall = aggregate_evaluations(file_evals)
    by_tamper_type = summarize_by(file_evals, lambda e: e.ground_truth_type)
    by_format = summarize_by(file_evals, lambda e: e.audio_format)

    payload: dict[str, Any] = {
        "total_runtime_sec": total_time,
        "boundary_tolerance_sec": boundary_tolerance_sec,
        "overall": asdict(overall),
        "by_tamper_type": {k: asdict(v) for k, v in by_tamper_type.items()},
        "by_format": {k: asdict(v) for k, v in by_format.items()},
        "files": [asdict(e) for e in file_evals],
    }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return payload


def _fmt_opt(val: float | None, suffix: str = "") -> str:
    return f"{val:.3f}{suffix}" if isinstance(val, float) else "-"


def print_summary(report: dict[str, Any]) -> None:
    """Print a concise human-readable benchmark report to stdout."""
    ov = report["overall"]
    print(
        f"\nSONAR Layer 5A Benchmark ({ov['total_files']} files, "
        f"{report['total_runtime_sec']:.2f}s total, "
        f"tol=±{int(report['boundary_tolerance_sec']*1000)}ms)"
    )
    print(
        f"Overall: Acc={ov['accuracy']:.3f} | Prec={ov['precision']:.3f} | "
        f"Rec={ov['recall']:.3f} | F1={ov['f1']:.3f} | "
        f"CleanFPR={_fmt_opt(ov['clean_fpr'])} | "
        f"BndRec={_fmt_opt(ov['boundary_recall'])} | "
        f"IoU={_fmt_opt(ov['mean_interval_iou'])}"
    )

    print("\nBy Tamper Type:")
    print(f"  {'Type':18s} {'Files':>5s} {'Flagged':>7s} {'BndRec':>8s} {'Err(ms)':>8s} {'IoU':>7s} {'FrmF1':>7s}")
    for k, m in report["by_tamper_type"].items():
        flagged = m["tampered_files"] * m["recall"] if m["tampered_files"] > 0 else (m["clean_files"] * (m["clean_fpr"] or 0.0))
        flagged_n = int(round(flagged))
        err_str = f"{m['mean_boundary_error_ms']:.1f}" if m["mean_boundary_error_ms"] is not None else "-"
        print(
            f"  {k:18s} {m['total_files']:5d} {flagged_n:7d} "
            f"{_fmt_opt(m['boundary_recall']):>8s} {err_str:>8s} "
            f"{_fmt_opt(m['mean_interval_iou']):>7s} {_fmt_opt(m['mean_frame_f1']):>7s}"
        )

    print("\nBy Format:")
    print(f"  {'Format':10s} {'Files':>5s} {'Acc':>7s} {'F1':>7s} {'CleanFPR':>9s} {'BndRec':>8s} {'IoU':>7s}")
    for k, m in report["by_format"].items():
        print(
            f"  {k:10s} {m['total_files']:5d} {m['accuracy']:7.3f} {m['f1']:7.3f} "
            f"{_fmt_opt(m['clean_fpr']):>9s} {_fmt_opt(m['boundary_recall']):>8s} "
            f"{_fmt_opt(m['mean_interval_iou']):>7s}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SONAR pipeline against ground_truth.csv files.")
    parser.add_argument(
        "--clean-dir", type=Path, default=Path("data/clean"), help="Clean audio directory."
    )
    parser.add_argument(
        "--tampered-dir", type=Path, default=Path("data/tampered"), help="Tampered audio directory."
    )
    parser.add_argument(
        "--out", type=Path, default=Path("data/evaluation_report.json"), help="Output JSON report path."
    )
    parser.add_argument(
        "--tolerance", type=float, default=0.250, help="Boundary localization tolerance in seconds."
    )
    args = parser.parse_args()

    pairs = [
        (args.clean_dir, args.clean_dir / "ground_truth.csv"),
        (args.tampered_dir, args.tampered_dir / "ground_truth.csv"),
    ]
    report = run_benchmark(
        pairs,
        boundary_tolerance_sec=args.tolerance,
        output_json=args.out,
    )
    print_summary(report)
    if args.out is not None:
        print(f"\nSaved JSON report to: {args.out}")


if __name__ == "__main__":
    main()
