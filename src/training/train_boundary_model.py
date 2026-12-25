"""Train the Layer 3 supervised ML boundary classifier on disjoint speech data."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import joblib
import numpy as np
import soundfile as sf
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

from src.core.ingestion import ingest_audio
from src.detectors.energy_silence import detect_energy_silence
from src.detectors.lpc_residual import detect_lpc_residual
from src.detectors.mfcc_divergence import detect_isolation_forest, detect_mfcc_divergence
from src.detectors.pitch_continuity import detect_pitch_continuity
from src.detectors.spectral_flux import detect_spectral_flux
from src.fusion.ml_scorer import (
    DEFAULT_BOUNDARY_MODEL_PATH,
    FEATURE_NAMES,
    extract_boundary_features,
)
from src.fusion.normalize import normalize_and_align


def _crossfade_join(left: np.ndarray, right: np.ndarray, fade_samples: int) -> np.ndarray:
    n_fade = min(fade_samples, left.size, right.size)
    if n_fade <= 1:
        return np.concatenate([left, right]).astype(np.float32)
    theta = np.linspace(0.0, np.pi / 2.0, n_fade, dtype=np.float32)
    ov = left[-n_fade:] * np.cos(theta) + right[:n_fade] * np.sin(theta)
    return np.concatenate([left[:-n_fade], ov, right[n_fade:]]).astype(np.float32)


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if x.size else 0.0


def _build_training_samples(
    clean_dir: Path,
    rng: np.random.Generator,
    max_base_clips: int = 48,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate labeled 10 ms frame features from disjoint clean clips grouped by speaker."""
    audio_exts = {".wav", ".flac", ".ogg", ".mp3"}
    paths = sorted(p for p in clean_dir.iterdir() if p.is_file() and p.suffix.lower() in audio_exts)
    clips = []
    for p in paths:
        ctx = ingest_audio(p)
        if ctx.duration_sec >= 2.8:
            clips.append(ctx)

    if len(clips) < 4:
        raise ValueError(f"Need at least 4 clean clips >= 2.8s in {clean_dir}, found {len(clips)}")

    clips = clips[:max_base_clips]
    speakers = [c.metadata.path.name.split("_")[0] for c in clips]
    uniq_spks = sorted(set(speakers))
    spk_to_id = {s: i for i, s in enumerate(uniq_spks)}
    formats = ["wav", "flac", "ogg", "mp3"]

    X_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    g_list: list[np.ndarray] = []

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)
        sample_counter = 0

        for idx, base in enumerate(clips):
            sr = base.sample_rate
            x = base.samples
            n = x.size
            base_spk = speakers[idx]
            group_id = spk_to_id[base_spk]

            # Build 4 variants per base clip: clean, hard_cut, external_splice, crossfade_splice
            variants: list[tuple[str, np.ndarray, list[float], str]] = []

            # 1) Clean negative
            fmt_c = formats[idx % len(formats)]
            variants.append(("clean", x, [], fmt_c))

            # 2) Hard cut
            cut_s = int(rng.uniform(0.30, 0.45) * n)
            cut_len = int(rng.uniform(0.18, 0.28) * n)
            cut_e = min(n - int(0.22 * n), cut_s + cut_len)
            hc = np.concatenate([x[:cut_s], x[cut_e:]]).astype(np.float32)
            variants.append(("hard_cut", hc, [cut_s / float(sr)], formats[(idx + 1) % len(formats)]))

            # 3) & 4) External and crossfade splices from a different speaker clip
            diff_indices = [j for j, spk in enumerate(speakers) if spk != base_spk]
            donor_idx = int(rng.choice(diff_indices)) if diff_indices else ((idx + 1) % len(clips))
            donor = clips[donor_idx]

            dx = donor.samples
            ins_len = min(int(rng.uniform(0.85, 1.50) * sr), int(0.42 * n), int(0.75 * dx.size))
            d_start = int(rng.integers(0, max(1, dx.size - ins_len + 1)))
            seg = dx[d_start : d_start + ins_len].copy()
            b_rms, d_rms = _rms(x), _rms(seg)
            if b_rms > 1e-5 and d_rms > 1e-5:
                seg = seg * ((b_rms / d_rms) * float(rng.uniform(0.85, 1.15)))
            if rng.random() < 0.75:
                seg = np.clip(
                    seg + rng.normal(0.0, float(rng.uniform(0.002, 0.007)), size=seg.size).astype(np.float32),
                    -0.98,
                    0.98,
                )

            left_end = int(rng.uniform(0.25, 0.42) * n)
            right_start = min(n - int(0.25 * n), left_end + ins_len)
            left, right = x[:left_end], x[right_start:]

            ext_audio = np.concatenate([left, seg, right]).astype(np.float32)
            variants.append(
                (
                    "external_splice",
                    ext_audio,
                    [left_end / float(sr), (left_end + seg.size) / float(sr)],
                    formats[(idx + 2) % len(formats)],
                )
            )

            fade_ms = float(rng.uniform(15.0, 35.0))
            fade_samp = int((fade_ms / 1000.0) * sr)
            merged = _crossfade_join(left, seg, fade_samp)
            cf_t0 = max(0, left.size - fade_samp // 2) / float(sr)
            cf_t1 = max(0, merged.size - fade_samp // 2) / float(sr)
            cf_audio = _crossfade_join(merged, right, fade_samp)
            variants.append(("crossfade_splice", cf_audio, [cf_t0, cf_t1], formats[(idx + 3) % len(formats)]))

            for kind, wav_arr, boundaries, ext in variants:
                sample_counter += 1
                out_p = tmp_dir / f"s_{sample_counter:04d}_{kind}.{ext}"
                sf.write(str(out_p), np.clip(wav_arr, -0.98, 0.98), sr)
                try:
                    ctx_v = ingest_audio(out_p)
                except Exception:
                    continue

                dets = [
                    detect_lpc_residual(ctx_v),
                    detect_energy_silence(ctx_v),
                    detect_spectral_flux(ctx_v),
                    detect_mfcc_divergence(ctx_v),
                    detect_isolation_forest(ctx_v),
                    detect_pitch_continuity(ctx_v),
                ]
                sig = normalize_and_align(ctx_v, dets)
                feats = extract_boundary_features(ctx_v, sig)
                ts = sig.times_sec

                if not boundaries:
                    keep = np.ones(ts.size, dtype=bool)
                    labels = np.zeros(ts.size, dtype=np.int32)
                else:
                    min_dist = np.min(
                        np.stack([np.abs(ts - b) for b in boundaries], axis=0), axis=0
                    )
                    pos = min_dist <= 0.14
                    neg = min_dist >= 0.30
                    keep = pos | neg
                    labels = np.where(pos, 1, 0).astype(np.int32)

                if np.any(keep):
                    X_list.append(feats[keep])
                    y_list.append(labels[keep])
                    g_list.append(np.full(int(np.count_nonzero(keep)), group_id, dtype=np.int32))

    return np.vstack(X_list), np.concatenate(y_list), np.concatenate(g_list)


def train_and_save(
    clean_dir: Path,
    model_out: Path,
    seed: int = 42,
) -> dict[str, float]:
    """Train HistGradientBoostingClassifier on disjoint data and save artifact."""
    rng = np.random.default_rng(seed)
    X, y, groups = _build_training_samples(clean_dir, rng)

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    train_idx, val_idx = next(splitter.split(X, y, groups))

    clf = HistGradientBoostingClassifier(
        max_iter=200,
        max_depth=5,
        learning_rate=0.05,
        min_samples_leaf=45,
        l2_regularization=4.0,
        random_state=seed,
    )
    sw_train = np.where(y[train_idx] == 1, 1.0, 1.0)
    clf.fit(X[train_idx], y[train_idx], sample_weight=sw_train)

    val_prob = clf.predict_proba(X[val_idx])[:, 1]
    val_roc = float(roc_auc_score(y[val_idx], val_prob))
    val_pr = float(average_precision_score(y[val_idx], val_prob))

    # Refit on all disjoint training speakers before saving production model.
    clf.fit(X, y)
    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": clf,
            "feature_names": FEATURE_NAMES,
            "version": "1.0",
            "train_frames": int(X.shape[0]),
            "val_roc_auc": round(val_roc, 4),
            "val_pr_auc": round(val_pr, 4),
        },
        model_out,
    )
    return {
        "train_frames": float(X.shape[0]),
        "pos_frames": float(np.sum(y == 1)),
        "val_roc_auc": round(val_roc, 4),
        "val_pr_auc": round(val_pr, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SONAR ML boundary fusion classifier.")
    parser.add_argument("--clean-dir", type=Path, default=Path("data/train_clean"))
    parser.add_argument("--out", type=Path, default=DEFAULT_BOUNDARY_MODEL_PATH)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    stats = train_and_save(args.clean_dir, args.out, seed=args.seed)
    print(f"Trained ML boundary model saved to {args.out}")
    print("Stats:", stats)


if __name__ == "__main__":
    main()
