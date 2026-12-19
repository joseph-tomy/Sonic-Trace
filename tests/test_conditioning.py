"""Comprehensive unit tests for src.core.conditioning."""

from __future__ import annotations

import unittest

import numpy as np

from src.core.conditioning import condition_signal
from src.core.formats import AudioValidationError
from src.core.loader import decode_audio


class ConditioningTests(unittest.TestCase):
    def test_real_audio_all_output_fields(self) -> None:
        decoded = decode_audio("data/test/valid_clean.wav")
        res = condition_signal(decoded.samples, decoded.sample_rate)

        self.assertIsInstance(res.samples, np.ndarray)
        self.assertEqual(res.samples.dtype, np.float32)
        self.assertEqual(res.samples.ndim, 1)
        self.assertTrue(res.samples.flags["C_CONTIGUOUS"])
        self.assertEqual(res.samples.shape, decoded.samples.shape)
        self.assertLess(abs(float(np.mean(res.samples))), 1e-5)

        d = res.diagnostics
        self.assertEqual(d.sample_rate, decoded.sample_rate)
        self.assertEqual(d.sample_count, decoded.samples.size)
        self.assertAlmostEqual(d.duration_sec, decoded.samples.size / decoded.sample_rate, places=6)
        self.assertAlmostEqual(d.raw_peak, float(np.max(np.abs(decoded.samples))), places=5)
        self.assertAlmostEqual(
            d.raw_rms,
            float(np.sqrt(np.mean(np.square(decoded.samples, dtype=np.float64)))),
            places=5,
        )
        self.assertAlmostEqual(d.dc_offset, float(np.mean(decoded.samples, dtype=np.float64)), places=5)
        self.assertEqual(d.clipping_ratio, 0.0)
        self.assertEqual(d.non_finite_count, 0)
        self.assertFalse(d.is_near_silent)
        self.assertFalse(d.is_heavily_clipped)

    def test_float64_and_list_input_converted_to_float32(self) -> None:
        raw_list = [0.1, -0.1] * 4000
        res = condition_signal(raw_list, 16000)  # type: ignore[arg-type]
        self.assertEqual(res.samples.dtype, np.float32)
        self.assertTrue(res.samples.flags["C_CONTIGUOUS"])
        self.assertEqual(res.diagnostics.sample_count, 8000)

        raw_f64 = np.array(raw_list, dtype=np.float64)
        res64 = condition_signal(raw_f64, 16000)
        self.assertEqual(res64.samples.dtype, np.float32)
        np.testing.assert_allclose(res.samples, res64.samples, atol=1e-6)

    def test_min_duration_sec_boundaries_and_custom_threshold(self) -> None:
        sr = 16000
        # Exact 0.500s default boundary passes
        exact = np.zeros(8000, dtype=np.float32)
        res = condition_signal(exact, sr)
        self.assertEqual(res.diagnostics.duration_sec, 0.5)

        # 1 sample below 0.500s fails
        below = np.zeros(7999, dtype=np.float32)
        with self.assertRaises(AudioValidationError):
            condition_signal(below, sr)

        # Custom smaller min_duration_sec allows 0.200s
        short_ok = condition_signal(np.zeros(3200, dtype=np.float32), sr, min_duration_sec=0.1)
        self.assertEqual(short_ok.diagnostics.duration_sec, 0.2)

        # Custom larger min_duration_sec rejects 1.0s
        with self.assertRaises(AudioValidationError):
            condition_signal(np.zeros(16000, dtype=np.float32), sr, min_duration_sec=2.0)

    def test_clipping_threshold_and_heavy_clipping_ratio(self) -> None:
        # 10,000 samples: 1,000 (10%) at +0.85, rest at 0.0
        sig = np.zeros(10000, dtype=np.float32)
        sig[:1000] = 0.85

        # Default clipping_threshold=0.999 -> 0% clipped
        r_default = condition_signal(sig, 16000)
        self.assertEqual(r_default.diagnostics.clipping_ratio, 0.0)
        self.assertFalse(r_default.diagnostics.is_heavily_clipped)

        # Custom clipping_threshold=0.80 -> 10% clipped >= default heavy_clipping_ratio (0.01)
        r_clip = condition_signal(sig, 16000, clipping_threshold=0.80)
        self.assertAlmostEqual(r_clip.diagnostics.clipping_ratio, 0.1, places=6)
        self.assertTrue(r_clip.diagnostics.is_heavily_clipped)

        # Custom heavy_clipping_ratio=0.15 -> 10% < 15% so not heavily clipped
        r_custom_heavy = condition_signal(
            sig, 16000, clipping_threshold=0.80, heavy_clipping_ratio=0.15
        )
        self.assertAlmostEqual(r_custom_heavy.diagnostics.clipping_ratio, 0.1, places=6)
        self.assertFalse(r_custom_heavy.diagnostics.is_heavily_clipped)

        # Exact heavy_clipping_ratio=0.01 boundary -> True
        sig_1pct = np.zeros(10000, dtype=np.float32)
        sig_1pct[:100] = 1.0
        r_exact = condition_signal(sig_1pct, 16000)
        self.assertAlmostEqual(r_exact.diagnostics.clipping_ratio, 0.01, places=6)
        self.assertTrue(r_exact.diagnostics.is_heavily_clipped)

    def test_near_silent_rms_threshold(self) -> None:
        # Constant amplitude 5e-5 -> RMS = 5e-5 (with DC removed, wait: use alternating +/- 5e-5!)
        sig = np.tile(np.array([5e-5, -5e-5], dtype=np.float32), 8000)

        r_default = condition_signal(sig, 16000)
        self.assertAlmostEqual(r_default.diagnostics.raw_rms, 5e-5, places=6)
        self.assertTrue(r_default.diagnostics.is_near_silent)

        r_lower = condition_signal(sig, 16000, near_silent_rms_threshold=1e-5)
        self.assertFalse(r_lower.diagnostics.is_near_silent)

        # Digital zeros
        r_zero = condition_signal(np.zeros(16000, dtype=np.float32), 16000)
        self.assertEqual(r_zero.diagnostics.raw_peak, 0.0)
        self.assertEqual(r_zero.diagnostics.raw_rms, 0.0)
        self.assertEqual(r_zero.diagnostics.dc_offset, 0.0)
        self.assertTrue(r_zero.diagnostics.is_near_silent)

    def test_dc_offset_measured_before_centering_and_preserves_step_jump(self) -> None:
        # First half 0.0, second half +0.60 -> dc_offset=0.30, raw_peak=0.60, raw_rms=sqrt(0.18)
        sig = np.concatenate([np.zeros(8000, dtype=np.float32), np.full(8000, 0.60, dtype=np.float32)])
        res = condition_signal(sig, 16000)

        self.assertAlmostEqual(res.diagnostics.dc_offset, 0.30, places=5)
        self.assertAlmostEqual(res.diagnostics.raw_peak, 0.60, places=5)
        self.assertAlmostEqual(res.diagnostics.raw_rms, float(np.sqrt(0.18)), places=5)
        self.assertAlmostEqual(float(np.mean(res.samples)), 0.0, places=5)
        # Local splice step jump of 0.60 is preserved (-0.30 -> +0.30)
        self.assertAlmostEqual(float(res.samples[7999]), -0.30, places=5)
        self.assertAlmostEqual(float(res.samples[8000]), 0.30, places=5)

    def test_non_finite_samples_repaired_and_counted(self) -> None:
        sig = np.zeros(16000, dtype=np.float32)
        sig[10] = np.nan
        sig[20] = np.inf
        sig[30] = -np.inf

        res = condition_signal(sig, 16000)
        self.assertEqual(res.diagnostics.non_finite_count, 3)
        self.assertTrue(np.all(np.isfinite(res.samples)))
        self.assertEqual(res.diagnostics.raw_peak, 1.0)
        self.assertAlmostEqual(float(res.samples[10]), 0.0, places=6)
        self.assertAlmostEqual(float(res.samples[20]), 1.0, places=6)
        self.assertAlmostEqual(float(res.samples[30]), -1.0, places=6)

    def test_invalid_inputs_raise_audio_validation_error(self) -> None:
        with self.assertRaises(AudioValidationError):
            condition_signal(np.zeros(16000, dtype=np.float32), 0)
        with self.assertRaises(AudioValidationError):
            condition_signal(np.zeros(16000, dtype=np.float32), -16000)
        with self.assertRaises(AudioValidationError):
            condition_signal(np.array([], dtype=np.float32), 16000)
        with self.assertRaises(AudioValidationError):
            condition_signal(np.zeros((8000, 2), dtype=np.float32), 16000)
        with self.assertRaises(AudioValidationError):
            condition_signal(np.array(0.5, dtype=np.float32), 16000)


if __name__ == "__main__":
    unittest.main()
