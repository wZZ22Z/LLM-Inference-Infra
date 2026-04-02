#!/usr/bin/env python3
"""Quantizer pipeline and correctness tests.

Usage:
  python src/runtime/test/test_quantize_pipeline.py
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

# Make `src` importable regardless of this test file's subdirectory depth.
SRC_DIR = None
for p in Path(__file__).resolve().parents:
    if (p / "quant").is_dir():
        SRC_DIR = p
        break
if SRC_DIR is None:
    raise RuntimeError("Cannot locate src directory containing 'quant' package.")
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from quant.config import QuantizationConfig
from quant.quantizer import Quantizer

Q_RANGES = {
    "int2": (-2, 1),
    "int4": (-8, 7),
    "int8": (-128, 127),
}

REDUCE_DIMS = {
    "per_token": -1,
    "per_head": (2, 3),
    "per_channel": (0, 1, 2),
    "per_tensor": (0, 1, 2, 3),
}


class TracingQuantizer(Quantizer):
    """Wrap Quantizer to track dispatch path without changing quant logic."""

    def __init__(self, qconfig):
        super().__init__(qconfig)
        self.trace = []

    def quantize(self, x):
        self.trace.append("quantize")
        return super().quantize(x)

    def _quantize_impl(self, x):
        self.trace.append("_quantize_impl")
        return super()._quantize_impl(x)

    def _quantize_per_token(self, x):
        self.trace.append("_quantize_per_token")
        return super()._quantize_per_token(x)

    def _quantize_per_head(self, x):
        self.trace.append("_quantize_per_head")
        return super()._quantize_per_head(x)

    def _quantize_per_channel(self, x):
        self.trace.append("_quantize_per_channel")
        return super()._quantize_per_channel(x)

    def _quantize_per_tensor(self, x):
        self.trace.append("_quantize_per_tensor")
        return super()._quantize_per_tensor(x)


class TestQuantizerPipeline(unittest.TestCase):
    def setUp(self):
        # Shape [B, H, T, D] = [1, 2, 2, 4]
        # The last channel is all-zero to validate eps handling in per-channel mode.
        self.x = torch.tensor(
            [[
                [[1.0, -1.0, 0.5, 0.0], [2.0, -2.0, 1.0, 0.0]],
                [[0.25, -0.25, 0.75, 0.0], [-3.0, 3.0, -1.5, 0.0]],
            ]],
            dtype=torch.float32,
        )
        self.eps = 1e-8

    def _build_qconfig(self, *, enabled=True, qdtype="int4", granularity="per_token", scheme="symmetric"):
        return QuantizationConfig(
            enabled=enabled,
            qdtype=qdtype,
            granularity=granularity,
            scheme=scheme,
        )

    def _reference_quantize(self, x, qdtype, granularity):
        qmin, qmax = Q_RANGES[qdtype]
        absmax = x.abs().amax(dim=REDUCE_DIMS[granularity], keepdim=True)
        scale = torch.clamp(absmax / max(qmax, 1), min=self.eps)
        qx = torch.clamp(torch.round(x / scale), qmin, qmax).to(torch.int8)
        return qx, scale

    def test_dispatch_path_from_quantize_to_granularity_impl(self):
        for granularity in REDUCE_DIMS.keys():
            with self.subTest(granularity=granularity):
                qconfig = self._build_qconfig(granularity=granularity, qdtype="int4", scheme="symmetric")
                quantizer = TracingQuantizer(qconfig)

                try:
                    quantizer.quantize(self.x)
                except Exception:
                    # Dispatch path check is independent from quant math success.
                    pass

                self.assertGreaterEqual(len(quantizer.trace), 3)
                self.assertEqual(quantizer.trace[0], "quantize")
                self.assertEqual(quantizer.trace[1], "_quantize_impl")
                self.assertEqual(quantizer.trace[2], f"_quantize_{granularity}")

    def test_symmetric_quantization_matches_reference_for_all_combinations(self):
        """Core correctness test: compare implementation with independent reference math."""
        granularities = tuple(REDUCE_DIMS.keys())
        qdtypes = tuple(Q_RANGES.keys())

        for granularity in granularities:
            for qdtype in qdtypes:
                with self.subTest(granularity=granularity, qdtype=qdtype):
                    qconfig = self._build_qconfig(granularity=granularity, qdtype=qdtype, scheme="symmetric")
                    quantizer = Quantizer(qconfig)
                    want_qx, want_scale = self._reference_quantize(self.x, qdtype, granularity)

                    try:
                        got_qx, got_scale = quantizer.quantize(self.x)
                    except Exception as e:
                        self.fail(
                            "quantize raised an exception for supported symmetric config: "
                            f"granularity={granularity}, qdtype={qdtype}, "
                            f"error={type(e).__name__}: {e}"
                        )

                    self.assertEqual(got_qx.dtype, torch.int8)
                    self.assertEqual(tuple(got_qx.shape), tuple(self.x.shape))
                    self.assertEqual(tuple(got_scale.shape), tuple(want_scale.shape))

                    torch.testing.assert_close(got_qx, want_qx, rtol=0.0, atol=0.0)
                    torch.testing.assert_close(got_scale, want_scale, rtol=0.0, atol=1e-8)

    def test_quantize_disabled_should_passthrough(self):
        qconfig = self._build_qconfig(enabled=False, qdtype="int4")
        quantizer = Quantizer(qconfig)
        out = quantizer.quantize(self.x)

        self.assertIsInstance(out, torch.Tensor)
        torch.testing.assert_close(out, self.x, rtol=0.0, atol=0.0)

    def test_invalid_shape_raises_value_error(self):
        bad_x = torch.randn(2, 3, 4)  # not [B, H, T, D]
        for granularity in REDUCE_DIMS.keys():
            with self.subTest(granularity=granularity):
                qconfig = self._build_qconfig(granularity=granularity, qdtype="int4")
                quantizer = Quantizer(qconfig)
                with self.assertRaises(ValueError):
                    quantizer.quantize(bad_x)

    def test_non_float_input_raises_type_error(self):
        bad_x = torch.randint(-3, 3, size=(1, 2, 2, 4), dtype=torch.int32)
        for granularity in REDUCE_DIMS.keys():
            with self.subTest(granularity=granularity):
                qconfig = self._build_qconfig(granularity=granularity, qdtype="int4")
                quantizer = Quantizer(qconfig)
                with self.assertRaises(TypeError):
                    quantizer.quantize(bad_x)


if __name__ == "__main__":
    print("Running quantizer pipeline tests...")
    unittest.main(verbosity=2)
