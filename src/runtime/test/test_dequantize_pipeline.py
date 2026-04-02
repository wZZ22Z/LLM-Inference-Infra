#!/usr/bin/env python3
"""Dequantization pipeline and correctness tests.

Usage:
  python src/runtime/test/test_dequantize_pipeline.py
"""

from __future__ import annotations

import inspect
import sys
import types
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

DEQUANT_METHOD_BY_GRANULARITY = {
    "per_token": "_dequantize_per_token",
    "per_head": "_dequantize_per_head",
    "per_channel": "_dequantize_per_channel",
    "per_tensor": "_dequantize_per_tensor",
}

SCALE_SHAPE_BY_GRANULARITY = {
    "per_token": (1, 2, 2, 1),
    "per_head": (1, 2, 1, 1),
    "per_channel": (1, 1, 1, 4),
    "per_tensor": (1, 1, 1, 1),
}


class TestDequantizePipeline(unittest.TestCase):
    def setUp(self):
        # Shape [B, H, T, D] = [1, 2, 2, 4]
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

    def _reference_dequantize(self, qx, scale):
        return qx.to(scale.dtype) * scale

    def _call_dequant_branch(self, quantizer, granularity, qx, scale):
        method_name = DEQUANT_METHOD_BY_GRANULARITY[granularity]
        return getattr(quantizer, method_name)(qx, scale)

    def test_dequantize_api_contract_should_accept_scale(self):
        """Public dequantize API should include `scale` to be practically usable."""
        deq_params = inspect.signature(Quantizer.dequantize).parameters
        impl_params = inspect.signature(Quantizer._dequantize_impl).parameters

        self.assertIn(
            "scale",
            deq_params,
            "`dequantize` should accept `scale`; otherwise it cannot run branch dequantization correctly.",
        )
        self.assertIn(
            "scale",
            impl_params,
            "`_dequantize_impl` should accept `scale` and pass it to branch methods.",
        )

    def test_dequantize_impl_dispatch_to_expected_branch(self):
        qx = torch.zeros_like(self.x, dtype=torch.int8)
        scale = torch.ones((1, 1, 1, 1), dtype=torch.float32)

        def _make_stub(tag):
            def _stub(self, *args, **kwargs):
                self._dispatch_hit = tag
                local_qx = args[0] if args else kwargs["qx"]
                return torch.zeros_like(local_qx, dtype=torch.float32)

            return _stub

        for granularity in DEQUANT_METHOD_BY_GRANULARITY:
            with self.subTest(granularity=granularity):
                qconfig = self._build_qconfig(granularity=granularity)
                quantizer = Quantizer(qconfig)
                quantizer._dispatch_hit = None

                for method_name in DEQUANT_METHOD_BY_GRANULARITY.values():
                    setattr(quantizer, method_name, types.MethodType(_make_stub(method_name), quantizer))

                dequant_impl_params = inspect.signature(quantizer._dequantize_impl).parameters
                if "scale" in dequant_impl_params:
                    out = quantizer._dequantize_impl(qx, scale)
                else:
                    out = quantizer._dequantize_impl(qx)

                self.assertEqual(quantizer._dispatch_hit, DEQUANT_METHOD_BY_GRANULARITY[granularity])
                self.assertEqual(tuple(out.shape), tuple(qx.shape))

    def test_symmetric_dequantization_matches_reference_for_all_combinations(self):
        """Core correctness: branch dequant result must equal qx * scale."""
        for granularity in DEQUANT_METHOD_BY_GRANULARITY:
            for qdtype in Q_RANGES:
                with self.subTest(granularity=granularity, qdtype=qdtype):
                    qconfig = self._build_qconfig(granularity=granularity, qdtype=qdtype, scheme="symmetric")
                    quantizer = Quantizer(qconfig)

                    qx, scale = quantizer.quantize(self.x)
                    got_x_hat = self._call_dequant_branch(quantizer, granularity, qx, scale)
                    want_x_hat = self._reference_dequantize(qx, scale)

                    self.assertEqual(tuple(got_x_hat.shape), tuple(self.x.shape))
                    self.assertEqual(got_x_hat.dtype, scale.dtype)
                    torch.testing.assert_close(got_x_hat, want_x_hat, rtol=0.0, atol=0.0)

    def test_quantize_then_dequantize_round_trip_error_bound(self):
        """For nearest rounding without saturation: |x - x_hat| <= 0.5 * scale."""
        for granularity in DEQUANT_METHOD_BY_GRANULARITY:
            for qdtype in Q_RANGES:
                with self.subTest(granularity=granularity, qdtype=qdtype):
                    qconfig = self._build_qconfig(granularity=granularity, qdtype=qdtype, scheme="symmetric")
                    quantizer = Quantizer(qconfig)

                    qx, scale = quantizer.quantize(self.x)
                    x_hat = self._call_dequant_branch(quantizer, granularity, qx, scale)
                    err = (self.x - x_hat).abs()

                    # Broadcast-safe bound; tiny slack handles fp compare jitter.
                    bound = scale * 0.5 + 1e-7
                    self.assertTrue(torch.all(err <= bound).item())

    def test_dequantize_input_validation(self):
        qconfig = self._build_qconfig(granularity="per_token", qdtype="int4", scheme="symmetric")
        quantizer = Quantizer(qconfig)

        qx_good = torch.zeros((1, 2, 2, 4), dtype=torch.int8)
        scale_good = torch.ones((1, 2, 2, 1), dtype=torch.float32)

        with self.assertRaises(ValueError):
            quantizer._dequantize_per_token(torch.zeros((2, 3, 4), dtype=torch.int8), scale_good)

        with self.assertRaises(ValueError):
            quantizer._dequantize_per_token(qx_good, torch.ones((1, 2, 2), dtype=torch.float32))

        with self.assertRaises(TypeError):
            quantizer._dequantize_per_token(qx_good.to(torch.float32), scale_good)

        with self.assertRaises(TypeError):
            quantizer._dequantize_per_token(qx_good, scale_good.to(torch.int32))

    def test_dequantize_asymmetric_not_implemented(self):
        qx = torch.zeros_like(self.x, dtype=torch.int8)

        for granularity in DEQUANT_METHOD_BY_GRANULARITY:
            with self.subTest(granularity=granularity):
                qconfig = self._build_qconfig(granularity=granularity, qdtype="int4", scheme="asymmetric")
                quantizer = Quantizer(qconfig)
                scale = torch.ones(SCALE_SHAPE_BY_GRANULARITY[granularity], dtype=torch.float32)

                with self.assertRaises(NotImplementedError):
                    self._call_dequant_branch(quantizer, granularity, qx, scale)


if __name__ == "__main__":
    print("Running dequantizer pipeline tests...")
    unittest.main(verbosity=2)
