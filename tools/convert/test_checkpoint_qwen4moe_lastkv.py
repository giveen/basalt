"""LastKV packs cannot silently fall back to ordinary Qwen4 attention."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import checkpoint_lastkv as lk
import model_sections as S
from qwen4moe_fixture import build
from test_checkpoint import write_safetensors


class LastKVTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.text = {
            "lastkv_kv_policy": "custom", "lastkv_donor_layers": [27],
            "lastkv_consumer_to_donor": {str(i): 27 for i in range(3, 40, 4) if i != 27},
            "lastkv_prev_chunk_mode": "sliding_1c", "lastkv_use_prev_chunk_blend": False,
            "lastkv_sink_tokens": 1024, "lastkv_chunk_size": 2048, "lastkv_keep_own_indexer": True,
            "lastkv_use_cross_head_dual_donor": True, "lastkv_use_dyn_adapter": True,
            "lastkv_use_kv_adapter": True, "lastkv_dyn_rank": 128, "lastkv_alphas_path": lk.SIDECAR,
            "num_hidden_layers": 40, "hidden_size": 2048, "num_attention_heads": 16, "num_key_value_heads": 2,
            "head_dim": 256, "indexer_budget": 2048, "indexer_compress_ratio": 4,
            "layer_types": (["linear_attention"] * 3 + ["indexed_attention"]) * 10,
        }

    def test_config(self):
        self.assertIsNone(lk.section(self.path, {}))
        with self.assertRaisesRegex(S.ConvertError, lk.SIDECAR):
            lk.section(self.path, self.text)
        for key in ("lastkv_donor_layers", "lastkv_chunk_size", "lastkv_keep_own_indexer", "lastkv_alphas_path"):
            with self.subTest(key=key), self.assertRaisesRegex(S.ConvertError, key):
                lk.section(self.path, {**self.text, key: None})
        write_safetensors(self.path / lk.SIDECAR, {})
        with self.assertRaisesRegex(S.ConvertError, "mk_rope_a_hi"):
            lk.section(self.path, self.text)
        with self.assertRaises(S.ConvertError):
            lk.section(self.path, {})

    def test_hybrid_requires_standalone_lastkv(self):
        build(self.path)
        out = self.path / "model.basalt"
        cmd = [sys.executable, str(Path(__file__).with_name("convert.py")), "--lastkv-hybrid", "--out", str(out)]
        for opts, error in (([], "needs a standalone"), (["--checkpoint", str(self.path)], "requires a LastKV Preview")):
            run = subprocess.run([*cmd, *opts], capture_output=True, text=True)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn(f"--lastkv-hybrid {error}", run.stderr)
            self.assertFalse(out.exists())

    def test_hybrid_metadata(self):
        self.assertEqual(lk.metadata(False), {"qwen4exp.lastkv.version": 1, "tokenizer.chat_protocol": "qwen4"})
        self.assertEqual(lk.HYBRID_CONSUMERS, (3, 7, 11, 23, 35, 39))
        kv = lk.metadata(True)
        self.assertEqual(kv["qwen4exp.lastkv.version"], 2)
        mask = kv["qwen4exp.lastkv.consumer_mask"]
        self.assertIs(type(mask), int)
        self.assertEqual(mask, 0b1100100111)

    @patch.object(lk, "FIELDS", {"first": (2,), "second": (1,)})
    def test_per_consumer_order_and_validation(self):
        rows = np.arange(27, dtype="<f4").reshape(9, 3)
        def write(shape):
            write_safetensors(self.path / lk.SIDECAR, {
                "blend_params.second": ("F32", shape, rows[:, 2].tobytes()),
                "blend_params.first": ("F32", (9, 2), rows[:, :2].tobytes()),
            })
        write((9, 1))
        self.assertEqual(lk.section(self.path, self.text), rows.tobytes())
        keep = [layer not in lk.HYBRID_FULL_LAYERS for layer in lk.CONSUMERS]
        self.assertEqual(lk.section(self.path, self.text, hybrid=True), rows[keep].tobytes())
        write((1, 9))
        with self.assertRaisesRegex(S.ConvertError, "second"):
            lk.section(self.path, self.text)
        rows[keep.index(False), 0] = np.nan  # even an adapter omitted from the hybrid pack must validate
        write((9, 1))
        for hybrid in (False, True):
            with self.assertRaisesRegex(S.ConvertError, "nonfinite"):
                lk.section(self.path, self.text, hybrid=hybrid)
