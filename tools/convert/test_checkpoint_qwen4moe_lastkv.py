"""LastKV packs cannot silently fall back to ordinary Qwen4 attention."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import checkpoint_lastkv as lk
import model_sections as S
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
        write((1, 9))
        with self.assertRaisesRegex(S.ConvertError, "second"):
            lk.section(self.path, self.text)
        rows[8, 0] = np.nan
        write((9, 1))
        with self.assertRaisesRegex(S.ConvertError, "nonfinite"):
            lk.section(self.path, self.text)
