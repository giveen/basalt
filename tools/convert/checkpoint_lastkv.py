"""Qwen4 LastKV Preview. Records are ordered by layer, all nine in v1 or the sharing subset in v2."""
import math

import numpy as np

import model_sections as S


CONSUMERS = (3, 7, 11, 15, 19, 23, 31, 35, 39)
HYBRID_FULL_LAYERS = (15, 19, 31)  # zero-based layers in addition to the donor
HYBRID_CONSUMERS = tuple(layer for layer in CONSUMERS if layer not in HYBRID_FULL_LAYERS)
SIDECAR = "lastkv_alphas.safetensors"
# Static matrices keep the checkpoint's input-major order. Dynamic matrices are per query head.
FIELDS = {
    "mk_rope_a_hi": (2, 2, 32), "mk_rope_b_hi": (2, 2, 32),
    "mk_nope_hi": (384, 384), "mv_hi": (512, 512),
    "dynq_w1": (16, 192, 128), "dynq_w3": (16, 192, 128), "dynq_w2": (16, 128, 384),
    "dyno_w1": (16, 512, 128), "dyno_wq": (16, 192, 128), "dyno_w2": (16, 128, 256),
}


def metadata(hybrid):
    kv = {"qwen4exp.lastkv.version": 2 if hybrid else 1, "tokenizer.chat_protocol": "qwen4"}
    if hybrid:
        kv["qwen4exp.lastkv.consumer_mask"] = sum(1 << ((layer - 3) // 4) for layer in HYBRID_CONSUMERS)
    return kv


def section(directory, text, *, hybrid=False):
    path = directory / SIDECAR
    if not any(k.startswith("lastkv_") for k in text) and not path.exists():
        if hybrid:
            raise S.ConvertError("--lastkv-hybrid requires a LastKV Preview checkpoint")
        return None
    expected = {
        "lastkv_kv_policy": "custom", "lastkv_donor_layers": [27],
        "lastkv_consumer_to_donor": {str(i): 27 for i in CONSUMERS},
        "lastkv_prev_chunk_mode": "sliding_1c", "lastkv_use_prev_chunk_blend": False,
        "lastkv_sink_tokens": 1024, "lastkv_chunk_size": 2048, "lastkv_keep_own_indexer": True,
        "lastkv_use_cross_head_dual_donor": True, "lastkv_use_dyn_adapter": True,
        "lastkv_use_kv_adapter": True, "lastkv_dyn_rank": 128, "lastkv_alphas_path": SIDECAR,
        "num_hidden_layers": 40, "hidden_size": 2048, "num_attention_heads": 16,
        "num_key_value_heads": 2, "head_dim": 256, "indexer_budget": 2048, "indexer_compress_ratio": 4,
        "layer_types": ["linear_attention"] * 3 + ["indexed_attention"],
    }
    expected["layer_types"] *= 10
    for key, value in expected.items():
        if text.get(key) != value:
            raise S.ConvertError(f"LastKV Preview requires {key} = {value}")
    if text.get("lastkv_consumer_to_lo_donor"):
        raise S.ConvertError("LastKV Preview supports one donor")
    if not path.is_file():
        raise S.ConvertError(f"LastKV Preview requires {path}")
    header, base = S.read_safetensors_header(path)
    record = np.empty((len(CONSUMERS), sum(math.prod(s) for s in FIELDS.values())), dtype="<f4")
    offset = 0
    for name, dims in FIELDS.items():
        key = "blend_params." + name
        info = header.get(key, {})
        width = math.prod(dims)
        if info.get("dtype") != "F32" or info.get("shape") != [len(CONSUMERS), *dims]:
            raise S.ConvertError(f"{path}: missing or invalid LastKV tensor {key}")
        begin, end = info["data_offsets"]
        count = len(CONSUMERS) * width
        if begin < 0 or end - begin != 4 * count:
            raise S.ConvertError(f"{path}: invalid byte range for {key}")
        values = np.fromfile(path, dtype="<f4", count=count, offset=base + begin)
        if values.size != count or not np.isfinite(values).all():
            raise S.ConvertError(f"{path}: truncated or nonfinite {key}")
        record[:, offset:offset + width] = values.reshape(len(CONSUMERS), width)
        offset += width
    if hybrid:
        record = record[[CONSUMERS.index(layer) for layer in HYBRID_CONSUMERS]]
    return record.tobytes()
