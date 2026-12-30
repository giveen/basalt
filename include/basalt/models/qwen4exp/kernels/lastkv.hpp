#pragma once

#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"

#include <bit>

namespace basalt::kernels::lastkv {

inline constexpr int donor = 6;  // ordinal of layer 27
inline constexpr int sink = 1024, window = 2048;
inline constexpr int ring = sink + 2 * window;  // include the in-flight prefill chunk
inline constexpr int consumers = 9;
inline constexpr uint16_t preview_mask = ((1u << (consumers + 1)) - 1) & ~(1u << donor);

// Each chunk writes all its keys before its first query attends. Reserve two full windows
// after the fixed prefix, so the writes cannot evict a key needed by that first query.
inline constexpr int32_t page_slot(int64_t page, int64_t page_size) {
    const int64_t fixed = sink / page_size, rolling = (ring - sink) / page_size;
    return int32_t(page < fixed ? page : fixed + (page - fixed) % rolling);
}

// One input-major record per set bit, matching checkpoint_lastkv.py
struct Weights {
    float a[2][2][32], b[2][2][32], key[384][384], value[512][512];
    float q1[16][192][128], q3[16][192][128], q2[16][128][384];
    float o1[16][512][128], oq[16][192][128], o2[16][128][256];
};

inline constexpr uint64_t adapter_bytes(uint16_t mask) {
    return std::popcount(mask) * sizeof(Weights);
}

// Both pools use the same format. The caller passes unrotated queries and receives
// unrotated values even for NVFP4, since the learned projections use that basis.
// Split-K decode on 4-cell pages. Scratch holds qsa_decode_attn_scratch_floats(2051, s)
// floats per row, including for selections shorter than the full budget.
void decode(const float* weights, int record, const QsaAttnPools& local, const QsaAttnPools& history,
            const int32_t* ids, const int32_t* steps, int cap, int rows, const float* q,
            float* scratch, float* out, void* stream);

}  // namespace basalt::kernels::lastkv
