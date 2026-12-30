#pragma once

#include "basalt/kernels/kv_fp4.cuh"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/lastkv.hpp"
#include "fwht256.cuh"

#include <cuda_fp16.h>
#include <math_constants.h>

namespace basalt::kernels::lastkv {

inline constexpr int capacity = 2048 + 3;   // selected tokens plus the unfinished block
inline constexpr int heads = 16;

template<bool Max = false>
__device__ __forceinline__ float warp(float x) {
    for (int d = 16; d; d >>= 1) {
        float y = __shfl_xor_sync(0xffffffff, x, d);
        x = Max ? fmaxf(x, y) : x + y;
    }
    return x;
}

// All stages use eight warps with one shared reduction slot per warp.
template<bool Max = false>
__device__ float reduce(float x, float* buffer) {
    const int lane = threadIdx.x & 31;
    x = warp<Max>(x);
    __syncthreads();
    if (!lane) buffer[threadIdx.x / 32] = x;
    __syncthreads();
    return warp<Max>(lane < 8 ? buffer[lane] : (Max ? -CUDART_INF_F : 0.f));
}

template<int N>
__device__ float rms(const float* values, float* buffer) {
    float v = 0;
    for (int i = threadIdx.x; i < N; i += 256) v = fmaf(values[i], values[i], v);
    return sqrtf(reduce<false>(v, buffer) / N + 1e-6f);
}

// The two pools have the same page geometry. The projected query reads both donor
// heads, starting at head zero. A local query reads only its own KV head.
__device__ __forceinline__ int pool_row(const QsaAttnPools& local, const QsaAttnPools& history,
                                        int id, int group, bool far) {
    const int page = (far ? history.page_table : local.page_table)[id / 4];
    return (page * 2 + (far ? 0 : group)) * 4 + id % 4;
}

// Same modes as qsa_decode_attn. Each NVFP4 block pairs two 16-value groups:
// their scales occupy the two bytes of d and their codes share each byte of qs.
template<int Mode, bool Key>
__device__ __forceinline__ float read(const QsaAttnPools& p, int row, int d) {
    static_assert(Mode == 0 || Mode == 1 || Mode == 4);
    const size_t i = (size_t) row * 256 + d;
    if constexpr (Mode == 4) {
        const auto& b = reinterpret_cast<const block_q4_0*>(Key ? p.k_q4 : p.v_q4)[i / QK4_0];
        const unsigned scale = (d & 16) ? b.d >> 8 : b.d & 255;
        const unsigned pair = b.qs[d & 15];
        const unsigned code = (d & 16) ? pair >> 4 : pair & 15;
        return kv4_e2m1_value14(code) * (kv4_e4m3_value(scale) * 16384.f);
    } else if constexpr (Mode == 1) {
        const float scale = __half2float(reinterpret_cast<const half*>(Key ? p.k_scale : p.v_scale)[i / 64]);
        return scale * (Key ? p.k_q : p.v_q)[i];
    }
    return __half2float(reinterpret_cast<const half*>(Key ? p.k_pool : p.v_pool)[i]);
}

}  // namespace basalt::kernels::lastkv
