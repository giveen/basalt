#include "basalt/models/qwen4exp/kernels/lastkv.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

namespace basalt::kernels::lastkv {
namespace {

struct Scratch {
    float q[256], projected[512], hidden[128], linear[384];
    float history[512], out[256], reduce[8], prob[2051];
    int row[2051];
};

template<bool Max = false>
__device__ float warp(float x) {
    for (int d = 16; d; d >>= 1) {
        float y = __shfl_xor_sync(0xffffffff, x, d);
        x = Max ? fmaxf(x, y) : x + y;
    }
    return x;
}

template<bool Max = false>
__device__ float reduce(float x, Scratch& sm) {
    const int t = threadIdx.x;
    x = warp<Max>(x);
    __syncthreads();
    if (!(t & 31)) sm.reduce[t / 32] = x;
    __syncthreads();
    return warp<Max>((t & 31) < 8 ? sm.reduce[t & 31] : (Max ? -CUDART_INF_F : 0.f));
}

__device__ float rms(const float* x, int n, Scratch& sm) {
    float v = 0;
    for (int i = threadIdx.x; i < n; i += 256) v += x[i] * x[i];
    return sqrtf(reduce(v, sm) / n + 1e-6f);
}

template<int In, int Out>
__device__ float project(const float* x, const float (&w)[In][Out], int col) {
    float sum = 0;
    #pragma unroll 4
    for (int i = 0; i < In; ++i) sum = fmaf(x[i], w[i][col], sum);
    return sum;
}

__device__ float silu(float x) { return x / (1.f + expf(-x)); }

__device__ void query(const Weights& w, int h, float norm, Scratch& sm) {
    const int t = threadIdx.x, g = h / 8;
    if (t < 64) {
        int k = t / 32, r = t % 32;
        float a = w.a[k][g][r], b = w.b[k][g][r];
        float x = sm.q[r], y = sm.q[r + 32];
        sm.projected[k * 256 + r] = a * x + b * y;
        sm.projected[k * 256 + r + 32] = a * y - b * x;
    }
    if (t < 128) {
        float u = project(sm.q + 64, w.q1[h], t) / norm;
        sm.hidden[t] = silu(u) * (project(sm.q + 64, w.q3[h], t) / norm);
    }
    // The query sees the transpose of the key mapping, restricted to its output KV head.
    for (int j = t; j < 384; j += 256) {
        float v = 0;
        #pragma unroll 4
        for (int i = 0; i < 192; ++i) v = fmaf(sm.q[i + 64], w.key[j][g * 192 + i], v);
        sm.linear[j] = v;
    }
    __syncthreads();
    float scale = rms(sm.linear, 384, sm);
    for (int j = t; j < 384; j += 256)
        sm.projected[(j / 192) * 256 + 64 + j % 192] =
            sm.linear[j] + scale * tanhf(project(sm.hidden, w.q2[h], j));
    __syncthreads();
}

template<bool Int8, bool Key>
__device__ float read(const QsaAttnPools& p, int row, int d) {
    const size_t i = (size_t) row * 256 + d;
    if constexpr (Int8) {
        const float scale = __half2float(reinterpret_cast<const half*>(Key ? p.k_scale : p.v_scale)[i / 64]);
        return scale * (Key ? p.k_q : p.v_q)[i];
    }
    return __half2float(reinterpret_cast<const half*>(Key ? p.k_pool : p.v_pool)[i]);
}

template<bool Int8>
__device__ float mix(const QsaAttnPools& local, const QsaAttnPools& history, const int* ids, int n,
                     int pos, int page, int h, Scratch& sm) {
    const int t = threadIdx.x, lane = t % 32;
    float high = -CUDART_INF_F;
    for (int i = t / 32; i < n; i += 8) {
        int cell = ids[i];
        bool far = cell >= sink && cell <= pos - window;
        const auto& pool = far ? history : local;
        int row = (pool.page_table[cell / page] * 2 + (far ? 0 : h / 8)) * page + cell % page;
        float score = 0;
        #pragma unroll
        for (int d = lane; d < 256; d += 32) {
            if (far) {
                score += sm.projected[d] * read<Int8, true>(history, row, d);
                score += sm.projected[d + 256] * read<Int8, true>(history, row + page, d);
            } else {
                score += sm.q[d] * read<Int8, true>(local, row, d);
            }
        }
        score = warp(score) * (1.f / 16);
        if (!lane) {
            sm.row[i] = far ? ~row : row;
            sm.prob[i] = score;
        }
        high = fmaxf(high, score);
    }
    high = reduce<true>(high, sm);
    float sum = 0;
    for (int i = t; i < n; i += 256) {
        float v = expf(sm.prob[i] - high);
        sm.prob[i] = v;
        sum += v;
    }
    float inv = 1.f / reduce(sum, sm);
    float own = 0, a = 0, b = 0;
    for (int i = 0; i < n; ++i) {
        float p = sm.prob[i];
        int r = sm.row[i];
        if (r >= 0) own += p * read<Int8, false>(local, r, t);
        else {
            a += p * read<Int8, false>(history, ~r, t);
            b += p * read<Int8, false>(history, (~r) + page, t);
        }
    }
    sm.history[t] = a * inv;
    sm.history[t + 256] = b * inv;
    __syncthreads();
    return own * inv;
}

__device__ float combine(const Weights& w, int h, float norm, Scratch& sm) {
    const int t = threadIdx.x;
    float scale = rms(sm.history, 512, sm);
    if (t < 128) {
        float u = project(sm.history, w.o1[h], t) / scale;
        sm.hidden[t] = silu(u) * (project(sm.q + 64, w.oq[h], t) / norm);
    }
    float y = project(sm.history, w.value, h / 8 * 256 + t);
    sm.out[t] = y;
    __syncthreads();
    float gain = rms(sm.out, 256, sm);
    return y + gain * tanhf(project(sm.hidden, w.o2[h], t));
}

template<bool Int8, class Q>
__global__ void attention(const Weights* w, QsaAttnPools local, QsaAttnPools history,
                          const int* ids, const int* steps, int cap, int page, const Q* q,
                          const Q* gate, float* decoded, half* prompt) {
    __shared__ Scratch sm;
    const int h = blockIdx.x, token = blockIdx.y, t = threadIdx.x;
    const int* step = steps + token * kStepCount;
    const int pos = step[kStepPos], n = step[kStepWidth];
    const int base = (token * 16 + h) * 256;
    sm.q[t] = float(q[base + t]);
    __syncthreads();
    float norm = 1;
    if (pos >= sink + window) {
        norm = rms(sm.q + 64, 192, sm);
        query(*w, h, norm, sm);
    }
    float y = mix<Int8>(local, history, ids + token * cap, n, pos, page, h, sm);
    if (pos >= sink + window) y += combine(*w, h, norm, sm);
    if (prompt) prompt[base + t] = __float2half(y / (1.f + expf(-float(gate[base * 2 + 256 + t]))));
    else decoded[base + t] = y;
}

}  // namespace

void attend(const float* weights, int ordinal, const QsaAttnPools& local, const QsaAttnPools& history,
            const int32_t* ids, const int32_t* steps, int cap, int page_size, int rows,
            const void* q, bool bf16, const void* q_gate, float* decoded, uint16_t* prompt, void* stream) {
    const auto* w = reinterpret_cast<const Weights*>(weights) + (ordinal < donor ? ordinal : ordinal - 1);
    auto launch = [&](auto* query) {
        using Ptr = decltype(query);
        const dim3 grid(16, rows);
        if (local.k_q)
            attention<true><<<grid, 256, 0, (cudaStream_t) stream>>>(w, local, history, ids, steps, cap, page_size,
                query, static_cast<Ptr>(q_gate), decoded, reinterpret_cast<half*>(prompt));
        else
            attention<false><<<grid, 256, 0, (cudaStream_t) stream>>>(w, local, history, ids, steps, cap, page_size,
                query, static_cast<Ptr>(q_gate), decoded, reinterpret_cast<half*>(prompt));
    };
    if (bf16) launch(static_cast<const __nv_bfloat16*>(q));
    else launch(static_cast<const float*>(q));
}

}  // namespace basalt::kernels::lastkv
