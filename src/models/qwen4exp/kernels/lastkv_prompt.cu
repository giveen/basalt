#include "basalt/models/qwen4exp/kernels/lastkv_prompt.hpp"
#include "lastkv_common.cuh"
#include "basalt/kernels/cuda_launch.hpp"

#include <cuda_bf16.h>
#include <algorithm>

namespace basalt::kernels::lastkv {
namespace {

constexpr int batch = 8;

struct Row {
    float donor[512];   // projected query, then the two weighted value heads
    float own[256];
};

// Each weight is loaded once for a group of adjacent tokens. Preserve the order of
// the scalar dot products regardless of where a token appears in the chunk.
template<int M, int N>
__device__ void project(const float (&x)[batch][M], const float (&w)[M][N], int col, float (&y)[batch]) {
#pragma unroll 4
    for (int i = 0; i < M; ++i) {
        const float wij = w[i][col];
#pragma unroll
        for (int r = 0; r < batch; ++r) y[r] = fmaf(x[r][i], wij, y[r]);
    }
}

struct Query {
    float x[batch][192], hidden[batch][128], linear[batch][384], sum[8];
    float key[384][17];   // input-major key map transposed in strips, padded across shared-memory banks
};

template<class Q>
__device__ void query_rows(const Weights& w, int h, int first, int rows, const Q* q, Row* scratch, Query& s) {
    const int t = threadIdx.x, g = h / 8;
#pragma unroll
    for (int r = 0; r < batch; ++r) {
        const int i = min(first + r, rows - 1);
        const Q* in = q + (i * 16 + h) * 256;
        if (t < 192) s.x[r][t] = float(in[t + 64]);
        if (t < 64 && first + r < rows) {
            const int k = t / 32, d = t % 32;
            const float a = w.a[k][g][d], b = w.b[k][g][d];
            const float x = float(in[d]), y = float(in[d + 32]);
            float* p = scratch[i].donor + k * 256;
            p[d] = a * x + b * y;
            p[d + 32] = a * y - b * x;
        }
    }
    __syncthreads();
    float norm[batch];
#pragma unroll
    for (int r = 0; r < batch; ++r) norm[r] = rms<192>(s.x[r], s.sum);
    if (t < 128) {
        float a[batch]{}, b[batch]{};
        project(s.x, w.q1[h], t, a);
        project(s.x, w.q3[h], t, b);
#pragma unroll
        for (int r = 0; r < batch; ++r) {
            const float u = a[r] / norm[r];
            s.hidden[r][t] = (u / (1.f + expf(-u))) * (b[r] / norm[r]);
        }
    }
    // Query times the transpose of the key map. Consecutive threads fetch
    // contiguous weights before switching to the output-column decomposition.
    float a[batch]{}, b[batch]{};
    for (int i = 0; i < 192; i += 16) {
        __syncthreads();
#pragma unroll
        for (int j = t; j < 384 * 4; j += 256) {
            const int col = j / 4, k = (j & 3) * 4;
            const float4 z = *reinterpret_cast<const float4*>(&w.key[col][g * 192 + i + k]);
            s.key[col][k] = z.x;
            s.key[col][k + 1] = z.y;
            s.key[col][k + 2] = z.z;
            s.key[col][k + 3] = z.w;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 16; ++k) {
#pragma unroll
            for (int r = 0; r < batch; ++r) {
                a[r] = fmaf(s.x[r][i + k], s.key[t][k], a[r]);
                if (t < 128) b[r] = fmaf(s.x[r][i + k], s.key[t + 256][k], b[r]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < batch; ++r) {
        s.linear[r][t] = a[r];
        if (t < 128) s.linear[r][t + 256] = b[r];
    }
    __syncthreads();
    float gain[batch];
#pragma unroll
    for (int r = 0; r < batch; ++r) gain[r] = rms<384>(s.linear[r], s.sum);
    for (int col = t; col < 384; col += 256) {
        float delta[batch]{};
        project(s.hidden, w.q2[h], col, delta);
#pragma unroll
        for (int r = 0; r < batch; ++r)
            if (first + r < rows)
                scratch[first + r].donor[(col / 192) * 256 + 64 + col % 192] =
                    s.linear[r][col] + gain[r] * tanhf(delta[r]);
    }
}

template<class Q>
__global__ void query_kernel(const Weights* w, int head0, int rows, const Q* q, Row* scratch) {
    __shared__ Query s;
    query_rows(*w, head0 + blockIdx.y, blockIdx.x * batch, rows, q, scratch + blockIdx.y * rows, s);
}

template<int Mode> struct Decoded {};
template<> struct Decoded<4> {
    float value[256][16];
};

template<int group, int Mode>
struct Group : Decoded<Mode> {
    int row[capacity], first, last;
    // All probabilities consumed by a value gather share one row.
    union {
        alignas(16) float prob[capacity][group];
        Row weighted[group];  // reuse the probabilities after the NVFP4 value sums
    };
    float sum[8];
};

// NVFP4 pairs low/high nibbles 16 lanes apart. Fetch only that lane's scale
// byte and code byte, then index the exact E4M3 × E2M1 products.
template<int Mode, bool Key, int group>
__device__ __forceinline__ float gather(const Group<group, Mode>& s, const QsaAttnPools& pool, int row, int d) {
    if constexpr (Mode == 4) {
        const auto* b = (Key ? pool.k_q4 : pool.v_q4) + (size_t(row) * 8 + (d >> 5)) * sizeof(block_q4_0);
        const unsigned hi = (d >> 4) & 1;
        const unsigned code = (b[2 + (d & 15)] >> (hi * 4)) & 15;
        return s.value[b[hi]][code];
    } else {
        return read<Mode, Key>(pool, row, d);
    }
}

// Do the two dot products in separate loops so only one set of queries is live.
template<bool Far, int Mode, int group, class Q>
__device__ void scores(const QsaAttnPools& pool, const Q* q, int stride, Row* scratch, Group<group, Mode>& s,
                       int n, float& mx) {
    const int lane = threadIdx.x & 31;
    static_assert(group == 2 || group == 8);
    float x[group][Far ? 2 : 1][8];
#pragma unroll
    for (int h = 0; h < group; ++h) {
#pragma unroll
        for (int part = 0; part < (Far ? 2 : 1); ++part) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int d = lane + k * 32;
                x[h][part][k] = Far ? scratch[h * stride].donor[part * 256 + d] : float(q[h * 256 + d]);
            }
            // The adapters operate in the original basis. Only attention uses rotated NVFP4 rows.
            if constexpr (Mode == 4) fwht256_regs(x[h][part], lane, 1.f / 16);
        }
    }
    const int shared = s.last - s.first;
    const int count = Far ? shared : n - shared;
    for (int j = threadIdx.x / 32; j < count; j += 8) {
        const int i = Far ? s.first + j : (j < s.first ? j : j + shared);
        const int row = s.row[i];
        float dot[group]{};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float a = gather<Mode, true>(s, pool, row, lane + k * 32);
            const float b = Far ? gather<Mode, true>(s, pool, row + 4, lane + k * 32) : 0.f;
#pragma unroll
            for (int h = 0; h < group; ++h) {
                dot[h] = fmaf(x[h][0][k], a, dot[h]);
                if constexpr (Far) dot[h] = fmaf(x[h][1][k], b, dot[h]);
            }
        }
        // Each XOR stage halves the lanes needed per head. Keep the two
        // halves of the head group in opposite lanes, preserving the sum tree.
        constexpr int width = 32 / group;
#pragma unroll
        for (int k = group / 2; k; k >>= 1) {
            const bool upper = (lane & (k * width)) != 0;
#pragma unroll
            for (int h = 0; h < k; ++h) {
                const float keep = upper ? dot[h + k] : dot[h];
                const float send = upper ? dot[h] : dot[h + k];
                dot[h] = keep + __shfl_xor_sync(0xffffffff, send, k * width);
            }
        }
#pragma unroll
        for (int d = width / 2; d; d >>= 1) dot[0] += __shfl_xor_sync(0xffffffff, dot[0], d);
        const float z = dot[0] * (1.f / 16);
        if (lane % width == 0) s.prob[i][lane / width] = z;
        mx = fmaxf(mx, z);
    }
}

template<int Mode, int group, class Q>
__device__ void mix_rows(const QsaAttnPools& local, const QsaAttnPools& history, const int* ids,
                         int pos, int n, int g, const Q* q, int stride, Row* scratch, Group<group, Mode>& s) {
    const int t = threadIdx.x;
    const int recent = max(sink, pos - window + 1);
    if constexpr (Mode == 4) {
#pragma unroll
        for (int i = t; i < 256 * 16; i += 256)
            s.value[i >> 4][i & 15] = kv4_e2m1_value14(i & 15) * (kv4_e4m3_value(i >> 4) * 16384.f);
    }
    // Selected IDs are ascending. Keep the original softmax indices and the order
    // within each value sum even if a boundary falls inside a page.
    for (int i = t; i <= n; i += 256) {
        const int prev = i ? ids[i - 1] : -1, cell = i < n ? ids[i] : 0x7fffffff;
        if (prev < sink && cell >= sink) s.first = i;
        if (prev < recent && cell >= recent) s.last = i;
        if (i < n) s.row[i] = pool_row(local, history, cell, g, cell >= sink && cell < recent);
    }
    __syncthreads();
    float mx = -CUDART_INF_F;
    scores<false, Mode>(local, q, stride, scratch, s, n, mx);
    scores<true, Mode>(history, q, stride, scratch, s, n, mx);
    float inv[group];
#pragma unroll
    for (int h = 0; h < group; ++h) {
        const float high = reduce<true>(__shfl_sync(0xffffffff, mx, h * (32 / group)), s.sum);
        float total = 0;
        for (int i = t; i < n; i += 256) {
            const float x = expf(s.prob[i][h] - high);
            s.prob[i][h] = x;
            total += x;
        }
        inv[h] = 1.f / reduce<false>(total, s.sum);
    }
    float own[group]{}, a[group]{}, b[group]{};
#pragma unroll 8
    for (int j = 0; j < n - (s.last - s.first); ++j) {
        const int i = j < s.first ? j : j + s.last - s.first;
        const float v = gather<Mode, false>(s, local, s.row[i], t);
#pragma unroll
        for (int h = 0; h < group; ++h) own[h] = fmaf(s.prob[i][h], v, own[h]);
    }
#pragma unroll 8
    for (int i = s.first; i < s.last; ++i) {
        const float v = gather<Mode, false>(s, history, s.row[i], t);
        const float u = gather<Mode, false>(s, history, s.row[i] + 4, t);
#pragma unroll
        for (int h = 0; h < group; ++h) {
            a[h] = fmaf(s.prob[i][h], v, a[h]);
            b[h] = fmaf(s.prob[i][h], u, b[h]);
        }
    }
    if constexpr (Mode == 4) __syncthreads();  // all warps have finished reading prob
#pragma unroll
    for (int h = 0; h < group; ++h) {
        Row& dst = Mode == 4 ? s.weighted[h] : scratch[h * stride];
        dst.own[t] = own[h] * inv[h];
        dst.donor[t] = a[h] * inv[h];
        dst.donor[t + 256] = b[h] * inv[h];
    }
    if constexpr (Mode == 4) {
        // Each warp restores one 256-vector before the nonlinear output adapter and gate.
        __syncthreads();
        const int lane = t & 31;
        for (int i = t / 32; i < 3 * group; i += 8) {
            const int h = i % group, part = i / group;
            const Row& src = s.weighted[h];
            Row& dst = scratch[h * stride];
            const float* from = part == 2 ? src.own : src.donor + part * 256;
            float* to = part == 2 ? dst.own : dst.donor + part * 256;
            float x[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) x[k] = from[lane + k * 32];
            fwht256_regs(x, lane, 1.f / 16);
#pragma unroll
            for (int k = 0; k < 8; ++k) to[lane + k * 32] = x[k];
        }
    }
}

template<int Mode, int group, class Q>
__global__ void __launch_bounds__(256, 1) mix_kernel(QsaAttnPools local, QsaAttnPools history, const int* ids, const int* steps,
                           int cap, int head0, int rows, const Q* q, Row* scratch) {
    extern __shared__ __align__(16) unsigned char buffer[];
    auto& s = *reinterpret_cast<Group<group, Mode>*>(buffer);
    const int token = blockIdx.x, h = head0 + blockIdx.y * group;
    const int* step = steps + token * kStepCount;
    mix_rows<Mode>(local, history, ids + token * cap, step[kStepPos], step[kStepWidth], h / 8,
                   q + (token * 16 + h) * 256, rows, scratch + blockIdx.y * group * rows + token, s);
}

struct Output {
    float x[batch][192], history[batch][512], hidden[batch][128], sum[8];
};

template<class Q>
__device__ void output_rows(const Weights& w, int h, int first, int rows, const Q* q, const Q* gate,
                            const Row* scratch, half* out, Output& s) {
    const int t = threadIdx.x;
#pragma unroll
    for (int r = 0; r < batch; ++r) {
        const int i = min(first + r, rows - 1);
        if (t < 192) s.x[r][t] = float(q[(i * 16 + h) * 256 + 64 + t]);
        s.history[r][t] = scratch[i].donor[t];
        s.history[r][t + 256] = scratch[i].donor[t + 256];
    }
    __syncthreads();
    float norm[batch], scale[batch];
#pragma unroll
    for (int r = 0; r < batch; ++r) {
        norm[r] = rms<192>(s.x[r], s.sum);
        scale[r] = rms<512>(s.history[r], s.sum);
    }
    if (t < 128) {
        float a[batch]{}, b[batch]{};
        project(s.history, w.o1[h], t, a);
        project(s.x, w.oq[h], t, b);
#pragma unroll
        for (int r = 0; r < batch; ++r) {
            const float u = a[r] / scale[r];
            s.hidden[r][t] = (u / (1.f + expf(-u))) * (b[r] / norm[r]);
        }
    }
    float value[batch]{};
    project(s.history, w.value, (h / 8) * 256 + t, value);
    __syncthreads();
    float delta[batch]{};
    project(s.hidden, w.o2[h], t, delta);
#pragma unroll
    for (int r = 0; r < batch; ++r) {
        const float gain = sqrtf(reduce(fmaf(value[r], value[r], 0.f), s.sum) / 256 + 1e-6f);
        const int i = first + r;
        if (i < rows) {
            const int base = (i * 16 + h) * 256;
            const float y = scratch[i].own[t] + (value[r] + gain * tanhf(delta[r]));
            out[base + t] = __float2half(y / (1.f + expf(-float(gate[2 * base + 256 + t]))));
        }
    }
}

template<class Q>
__global__ void output_kernel(const Weights* w, int head0, int rows, const Q* q, const Q* gate,
                              const Row* scratch, half* out) {
    __shared__ Output s;
    output_rows(*w, head0 + blockIdx.y, blockIdx.x * batch, rows, q, gate, scratch + blockIdx.y * rows, out, s);
}

}  // namespace

bool prompt(const float* weights, int record, const QsaAttnPools& local, const QsaAttnPools& history,
            const int32_t* ids, const int32_t* steps, int cap, int page_size, int rows,
            const void* q, bool bf16, const void* gate, float* workspace, uint64_t bytes, uint16_t* out, void* stream) {
    if (bytes < 2 * sizeof(Row) || page_size != 4 || cap <= 0 || cap > capacity || rows <= 0 || !workspace || !weights ||
        record < 0 || record >= consumers || local.kv_fp4 != history.kv_fp4) return false;
    const auto* w = reinterpret_cast<const Weights*>(weights) + record;
    auto* scratch = reinterpret_cast<Row*>(workspace);
    auto cs = (cudaStream_t) stream;
    // One block per KV head reuses the selected rows for its eight queries. A tiny workspace may only hold a pair.
    auto launch = [&]<int group, int Mode, class Q>(const Q* query) {
        constexpr size_t shared = sizeof(Group<group, Mode>);
        if (cuda_launch::ensure_dynamic_smem<mix_kernel<Mode, group, Q>>(shared) != cudaSuccess) return false;
        const int head_tile = (int) std::min<uint64_t>(heads / group, bytes / (group * sizeof(Row))) * group;
        const int limit = (int) std::min<uint64_t>(rows, bytes / (head_tile * sizeof(Row)));
        // Spread short tails over the other launches instead of leaving a nearly empty grid.
        const int parts = (rows + limit - 1) / limit;
        const int tile = std::min(limit, ((rows + batch * parts - 1) / (batch * parts)) * batch);
        for (int begin = 0; begin < rows; begin += tile) {
            const int count = std::min(tile, rows - begin);
            const int offset = begin * heads * 256;
            for (int h = 0; h < heads; h += head_tile) {
                const int n = std::min(head_tile, heads - h);
                const dim3 proj((count + batch - 1) / batch, n), mix(count, n / group);
                query_kernel<<<proj, 256, 0, cs>>>(w, h, count, query + offset, scratch);
                mix_kernel<Mode, group><<<mix, 256, shared, cs>>>(local, history, ids + begin * cap,
                    steps + begin * kStepCount, cap, h, count, query + offset, scratch);
                output_kernel<<<proj, 256, 0, cs>>>(w, h, count, query + offset, static_cast<const Q*>(gate) + 2 * offset,
                    scratch, reinterpret_cast<half*>(out) + offset);
            }
        }
        return true;
    };
    auto dispatch = [&]<int group>(auto* query) {
        if (local.kv_fp4) return launch.template operator()<group, 4>(query);
        return local.k_q ? launch.template operator()<group, 1>(query) : launch.template operator()<group, 0>(query);
    };
    auto run = [&](auto* query) {
        return bytes >= 8 * sizeof(Row) ? dispatch.template operator()<8>(query) : dispatch.template operator()<2>(query);
    };
    return bf16 ? run(static_cast<const __nv_bfloat16*>(q)) : run(static_cast<const float*>(q));
}

}  // namespace basalt::kernels::lastkv
