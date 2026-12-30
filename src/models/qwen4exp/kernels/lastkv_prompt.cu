#include "basalt/models/qwen4exp/kernels/lastkv_prompt.hpp"
#include "lastkv_common.cuh"

#include <cuda_bf16.h>
#include <algorithm>

namespace basalt::kernels::lastkv {
namespace {

constexpr int batch = 4;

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
    float key[384][9];   // input-major key map transposed in strips, padded across shared-memory banks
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
    for (int i = 0; i < 192; i += 8) {
        __syncthreads();
#pragma unroll
        for (int j = t; j < 384 * 2; j += 256) {
            const int col = j / 2, k = (j & 1) * 4;
            const float4 z = *reinterpret_cast<const float4*>(&w.key[col][g * 192 + i + k]);
            s.key[col][k] = z.x;
            s.key[col][k + 1] = z.y;
            s.key[col][k + 2] = z.z;
            s.key[col][k + 3] = z.w;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 8; ++k) {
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

struct Group {
    int row[capacity];
    float prob[2][capacity], sum[8];
};

// A pair of heads shares the page walk and the cache reads. Each warp keeps
// both queries resident while it traverses its strided portion of the selection.
template<bool Int8, class Q>
__device__ void mix_rows(const QsaAttnPools& local, const QsaAttnPools& history, const int* ids,
                         int pos, int n, int g, const Q* q, int stride, Row* scratch, Group& s) {
    const int t = threadIdx.x, lane = t & 31;
    float query[2][8], projected[2][16];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int k = 0; k < 8; ++k) query[h][k] = float(q[h * 256 + lane + k * 32]);
#pragma unroll
        for (int k = 0; k < 16; ++k) projected[h][k] = scratch[h * stride].donor[lane + k * 32];
    }
    float mx[2] = {-CUDART_INF_F, -CUDART_INF_F};
    for (int i = t / 32; i < n; i += 8) {
        const int cell = ids[i];
        const bool far = cell >= sink && cell <= pos - window;
        const int row = pool_row(local, history, cell, g, far);
        float score[2]{};
        if (far) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float a = read<Int8, true>(history, row, lane + k * 32);
                const float b = read<Int8, true>(history, row + 4, lane + k * 32);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    score[h] = fmaf(projected[h][k], a, score[h]);
                    score[h] = fmaf(projected[h][k + 8], b, score[h]);
                }
            }
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float a = read<Int8, true>(local, row, lane + k * 32);
#pragma unroll
                for (int h = 0; h < 2; ++h) score[h] = fmaf(query[h][k], a, score[h]);
            }
        }
        if (!lane) s.row[i] = far ? ~row : row;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float x = warp(score[h]) * (1.f / 16);
            if (!lane) s.prob[h][i] = x;
            mx[h] = fmaxf(mx[h], x);
        }
    }
    float inv[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const float high = reduce<true>(mx[h], s.sum);
        float total = 0;
        for (int i = t; i < n; i += 256) {
            float x = expf(s.prob[h][i] - high);
            s.prob[h][i] = x;
            total += x;
        }
        inv[h] = 1.f / reduce<false>(total, s.sum);
    }
    float own[2]{}, a[2]{}, b[2]{};
#pragma unroll 8
    for (int i = 0; i < n; ++i) {
        int row = s.row[i];
        if (row >= 0) {
            const float v = read<Int8, false>(local, row, t);
#pragma unroll
            for (int h = 0; h < 2; ++h) own[h] = fmaf(s.prob[h][i], v, own[h]);
        } else {
            const float v = read<Int8, false>(history, ~row, t);
            const float u = read<Int8, false>(history, (~row) + 4, t);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                a[h] = fmaf(s.prob[h][i], v, a[h]);
                b[h] = fmaf(s.prob[h][i], u, b[h]);
            }
        }
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        scratch[h * stride].own[t] = own[h] * inv[h];
        scratch[h * stride].donor[t] = a[h] * inv[h];
        scratch[h * stride].donor[t + 256] = b[h] * inv[h];
    }
}

template<bool Int8, class Q>
__global__ void mix_kernel(QsaAttnPools local, QsaAttnPools history, const int* ids, const int* steps,
                           int cap, int head0, int rows, const Q* q, Row* scratch) {
    __shared__ Group s;
    const int token = blockIdx.x, h = head0 + blockIdx.y * 2;
    const int* step = steps + token * kStepCount;
    mix_rows<Int8>(local, history, ids + token * cap, step[kStepPos], step[kStepWidth], h / 8,
                   q + (token * 16 + h) * 256, rows, scratch + blockIdx.y * 2 * rows + token, s);
}

struct Output {
    float x[batch][192], history[batch][512], hidden[batch][128], linear[batch][256], sum[8];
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
#pragma unroll
    for (int r = 0; r < batch; ++r) s.linear[r][t] = value[r];
    __syncthreads();
    float delta[batch]{};
    project(s.hidden, w.o2[h], t, delta);
#pragma unroll
    for (int r = 0; r < batch; ++r) {
        const float gain = rms<256>(s.linear[r], s.sum);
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

bool prompt(const float* weights, int ordinal, const QsaAttnPools& local, const QsaAttnPools& history,
            const int32_t* ids, const int32_t* steps, int cap, int page_size, int rows,
            const void* q, bool bf16, const void* gate, float* workspace, uint64_t bytes, uint16_t* out, void* stream) {
    if (bytes < 2 * sizeof(Row) || page_size != 4 || cap <= 0 || cap > capacity || rows <= 0 || !workspace || !weights ||
        ordinal == donor || ordinal < 0 || ordinal > consumers) return false;
    const auto* w = reinterpret_cast<const Weights*>(weights) + (ordinal < donor ? ordinal : ordinal - 1);
    auto* scratch = reinterpret_cast<Row*>(workspace);
    auto cs = (cudaStream_t) stream;
    // In tiny workspaces, divide heads into pairs. In larger workspaces, tile whole tokens.
    const int head_tile = (int) std::min<uint64_t>(heads / 2, bytes / (2 * sizeof(Row))) * 2;
    const int tile = (int) std::min<uint64_t>(rows, bytes / (head_tile * sizeof(Row)));
    auto launch = [&](auto* query) {
        using Ptr = decltype(query);
        for (int begin = 0; begin < rows; begin += tile) {
            const int count = std::min(tile, rows - begin);
            const int offset = begin * heads * 256;
            for (int h = 0; h < heads; h += head_tile) {
                const int n = std::min(head_tile, heads - h);
                const dim3 proj((count + batch - 1) / batch, n), mix(count, n / 2);
                query_kernel<<<proj, 256, 0, cs>>>(w, h, count, query + offset, scratch);
                if (local.k_q)
                    mix_kernel<true><<<mix, 256, 0, cs>>>(local, history, ids + begin * cap,
                        steps + begin * kStepCount, cap, h, count, query + offset, scratch);
                else
                    mix_kernel<false><<<mix, 256, 0, cs>>>(local, history, ids + begin * cap,
                        steps + begin * kStepCount, cap, h, count, query + offset, scratch);
                output_kernel<<<proj, 256, 0, cs>>>(w, h, count, query + offset, static_cast<Ptr>(gate) + 2 * offset,
                    scratch, reinterpret_cast<half*>(out) + offset);
            }
        }
    };
    if (bf16) launch(static_cast<const __nv_bfloat16*>(q));
    else launch(static_cast<const float*>(q));
    return true;
}

}  // namespace basalt::kernels::lastkv
