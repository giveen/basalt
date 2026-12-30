#include "lastkv_common.cuh"
#include "kernels/cuda/fp4_cvt.cuh"

namespace basalt::kernels::lastkv {
namespace {

__device__ float silu(float x) { return x / (1.f + expf(-x)); }

// One head has 34 * (256 + 2) scratch floats from qsa_decode_attn_scratch_floats(2051).
// A local selection has one accumulator per chunk. Shared selections need three, plus
// space for the donor queries, linear projection and dynamic bottleneck between stages.
constexpr int local_chunk = 64, mixed_chunk = 208;
constexpr int local_parts = (capacity + local_chunk - 1) / local_chunk;
constexpr int mixed_parts = (capacity + mixed_chunk - 1) / mixed_chunk;

struct DecodeHead {
    union {
        float local[local_parts][258];
        struct {
            float donor[512], linear[384], hidden[128];
            float partial[mixed_parts][770];
        } mixed;
    };
};
static_assert(sizeof(DecodeHead) <= 34 * 258 * sizeof(float));

struct Matvec {
    float reduce[8], cols[256];
};

// Eight warps each dot one eighth of the input against the same 32 contiguous columns.
template<int In, int Out>
__device__ float columns(const float* x, const float (&w)[In][Out], int col, Matvec& sm) {
    const int t = threadIdx.x;
    float a = 0;
    #pragma unroll 8
    for (int i = t / 32; i < In; i += 8) a = fmaf(x[i], w[i][col + t % 32], a);
    sm.cols[t] = a;
    __syncthreads();
    if (t < 32) {
        a = sm.cols[t];
        #pragma unroll
        for (int i = 32; i < 256; i += 32) a += sm.cols[i + t];
    }
    __syncthreads();
    return a;
}

template<bool Value>
__device__ void project_in(int row, int tile, Matvec& sm, const Weights* w, const float* q, DecodeHead* scratch) {
    const int t = threadIdx.x, h = row % heads, g = h / 8;
    auto& a = scratch[row].mixed;
    const float* x = q + row * 256 + 64;
    if (tile < 4) {
        float norm = rms<192>(x, sm.reduce);
        float u, v;
        if constexpr (Value) {
            float scale = rms<512>(a.donor, sm.reduce);
            u = columns(a.donor, w->o1[h], tile * 32, sm) / scale;
            v = columns(x, w->oq[h], tile * 32, sm) / norm;
        } else {
            u = columns(x, w->q1[h], tile * 32, sm) / norm;
            v = columns(x, w->q3[h], tile * 32, sm) / norm;
        }
        if (t < 32) a.hidden[tile * 32 + t] = silu(u) * v;
    } else if constexpr (Value) {
        int col = (tile - 4) * 32;
        float y = columns(a.donor, w->value, g * 256 + col, sm);
        if (t < 32) a.linear[col + t] = y;
    } else {
        // The key map is transposed here. Each warp dots contiguous inputs of one output.
        for (int j = (tile - 4) * 32 + t / 32; j < (tile - 3) * 32; j += 8) {
            float sum = 0;
            #pragma unroll
            for (int i = t % 32; i < 192; i += 32) sum = fmaf(x[i], w->key[j][g * 192 + i], sum);
            sum = warp(sum);
            if (t % 32 == 0) a.linear[j] = sum;
        }
    }
}

template<bool Value>
__device__ void project_out(int row, int tile, Matvec& sm, const Weights* w, const float* q, DecodeHead* scratch, float* out) {
    const int t = threadIdx.x, h = row % heads, col = tile * 32;
    auto& a = scratch[row].mixed;
    float gain = rms<Value ? 256 : 384>(a.linear, sm.reduce);
    if constexpr (!Value) {
        if (!col && t < 64) {
            int k = t / 32, r = t % 32;
            float c = w->a[k][h / 8][r], s = w->b[k][h / 8][r];
            float x = q[row * 256 + r], y = q[row * 256 + r + 32];
            a.donor[k * 256 + r] = c * x + s * y;
            a.donor[k * 256 + r + 32] = c * y - s * x;
        }
    }
    float z;
    if constexpr (Value) z = columns(a.hidden, w->o2[h], col, sm);
    else z = columns(a.hidden, w->q2[h], col, sm);
    if (t < 32) {
        int j = col + t;
        float y = a.linear[j] + gain * tanhf(z);
        if constexpr (Value) out[row * 256 + j] += y;
        else a.donor[(j / 192) * 256 + 64 + j % 192] = y;
    }
}

template<bool Value>
__global__ void projection_in(const Weights* w, const float* q, const int* steps, DecodeHead* scratch) {
    if (steps[blockIdx.y * kStepCount + kStepPos] < sink + window) return;
    __shared__ Matvec sm;
    project_in<Value>(blockIdx.y * heads + blockIdx.x % heads, blockIdx.x / heads, sm, w, q, scratch);
}

template<bool Value>
__global__ void projection_out(const Weights* w, const float* q, const int* steps, DecodeHead* scratch, float* out) {
    if (steps[blockIdx.y * kStepCount + kStepPos] < sink + window) return;
    __shared__ Matvec sm;
    project_out<Value>(blockIdx.y * heads + blockIdx.x % heads, blockIdx.x / heads, sm, w, q, scratch, out);
}

struct Chunk {
    float values[8][3][256], reduce[8], p[mixed_chunk];
    int row[mixed_chunk];
};

// Each half warp reads one 18-byte block. Decode both nibbles at their
// own scales. E2M1 * E4M3 products are exactly representable as FP16.
template<int Mode, bool Key>
__device__ __forceinline__ void read8(const QsaAttnPools& p, int row, int lane, float (&v)[8]) {
    if constexpr (Mode == 4) {
        const uint8_t* src = (Key ? p.k_q4 : p.v_q4) + (size_t) row * 8 * sizeof(block_q4_0);
        __half2 scales[4];
        uint32_t codes = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint8_t* block = src + (2 * i + (lane >> 4)) * sizeof(block_q4_0);
            scales[i] = nv4_scale_pair(*reinterpret_cast<const uint16_t*>(block));
            codes |= uint32_t(block[2 + (lane & 15)]) << (8 * i);
        }
        uint32_t pair[4];
        e2m1x8_f16x2(codes, pair);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __half2 decoded = __hmul2(*reinterpret_cast<const __half2*>(&pair[i]), scales[i]);
            uint32_t u = *reinterpret_cast<const uint32_t*>(&decoded);
            if constexpr (Key) {
                // Restore the scalar kernel's lane layout before the FP32 dot.
                const uint32_t other = __shfl_xor_sync(0xffffffffu, u, 16);
                u = __byte_perm(u, other, (lane & 16) ? 0x3276u : 0x5410u);
            }
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&u));
            v[2 * i] = f.x;
            v[2 * i + 1] = f.y;
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = read<Mode, Key>(p, row, lane + j * 32);
    }
}

template<bool History, int Mode>
__device__ void partial(const float* q, const QsaAttnPools& local, const QsaAttnPools& history, const int* ids,
                        int pos, int n, int h, int part, DecodeHead& scratch, Chunk& sm) {
    const int t = threadIdx.x, lane = t % 32, group = t / 32;
    constexpr int width = History ? mixed_chunk : local_chunk;
    constexpr int planes = History ? 3 : 1;
    int begin = part * width;
    if (begin >= n) return;
    int count = min(width, n - begin);
    // Adapters work in the unrotated basis. Match each KV head only after
    // projecting the two donor queries, before the shared softmax.
    float query[planes][8];
    #pragma unroll
    for (int k = 0; k < planes; ++k) {
        const float* x = k == 0 ? q : scratch.mixed.donor + (k - 1) * 256;
        #pragma unroll
        for (int j = 0; j < 8; ++j) query[k][j] = x[lane + j * 32];
        if constexpr (Mode == 4) fwht256_regs(query[k], lane, 1.f / 16);
    }
    float high = -CUDART_INF_F;
    for (int i = group; i < count; i += 8) {
        int id = ids[begin + i];
        bool far = History && id >= sink && id <= pos - window;
        const int r = pool_row(local, history, id, h / 8, far);
        float score = 0;
        float a[8], b[8];
        if (far) {
            read8<Mode, true>(history, r, lane, a);
            read8<Mode, true>(history, r + 4, lane, b);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                score += query[1][j] * a[j];
                score += query[2][j] * b[j];
            }
        } else {
            read8<Mode, true>(local, r, lane, a);
            #pragma unroll
            for (int j = 0; j < 8; ++j) score += query[0][j] * a[j];
        }
        score = warp(score) * (1.f / 16);
        if (!lane) {
            sm.row[i] = far ? ~r : r;
            sm.p[i] = score;
        }
        high = fmaxf(high, score);
    }
    high = reduce<true>(high, sm.reduce);
    float p = t < count ? expf(sm.p[t] - high) : 0.f;
    if (t < count) sm.p[t] = p;
    const float sum = reduce(p, sm.reduce);
    // Each warp consumes a disjoint subset of cells, coalesced across head dimensions.
    float acc[planes][8] = {};
    for (int i = group; i < count; i += 8) {
        int r = sm.row[i];
        float weight = sm.p[i];
        float a[8], b[8];
        if (History && r < 0) {
            read8<Mode, false>(history, ~r, lane, a);
            read8<Mode, false>(history, (~r) + 4, lane, b);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[1][j] += weight * a[j];
                acc[2][j] += weight * b[j];
            }
        } else {
            read8<Mode, false>(local, r, lane, a);
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[0][j] += weight * a[j];
        }
    }
    #pragma unroll
    for (int k = 0; k < planes; ++k)
        #pragma unroll
        for (int j = 0; j < 8; ++j) sm.values[group][k][lane + j * 32] = acc[k][j];
    __syncthreads();
    float* dst = History ? scratch.mixed.partial[part] : scratch.local[part];
    if (!t) {
        dst[planes * 256] = high;
        dst[planes * 256 + 1] = sum;
    }
    #pragma unroll
    for (int k = 0; k < planes; ++k) {
        float total = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) total += sm.values[j][k][t];
        // Values kept their pair layout through both reductions. Swap bits
        // 4 (warp half) and 5 (nibble) only at the final scatter.
        const int d = Mode == 4 ? (t & ~48) | ((t & 16) << 1) | ((t & 32) >> 1) : t;
        dst[k * 256 + d] = total;
    }
}

template<int Mode>
__global__ void split(const float* q, QsaAttnPools local, QsaAttnPools history, const int* ids, const int* steps,
                      int cap, DecodeHead* scratch) {
    const int h = blockIdx.x % heads, part = blockIdx.x / heads, token = blockIdx.y;
    int row = token * heads + h;
    const int* step = steps + token * kStepCount;
    int pos = step[kStepPos], n = step[kStepWidth];
    __shared__ Chunk sm;
    if (pos >= sink + window)
        partial<true, Mode>(q + row * 256, local, history, ids + token * cap, pos, n, h, part, scratch[row], sm);
    else
        partial<false, Mode>(q + row * 256, local, history, ids + token * cap, pos, n, h, part, scratch[row], sm);
}

template<bool History, bool Fp4>
__device__ void merge_parts(DecodeHead& scratch, int n, float* out) {
    constexpr int width = History ? mixed_chunk : local_chunk;
    constexpr int planes = History ? 3 : 1;
    const int t = threadIdx.x, count = (n + width - 1) / width;
    __shared__ float weights[local_parts];
    if (t < 32) {
        float high = -CUDART_INF_F;
        for (int j = t; j < count; j += 32) {
            const float* p = History ? scratch.mixed.partial[j] : scratch.local[j];
            high = fmaxf(high, p[planes * 256]);
        }
        high = warp<true>(high);
        float sum = 0;
        for (int j = t; j < count; j += 32) {
            const float* p = History ? scratch.mixed.partial[j] : scratch.local[j];
            weights[j] = expf(p[planes * 256] - high);
            sum += weights[j] * p[planes * 256 + 1];
        }
        sum = warp(sum);
        for (int j = t; j < count; j += 32) weights[j] /= sum;
    }
    __syncthreads();
    float y[planes] = {};
    for (int j = 0; j < count; ++j) {
        const float* p = History ? scratch.mixed.partial[j] : scratch.local[j];
        #pragma unroll
        for (int k = 0; k < planes; ++k) y[k] += weights[j] * p[k * 256 + t];
    }
    if constexpr (Fp4) {
        // Undo the value rotation once per output head, before the nonlinear
        // donor adapter. Each warp owns one full 256-element vector.
        __shared__ float mix[planes][256];
        #pragma unroll
        for (int k = 0; k < planes; ++k) mix[k][t] = y[k];
        __syncthreads();
        const int k = t / 32, lane = t % 32;
        if (k < planes) {
            float v[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = mix[k][lane + 32 * j];
            fwht256_regs(v, lane, 1.f / 16);
            float* dst = k == 0 ? out : scratch.mixed.donor + (k - 1) * 256;
            #pragma unroll
            for (int j = 0; j < 8; ++j) dst[lane + j * 32] = v[j];
        }
    } else {
        out[t] = y[0];
        if constexpr (History) {
            scratch.mixed.donor[t] = y[1];
            scratch.mixed.donor[256 + t] = y[2];
        }
    }
}

template<bool Fp4>
__global__ void merge(DecodeHead* scratch, const int* steps, float* out) {
    int row = blockIdx.x, token = row / heads;
    const int* step = steps + token * kStepCount;
    if (step[kStepPos] >= sink + window) merge_parts<true, Fp4>(scratch[row], step[kStepWidth], out + row * 256);
    else merge_parts<false, Fp4>(scratch[row], step[kStepWidth], out + row * 256);
}

}  // namespace

void decode(const float* weights, int record, const QsaAttnPools& local, const QsaAttnPools& history,
            const int32_t* ids, const int32_t* steps, int cap, int rows, const float* q,
            float* scratch, float* out, void* stream) {
    const auto* w = reinterpret_cast<const Weights*>(weights) + record;
    auto* buffers = reinterpret_cast<DecodeHead*>(scratch);
    auto cs = static_cast<cudaStream_t>(stream);
    projection_in<false><<<dim3(heads * 16, rows), 256, 0, cs>>>(w, q, steps, buffers);
    projection_out<false><<<dim3(heads * 12, rows), 256, 0, cs>>>(w, q, steps, buffers, out);
    dim3 grid(heads * local_parts, rows);
    if (local.kv_fp4) {
        split<4><<<grid, 256, 0, cs>>>(q, local, history, ids, steps, cap, buffers);
        merge<true><<<heads * rows, 256, 0, cs>>>(buffers, steps, out);
    } else {
        if (local.k_q) split<1><<<grid, 256, 0, cs>>>(q, local, history, ids, steps, cap, buffers);
        else split<0><<<grid, 256, 0, cs>>>(q, local, history, ids, steps, cap, buffers);
        merge<false><<<heads * rows, 256, 0, cs>>>(buffers, steps, out);
    }
    projection_in<true><<<dim3(heads * 12, rows), 256, 0, cs>>>(w, q, steps, buffers);
    projection_out<true><<<dim3(heads * 8, rows), 256, 0, cs>>>(w, q, steps, buffers, out);
}

}  // namespace basalt::kernels::lastkv
