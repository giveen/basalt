// Check gated LastKV against the double precision oracle over unrecycled token IDs.
// Tile sizes and query precisions must agree, as must the exactly equivalent FP16 and INT8 pages.
#include "basalt/models/qwen4exp/kernels/lastkv_prompt.hpp"
#include "lastkv_oracle.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::kernels;

namespace {

struct Buffers {
    std::vector<void*> ptrs;
    template<class T> T* alloc(size_t n) {
        T* p = nullptr;
        if (cudaMallocManaged(&p, n * sizeof(T)) != cudaSuccess) return nullptr;
        ptrs.push_back(p);
        return p;
    }
    ~Buffers() {
        for (auto* p : ptrs) cudaFree(p);
    }
};

bool check(int start, int index, bool fp4) {
    constexpr int dim = 16 * 256, cap = 2051;
    constexpr int rows = 11;   // one full projection tile and a tail
    constexpr size_t bytes = rows * dim * 3 * sizeof(float);
    constexpr int slots = lastkv::ring / 4;
    const int pages = (start + rows + 3) / 4, plane = (pages + slots) * 4 * 512;
    Buffers b;
    auto* w = b.alloc<lastkv::Weights>(index + 1);
    auto* q = b.alloc<float>(rows * dim);
    auto* g = b.alloc<float>(rows * dim * 2);
    auto* qb = b.alloc<__nv_bfloat16>(rows * dim);
    auto* gb = b.alloc<__nv_bfloat16>(rows * dim * 2);
    std::vector<uint16_t> baseline;
    auto* out = b.alloc<uint16_t>(rows * dim);
    auto* ids = b.alloc<int>(rows * cap);
    auto* steps = b.alloc<int>(rows * kStepCount);
    auto* table = b.alloc<int>(2 * pages);
    auto* codes = b.alloc<int8_t>(2 * plane);
    auto* scales = b.alloc<uint16_t>(plane / 64);
    auto* values = b.alloc<uint16_t>(2 * plane);
    auto* packed = fp4 ? b.alloc<block_q4_0>(2 * plane / QK4_0) : nullptr;
    auto* scratch = b.alloc<float>(bytes / sizeof(float));
    if (!w || !q || !g || !qb || !gb || !out || !ids || !steps || !table || !codes || !scales ||
        !values || (fp4 && !packed) || !scratch) return false;
    std::mt19937 rng(310);
    std::uniform_real_distribution<float> sample(-1.f, 1.f);
    std::vector<float> record(sizeof(*w) / 4);
    for (auto& x : record) x = sample(rng) * 0.08f;
    std::memset(w, 0, index * sizeof(*w));
    std::memcpy(w + index, record.data(), sizeof(*w));
    const float* weights = reinterpret_cast<float*>(w);
    for (int i = 0; i < rows * dim; ++i) q[i] = float(qb[i] = __float2bfloat16(sample(rng)));
    for (int i = 0; i < rows * dim * 2; ++i) g[i] = float(gb[i] = __float2bfloat16(sample(rng)));
    for (int i = 0; i < pages; ++i) {
        table[i] = lastkv::page_slot(i, 4);
        table[pages + i] = slots + i;
    }
    std::fill_n(scales, plane / 64, 0x2c00);   // 1/16 in FP16
    std::vector<int8_t> data((start + rows) * 1024);
    if (!fp4) for (auto& v : data) v = int8_t(int(rng() % 33) - 16);
    for (int id = 0; id < start + rows; ++id) {
        for (int part = 0; part < 4; ++part) {
            int8_t* ref = data.data() + id * 1024 + part * 256;
            block_q4_0 blocks[8];
            if (fp4) lastkv_oracle::fp4_row(id * 4 + part, blocks, ref);
            for (int bank : {0, pages}) {
                int row = (table[bank + id / 4] * 2 + part % 2) * 4 + id % 4;
                int offset = (part / 2) * plane + row * 256;
                if (fp4) std::copy_n(blocks, 8, packed + offset / QK4_0);
                else for (int d = 0; d < 256; ++d) {
                    codes[offset + d] = ref[d];
                    values[offset + d] = __half_as_ushort(__float2half(ref[d] / 16.f));
                }
            }
        }
    }

    std::vector<double> expected(rows * dim);
    for (int r = 0; r < rows; ++r) {
        int pos = start + r, n = 2048 + (pos + 1) % 4;
        auto* selected = ids + r * cap;
        for (int i = 0; i < 2048; ++i) selected[i] = i / 4 * (start < 4096 ? 4 : 16) + i % 4;
        for (int i = 2048; i < n; ++i) selected[i] = pos + 1 - (n - i);
        if (start == 8192 && r >= 6) {
            // Donor only, recent only, sink only, and a page split by the window.
            int first = 0;
            if (r == 6) { first = lastkv::sink; n = lastkv::window; }
            if (r == 7) { first = pos - lastkv::window + 1; n = lastkv::window; }
            if (r == 8) n = lastkv::sink;
            if (r >= 9) { first = (pos - lastkv::window) / 4 * 4; n = 4; }
            for (int i = 0; i < n; ++i) selected[i] = first + i;
        }
        steps[r * kStepCount + kStepPos] = pos;
        steps[r * kStepCount + kStepWidth] = n;
        for (int h = 0; h < 16; ++h) {
            const int base = r * dim + h * 256;
            double* y = expected.data() + base;
            lastkv_oracle::reference(w[index], h, q + base, selected, data.data(), y, pos, n);
            for (int d = 0; d < 256; ++d) y[d] /= (1 + std::exp(-double(g[2 * base + 256 + d])));
        }
    }
    for (bool i8 : {false, true}) {
        QsaAttnPools local;
        local.page_table = table;
        if (fp4) {
            if (i8) continue;
            local.kv_fp4 = true;
            local.k_q4 = reinterpret_cast<uint8_t*>(packed);
            local.v_q4 = reinterpret_cast<uint8_t*>(packed + plane / QK4_0);
        } else if (i8) {
            local.k_q = codes;
            local.v_q = codes + plane;
            local.k_scale = local.v_scale = scales;
        } else {
            local.k_pool = values;
            local.v_pool = values + plane;
        }
        QsaAttnPools history = local;
        history.page_table = table + pages;
        for (bool bf : {false, true}) {
            const void* query = bf ? static_cast<void*>(qb) : q;
            const void* gate = bf ? static_cast<void*>(gb) : g;
            for (size_t size : {bytes, bytes / 2, size_t(24576), size_t(8192)}) {
                std::fill_n(out, rows * dim, 0xffff);
                if (!lastkv::prompt(weights, index, local, history, ids, steps, cap, 4, rows,
                                    query, bf, gate, scratch, size, out, nullptr) ||
                    cudaDeviceSynchronize() != cudaSuccess) return false;
                if (baseline.empty()) baseline.assign(out, out + rows * dim);
                double err = 0, peak = 0;
                int diff = 0;
                for (int j = 0; j < rows * dim; ++j) {
                    const float v = __half2float(__ushort_as_half(out[j]));
                    if (!std::isfinite(v)) return false;
                    err = std::max(err, std::abs(v - expected[j]));
                    peak = std::max(peak, std::abs(expected[j]));
                    diff += out[j] != baseline[j];
                }
                std::printf("LastKV pos=%d kv=%s bf=%d scratch=%zu CPU max abs %.8g rel %.8g CUDA mismatches %d\n",
                            start, fp4 ? "nvfp4" : i8 ? "int8" : "fp16", bf, size, err, err / peak, diff);
                if (diff || err > 0.0006 * peak) return false;
            }
        }
    }
    return true;
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || !n) return 77;
    // The donor has no record, but its ordinal is a valid compact record index.
    for (bool fp4 : {false, true})
        if (!check(3070, 0, fp4) || !check(8192, lastkv::donor, fp4)) return 1;
    return 0;
}
