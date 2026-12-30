// A selected cell crosses the local window boundary. The sink stays local, and both donor heads
// contribute to the same score before a single softmax over all selected tokens.
#include "basalt/models/qwen4exp/kernels/lastkv.hpp"
#include "lastkv_oracle.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <algorithm>
#include <cstring>
#include <random>
#include <vector>
#include <cuda_fp16.h>

using namespace basalt::kernels;

namespace {
static_assert(lastkv::page_slot(255, 4) == 255);
static_assert(lastkv::page_slot(256, 4) == 256);
static_assert(lastkv::page_slot(1279, 4) == 1279);
static_assert(lastkv::page_slot(1280, 4) == 256);
static_assert(lastkv::page_slot(2304, 4) == 256);

template<class T> T* allocate(size_t n) {
    T* ptr = nullptr;
    if (cudaMallocManaged(&ptr, sizeof(T) * n) != cudaSuccess) return nullptr;
    if (cudaMemset(ptr, 0, n * sizeof(T)) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) return nullptr;
    return ptr;
}

size_t words_per_row() {
    auto s = qsa_real_shapes();
    s.n_head = 16;
    return qsa_decode_attn_scratch_floats(qsa_selection_capacity(s), s);
}

bool check(bool int8) {
    auto* w = allocate<lastkv::Weights>(1);
    auto* q = allocate<float>(2 * 16 * 256);
    auto* y = allocate<float>(2 * 16 * 256);
    auto* ids = allocate<int>(6);
    auto* steps = allocate<int>(2 * kStepCount);
    auto* local_table = allocate<int>(769);
    auto* donor_table = allocate<int>(769);
    auto* values = allocate<uint16_t>(3 * 2 * 4 * 256);
    auto* codes = allocate<int8_t>(3 * 2 * 4 * 256);
    auto* scales = allocate<uint16_t>(3 * 2 * 4 * 4);
    if (!w || !q || !y || !ids || !steps || !local_table || !donor_table || !values || !codes || !scales)
        return false;
    constexpr uint16_t one = 0x3c00;
    std::fill_n(scales, 3 * 2 * 4 * 4, one);
    for (int g = 0; g < 2; ++g) {
        w->a[0][g][0] = w->a[1][g][0] = 1;
        w->value[0][g * 256] = 1;
        w->value[256][g * 256] = 2;
        for (int p = 0; p < 3; ++p) {
            int i = (p * 2 + g) * 4 * 256;
            values[i] = one;
            codes[i] = 1;
        }
    }
    local_table[256] = 1;
    local_table[767] = 2;
    donor_table[256] = 2;
    QsaAttnPools local;
    local.page_table = local_table;
    if (int8) {
        local.k_q = local.v_q = codes;
        local.k_scale = local.v_scale = scales;
    } else {
        local.k_pool = local.v_pool = values;
    }
    QsaAttnPools history = local;
    history.page_table = donor_table;
    for (int i = 0; i < 2; ++i) {
        steps[i * kStepCount + kStepPos] = 3071 + i;
        steps[i * kStepCount + kStepWidth] = 3;
        ids[3 * i] = 0;
        ids[3 * i + 1] = 1024;
        ids[3 * i + 2] = 3068;
        for (int h = 0; h < 16; ++h) q[(i * 16 + h) * 256] = 16;
    }
    auto* scratch = allocate<float>(2 * words_per_row());
    auto* single = allocate<float>(16 * 256);
    if (!scratch || !single) return false;
    const auto* weights = reinterpret_cast<const float*>(w);
    lastkv::decode(weights, 0, local, history, ids, steps, 3, 2, q, scratch, y, nullptr);
    bool ok = true;
    for (int i = 0; i < 2; ++i) {
        lastkv::decode(weights, 0, local, history, ids + i * 3, steps + i * kStepCount,
                       3, 1, q + i * 16 * 256, scratch, single, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) return false;
        ok &= std::memcmp(y + i * 16 * 256, single, 16 * 256 * sizeof(float)) == 0;
    }
    cudaFree(single);
    cudaFree(scratch);
    for (int i = 0; i < 2 * 16 * 256; ++i) {
        const float e = std::exp(1.f);
        const float want = i % 256 ? 0.f : i < 16 * 256 ? 1.f : (2 + 3 * e) / (2 + e);
        if (!(std::abs(y[i] - want) < 1e-5f)) {
            std::printf("int8=%d element %d got %g expected %g\n", int8, i, y[i], want);
            ok = false;
            break;
        }
    }
    cudaFree(w); cudaFree(q); cudaFree(y); cudaFree(ids); cudaFree(steps);
    cudaFree(local_table); cudaFree(donor_table); cudaFree(values); cudaFree(codes); cudaFree(scales);
    return ok;
}

using lastkv_oracle::pos;
using lastkv_oracle::width;
using lastkv_oracle::reference;

bool random_check() {
    constexpr int pages = pos / 4 + 1, slots = lastkv::ring / 4;
    constexpr int cells = (pages + slots) * 4, plane = cells * 512;
    // The final compact record comes after the donor ordinal. Never skip it a second time.
    constexpr int index = lastkv::consumers - 1;
    auto* w = allocate<lastkv::Weights>(index + 1);
    auto* q = allocate<float>(16 * 256);
    auto* y = allocate<float>(16 * 256);
    auto* ids = allocate<int>(width);
    auto* step = allocate<int>(kStepCount);
    auto* table = allocate<int>(2 * pages);
    auto* codes = allocate<int8_t>(2 * plane);
    auto* scales = allocate<uint16_t>(plane / 64);
    auto* values = allocate<uint16_t>(2 * plane);
    if (!w || !q || !y || !ids || !step || !table || !codes || !scales || !values) return false;
    std::mt19937 rng(17);
    std::uniform_real_distribution<float> sample(-1, 1);
    std::vector<float> record(sizeof(*w) / sizeof(float));
    for (float& x : record) x = sample(rng) * 0.08f;
    std::memcpy(w + index, record.data(), sizeof(*w));
    for (int i = 0; i < 16 * 256; ++i) q[i] = sample(rng);
    for (int i = 0; i < 2048; ++i) ids[i] = i / 4 * 16 + i % 4;
    for (int i = 2048; i < width; ++i) ids[i] = 8192 + i - 2048;
    step[kStepPos] = pos;
    step[kStepWidth] = width;
    std::vector<int8_t> data((pos + 1) * 1024);
    for (auto& v : data) v = int8_t(int(rng() % 33) - 16);
    std::fill_n(scales, plane / 64, 0x2c00);   // 1/16 in FP16
    for (int i = 0; i < pages; ++i) {
        table[i] = lastkv::page_slot(i, 4);
        table[pages + i] = slots + i;
    }
    for (int id = 0; id <= pos; ++id)
        for (int j = 0; j < 1024; ++j) {
            int v = data[id * 1024 + j];
            for (int bank : {0, pages}) {
                int row = (table[bank + id / 4] * 2 + (j / 256) % 2) * 4 + id % 4;
                int index = (j / 512) * plane + row * 256 + j % 256;
                codes[index] = int8_t(v);
                values[index] = __half_as_ushort(__float2half(v / 16.f));
            }
        }
    double expected[16 * 256];
    for (int h = 0; h < 16; ++h) reference(w[index], h, q + h * 256, ids, data.data(), expected + h * 256);
    auto* scratch = allocate<float>(words_per_row());
    auto* prefix = allocate<int>(width);
    auto* zero = allocate<float>(16 * 256);
    if (!scratch || !prefix || !zero) return false;
    for (int i = 0; i < width; ++i) prefix[i] = i;
    bool ok = true;
    for (bool i8 : {false, true}) {
        QsaAttnPools local;
        local.page_table = table;
        if (i8) {
            local.k_q = codes;
            local.v_q = codes + plane;
            local.k_scale = local.v_scale = scales;
        } else {
            local.k_pool = values;
            local.v_pool = values + plane;
        }
        QsaAttnPools history = local;
        history.page_table = table + pages;
        const auto* weights = reinterpret_cast<const float*>(w);
        lastkv::decode(weights, index, local, history, ids, step, width, 1, q, scratch, y, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) return false;
        double worst = 0, norm = 0, delta = 0;
        for (int j = 0; j < 16 * 256; ++j) {
            if (!std::isfinite(y[j])) return false;
            const double err = expected[j] - y[j];
            worst = std::max(worst, std::abs(err));
            norm += expected[j] * expected[j];
            delta += err * err;
        }
        const double rel = std::sqrt(delta / norm);
        std::printf("LastKV %s vs CPU max abs %.8g rel L2 %.8g\n", i8 ? "INT8" : "FP16", worst, rel);
        ok &= worst < 1e-5 && rel < 1e-5;
        // The local layout can fill 33 chunks. Zero queries give a uniform average,
        // using the full pool for a prefix that has since rotated out of the ring.
        for (int n : {width, 1, 0}) {
            step[kStepPos] = std::max(n - 1, 0);
            step[kStepWidth] = n;
            lastkv::decode(weights, index, history, history, prefix, step, width, 1, zero, scratch, y, nullptr);
            if (cudaDeviceSynchronize() != cudaSuccess) return false;
            for (int j = 0; j < 16 * 256; ++j) {
                const int d = (j / (8 * 256)) * 256 + j % 256;
                double sum = 0;
                for (int i = 0; i < n; ++i) sum += data[i * 1024 + 512 + d];
                ok &= std::abs(y[j] - sum / (16. * std::max(n, 1))) < 1e-5;
            }
        }
        step[kStepPos] = pos;
        step[kStepWidth] = width;
    }
    cudaFree(prefix);
    cudaFree(zero);
    cudaFree(scratch);
    cudaFree(w); cudaFree(q); cudaFree(y); cudaFree(ids); cudaFree(step);
    cudaFree(table); cudaFree(values); cudaFree(codes); cudaFree(scales);
    return ok;
}
bool session_check(bool int8, uint16_t mask, int cells) {
    using namespace basalt::core;
    ModelGeometry g;
    g.n_layers = 40;
    g.n_embd = 2048;
    g.n_head = 16;
    g.hc_lr = 256;
    g.ssm_v_heads = 32;
    g.ssm_conv_channels = 8192;
    g.ssm_value_dim = 4096;
    g.n_expert = 256;
    g.n_expert_used = 8;
    g.n_ff = 512;
    qsa_set_kv_int8(int8);
    const uint64_t full = session_bytes(g, cells, 8, 0, 40);
    g.lastkv_mask = mask;
    const uint64_t bytes = session_bytes(g, cells, 8, 0, 40);
    const uint64_t pinned = qsa_kv_host_bytes();
    SessionState ss;
    void* base = nullptr;
    if (cudaMalloc(&base, bytes) != cudaSuccess) return false;
    const uint64_t used = session_init(g, cells, 8, base, ss);
    if (!used || used > bytes || ss.qsa_alloc != 10) return false;
    bool ok = pinned == qsa_kv_host_bytes();
    int records = 0;
    const int page = std::min(cells / 4 - 1, 1280);
    for (int i = 0; i < 10; ++i) {
        const auto& s = ss.qsa_states[i];
        const bool shared = (mask & (1u << i)) != 0;
        const bool rolling = shared && cells > 5120;
        ok &= s.lastkv_donor == (shared ? ss.qsa_states + 6 : nullptr);
        ok &= s.lastkv_record == (shared ? records++ : -1);
        ok &= !s.host.present() && s.n_slots == (rolling ? 5120 : cells) / 4 && s.idx_pooled_rows >= cells / 4;
        int32_t slot = -1;
        if (cudaMemcpy(&slot, s.page_table + page, 4, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        ok &= slot == (rolling ? 256 : page);
    }
    // A rolling consumer replaces a full pool and adds a 4-byte entry per 4-cell page.
    const uint64_t saved = cells <= 5120 ? 0 : (cells - 5120) * (int8 ? 1056 : 2048) - cells;
    ok &= full == bytes + records * saved;
    std::printf("%s %s %d tokens, %d shared layers: full %llu, LastKV %llu, used %llu, host KV %llu bytes\n",
                ok ? "PASS" : "FAIL", int8 ? "INT8" : "FP16", cells, records,
                (unsigned long long) full, (unsigned long long) bytes,
                (unsigned long long) used, (unsigned long long) (qsa_kv_host_bytes() - pinned));
    session_release(ss);
    delete[] ss.qsa_states;
    cudaFree(base);
    return ok;
}
}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || !n) return 77;
    if (!check(false) || !check(true) || !random_check()) return 1;
    constexpr uint16_t mixed = lastkv::preview_mask & ~((1u << 3) | (1u << 4) | (1u << 7));  // full at 15, 19 and 31
    for (bool int8 : {false, true}) {
        if (!session_check(int8, lastkv::preview_mask, 131072) || !session_check(int8, mixed, 131072)) return 1;
        // All pages still fit, but consumers must already share history after position 3071.
        if (!session_check(int8, mixed, 4096) || !session_check(int8, 1u << 9, 4096)) return 1;
    }
    return 0;
}
