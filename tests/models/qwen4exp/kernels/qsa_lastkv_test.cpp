// A selected cell crosses the local window boundary. The sink stays local, and both donor heads
// contribute to the same score before a single softmax over all selected tokens.
#include "basalt/models/qwen4exp/kernels/lastkv.hpp"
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
    lastkv::attend(reinterpret_cast<float*>(w), 0, local, history, ids, steps, 3, 4, 2, q, false, nullptr, y, nullptr, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) return false;
    bool ok = true;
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

// Scalar reference in double precision. Use the original token positions, including earlier
// writes that have since been overwritten in the consumer's physical pool.
template<int N> double rms(const double (&a)[N]) {
    double sum = 0;
    for (double x : a) sum += x * x;
    return std::sqrt(sum / N + 1e-6);
}

template<int N, int M>
double dot(const double* x, const float (&w)[N][M], int col) {
    double sum = 0;
    for (int j = 0; j < N; ++j) sum += x[j] * w[j][col];
    return sum;
}

constexpr int pos = 8194, width = 2051;
void reference(const lastkv::Weights& w, int h, const float* q, const int* ids, const int8_t* data, double* out) {
    const int g = h / 8;
    double x[192], hidden[128], key[384]{}, proj[512]{};
    for (int j = 0; j < 192; ++j) x[j] = q[j + 64];
    double norm = rms(x);
    for (int j = 0; j < 128; ++j) {
        double a = dot(x, w.q1[h], j) / norm;
        hidden[j] = a / (1 + std::exp(-a)) * dot(x, w.q3[h], j) / norm;
    }
    for (int j = 0; j < 384; ++j)
        for (int i = 0; i < 192; ++i) key[j] += x[i] * w.key[j][g * 192 + i];
    double gain = rms(key);
    for (int k = 0; k < 2; ++k) {
        for (int j = 0; j < 32; ++j) {
            double a = w.a[k][g][j], b = w.b[k][g][j];
            proj[k * 256 + j] = q[j] * a + q[j + 32] * b;
            proj[k * 256 + j + 32] = q[j + 32] * a - q[j] * b;
        }
        for (int j = 0; j < 192; ++j) {
            int d = k * 192 + j;
            proj[k * 256 + 64 + j] = key[d] + gain * std::tanh(dot(hidden, w.q2[h], d));
        }
    }
    double sum = 0, own[256]{}, history[512]{};
    for (int i = 0; i < width; ++i) {
        int id = ids[i];
        bool shared = id >= 1024 && pos - id >= 2048;
        double logit = 0;
        const int8_t* cell = data + id * 1024 + (shared ? 0 : g * 256);
        for (int j = 0; j < (shared ? 512 : 256); ++j) logit += (shared ? proj[j] : q[j]) * cell[j] / 16.;
        double p = std::exp(logit / 16.);
        sum += p;
        for (int j = 0; j < (shared ? 512 : 256); ++j)
            (shared ? history : own)[j] += cell[512 + j] * p / 16.;
    }
    for (double& y : history) y /= sum;
    double scale = rms(history), linear[256];
    for (int j = 0; j < 128; ++j) {
        double a = dot(history, w.o1[h], j) / scale;
        hidden[j] = a / (1 + std::exp(-a)) * dot(x, w.oq[h], j) / norm;
    }
    for (int j = 0; j < 256; ++j) linear[j] = dot(history, w.value, g * 256 + j);
    gain = rms(linear);
    for (int j = 0; j < 256; ++j)
        out[j] = own[j] / sum + linear[j] + gain * std::tanh(dot(hidden, w.o2[h], j));
}

bool random_check() {
    constexpr int pages = pos / 4 + 1, slots = lastkv::ring / 4;
    constexpr int cells = (pages + slots) * 4, plane = cells * 512;
    auto* w = allocate<lastkv::Weights>(1);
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
    std::memcpy(w, record.data(), sizeof(*w));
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
    for (int h = 0; h < 16; ++h) reference(*w, h, q + h * 256, ids, data.data(), expected + h * 256);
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
        lastkv::attend(reinterpret_cast<float*>(w), 0, local, history, ids, step, width, 4, 1, q, false,
                       nullptr, y, nullptr, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) return false;
        double max_error = 0;
        for (int j = 0; j < 16 * 256; ++j) {
            if (!std::isfinite(y[j])) return false;
            max_error = std::max(max_error, std::abs(expected[j] - y[j]));
        }
        std::printf("LastKV %s max abs %.8g\n", i8 ? "INT8" : "FP16", max_error);
        ok &= max_error < 1e-5;
    }
    cudaFree(w); cudaFree(q); cudaFree(y); cudaFree(ids); cudaFree(step);
    cudaFree(table); cudaFree(values); cudaFree(codes); cudaFree(scales);
    return ok;
}
bool session_check(bool int8) {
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
    constexpr int cells = 131072;
    const uint64_t full = session_bytes(g, cells, 8, 0, 40);
    g.lastkv = true;
    const uint64_t bytes = session_bytes(g, cells, 8, 0, 40);
    const uint64_t pinned = qsa_kv_host_bytes();
    SessionState ss;
    void* base = nullptr;
    if (cudaMalloc(&base, bytes) != cudaSuccess) return false;
    const uint64_t used = session_init(g, cells, 8, base, ss);
    if (!used || used > bytes || ss.qsa_alloc != 10) return false;
    bool ok = full > bytes && pinned == qsa_kv_host_bytes();
    for (int i = 0; i < 10; ++i) {
        const auto& s = ss.qsa_states[i];
        const bool donor = i == 6;
        ok &= s.lastkv_donor == (donor ? nullptr : ss.qsa_states + 6);
        ok &= !s.host.present() && s.n_slots == (donor ? cells : 5120) / 4 && s.idx_pooled_rows >= cells / 4;
        int32_t slot = -1;
        if (cudaMemcpy(&slot, s.page_table + 1280, 4, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        ok &= slot == (donor ? 1280 : 256);
    }
    std::printf("%s %s 131072 tokens: full %llu, LastKV %llu, used %llu, host KV %llu bytes\n",
                ok ? "PASS" : "FAIL", int8 ? "INT8" : "FP16", (unsigned long long) full, (unsigned long long) bytes,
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
    return check(false) && check(true) && random_check() && session_check(false) && session_check(true) ? 0 : 1;
}
