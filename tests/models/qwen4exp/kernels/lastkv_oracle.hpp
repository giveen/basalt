#pragma once

#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/lastkv.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>

namespace lastkv_oracle {

// Make an NVFP4 row whose inverse Hadamard transform is exactly representable by the oracle's
// int8 / 16 input. Each 32-value block contributes at most 12 + 2 to an unscaled output.
inline void fp4_row(int seed, basalt::kernels::block_q4_0* dst, int8_t* decoded) {
    constexpr int twice_e2m1[] = {0, 1, 2, 3, 4, 6, 8, 12};
    std::minstd_rand rng(unsigned(seed) + 1);
    std::fill_n(decoded, 256, 0);
    for (int b = 0; b < 8; ++b) {
        dst[b] = {};
        const int large = rng() & 1;
        dst[b].d = large ? 0x4038 : 0x3840;  // E4M3 scales 1 and 2
        for (int half = 0; half < 2; ++half) {
            const int i = rng() % 16;
            const int code = half == large ? rng() % 8 : 2 + 2 * (rng() & 1);
            const bool neg = rng() & 1;
            dst[b].qs[i] |= uint8_t((code + (neg ? 8 : 0)) << (half * 4));
            const int v = twice_e2m1[code] / (half == large ? 1 : 2);
            decoded[b * 32 + half * 16 + i] = int8_t(neg ? -v : v);
        }
    }
    for (int step = 1; step < 256; step *= 2)
        for (int i = 0; i < 256; ++i) {
            if (i & step) continue;
            const int x = decoded[i], y = decoded[i + step];
            decoded[i] = int8_t(x + y);
            decoded[i + step] = int8_t(x - y);
        }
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
inline void reference(const basalt::kernels::lastkv::Weights& w, int h, const float* q, const int* ids, const int8_t* data,
                      double* out, int position = pos, int count = width) {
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
    for (int i = 0; i < count; ++i) {
        int id = ids[i];
        bool shared = id >= 1024 && position - id >= 2048;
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

}  // namespace lastkv_oracle
