#pragma once

#include "basalt/models/qwen4exp/kernels/lastkv.hpp"

#include <cmath>
#include <cstdint>

namespace lastkv_oracle {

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
