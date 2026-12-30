#pragma once

#include "basalt/models/qwen4exp/kernels/lastkv.hpp"

namespace basalt::kernels::lastkv {

// Batched QSA using the prompt selector's expired workspace. Each query shares the same
// ascending selection across its sixteen heads. The gated output is FP16, in [row][head][256] order.
bool prompt(const float* weights, int record, const QsaAttnPools& local, const QsaAttnPools& history,
            const int32_t* ids, const int32_t* steps, int cap, int page_size, int rows,
            const void* q, bool bf16, const void* gate, float* workspace, uint64_t bytes, uint16_t* out, void* stream);

}  // namespace basalt::kernels::lastkv
