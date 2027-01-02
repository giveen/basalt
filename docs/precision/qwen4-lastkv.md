# LastKV Preview precision

See the [evaluation and parity investigation](qwen4-lastkv-evaluation.md) for the deployment recommendation and GPU measurements.

The [Preview pack](../model-file/qwen4-35b-a3b.md#experimental-lastkv-preview) changes how indexed attention
uses history. A short prompt can exercise only the local cache. For a comparison, include queries at and
beyond position 3,072 and continue past the first page reuse at 5,120.

## Two reference distributions

The [quality suite](quality-suite.md) fixes the token stream. In these tests ordinary Qwen4-35B-A3B BF16
wrote the assistant turns. Perplexity measures how well each model predicts those turns. A lower score
can reflect a closer match to the writer's wording. These tests do not measure task accuracy.

The long slice comprises conversations 410 through 416, with 4,011 assistant targets. All rows from
Basalt use full-vocabulary log probabilities. The standard Qwen4 BF16 reference stores up to 256 tokens
plus a residual bucket. Both runs use the same Preview NVFP4 pack with INT8 KV and all experts on the GPU.
The ordinary-attention control keeps ten independent histories and bypasses the trained maps.

| Compared with ordinary Qwen4 BF16 | Mean KL (nats) | Top-1 agreement | PPL ratio |
| --- | ---: | ---: | ---: |
| Preview with independent histories | 0.0833 ± 0.0042 | 92.07 ± 0.51% | 1.079 ± 0.009 |
| Preview with shared history | 0.3916 ± 0.0271 | 83.89 ± 0.58% | 1.497 ± 0.044 |

To isolate the history policy, the second test uses the [Preview weights](https://huggingface.co/ZefanCai/LastKV-Qwen4-Preview/tree/d48c500c8eb7e7bc4a8b2279c2d87c054223d569)
in BF16 with the Transformers 5.27.1 text model. It runs the HF indexer, then either ordinary masked
attention or the [released LastKV operator](https://github.com/Zefan-Cai/LastKV/blob/16481546c8b85acbe2e6f663ad0b69990330e0e4/lastkv/integrations/vllm/qwen4_overlay/models/qwen4_exp/nvidia/ops/qsa_lastkv.py).
Both retain all physical pages and process 2,048 tokens per chunk. This independent integration uses a
32-token Triton tile and applies the HF output gate once.

| Full-vocabulary comparison | Mean KL (nats) | Top-1 agreement | PPL ratio |
| --- | ---: | ---: | ---: |
| BF16 independent histories → BF16 LastKV | 0.3320 ± 0.0614 | 87.46 ± 1.90% | 1.416 ± 0.104 |
| BF16 independent histories → Basalt independent histories | 0.0421 ± 0.0066 | 95.03 ± 0.14% | 1.034 ± 0.005 |
| BF16 LastKV → Basalt LastKV | 0.0563 ± 0.0079 | 92.99 ± 0.41% | 1.003 ± 0.025 |

The second table covers 1,611 assistant targets from conversations 410, 412 and 416. Each arrow points
from the reference to the tested distribution. KL values across comparisons cannot be added or subtracted
to assign the loss to individual stages. The uncertainty is one conversation-bootstrap standard error
from 2,000 resamples. Three conversations give a limited estimate of variation.

## Long-context benchmark comparison

The [upstream BF16 results](https://github.com/Zefan-Cai/LastKV/blob/0c97e40/benchmarks/results/roadmap_2026/llm_perf_bench_qwen4_h100.json)
report a global top-20 KL of 0.005494 on 4,759 of 6,429 scored tokens. The run set
`long_context_top_k` to zero. All 1,501 long-context tokens were excluded from that KL.
The long-context category still reports target-token divergence (K3), perplexity and partial top-1 coverage.

| BF16 comparison | Targets | Mean K3 | Top-1 agreement | Top-1 targets | PPL ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Upstream perfbench lite, long context | 1,501 | 0.1865 | 89.83% | 1,288 | 1.202 |
| Preview HF, conversation 410 | 411 | 0.1123 | 93.19% | 411 | 1.148 |
| Preview HF, conversation 412 | 600 | 0.2478 | 85.50% | 600 | 1.442 |
| Preview HF, conversation 416 | 600 | 0.3639 | 85.50% | 600 | 1.605 |
| Preview HF, pooled | 1,611 | 0.2565 | 87.46% | 1,611 | 1.416 |

The HF rows reuse the archived `HF-ordinary -> HF-LastKV` arrays in
`lastkv-a6ad94db4/metrics.npz`. For each target, subtract the shared negative log probability
from the independent negative log probability to get `d = log Q - log P`. Following
[perfbench](https://github.com/ninehills/llm-perf-bench/blob/9b4009076d2d2132a35dde22d6c74a8bcc49852b/internal/kl/math.go),
average `expm1(d) - d` over tokens, using `d*d/2` for `abs(d) < 1e-7`. The PPL ratio is
`exp(-mean(d))`. Pool the targets before averaging.

The archived targets came from stock Qwen4, while the HF reference uses Preview with independent
histories. K3 on these fixed targets can differ from the full-vocabulary KL of 0.3320. The 2.37-point
top-1 gap compares different prompts and token coverage across two sets of three conversations.
It cannot establish cross-runtime parity or identify an implementation error.

## Hybrid LastKV

The [hybrid pack](../model-file/qwen4-35b-a3b.md#hybrid-lastkv) gives three consumers their own full
history again. We tried individual layers and several combinations on conversations 410, 412 and 416
(1,611 targets), keeping layer 27 as the donor throughout. Keeping layers 15, 19 and 31 gave mean KL
0.1575 and 90.38% agreement. Substituting layer 35 for 31 gave similar KL (0.1572) and lower agreement
(89.63%). Keeping all four gave 0.1322 and 91.00%, at the cost of one more full history. The six-consumer
choice retains two thirds of Preview's net cache savings.

The other four conversations (411, 413, 414 and 415) contributed 2,400 assistant targets. These results
use the same ordinary BF16 reference, NVFP4 weights and INT8 KV as the first comparison. Basalt scored
the full vocabulary with `--reproducible`, 2,048-token prefill chunks and all 10,240 expert slots on one GPU.
Error bars give one standard error over 2,000 conversation bootstrap samples.

| Four conversations held out of layer selection | Mean KL (nats) | Top-1 agreement | PPL ratio |
| --- | ---: | ---: | ---: |
| Independent histories | 0.0911 ± 0.0027 | 91.29 ± 0.46% | 1.087 ± 0.009 |
| Preview, nine consumers | 0.4112 ± 0.0288 | 83.54 ± 0.29% | 1.519 ± 0.053 |
| Hybrid, six consumers | 0.2049 ± 0.0129 | 88.08 ± 0.45% | 1.220 ± 0.020 |

Hybrid improved KL on all four. Against Preview the paired change was −0.2063 ± 0.0182 nats
and +4.54 ± 0.25 percentage points of agreement. Independent histories still gave the closest match.
All seven long examples are news summarization prompts, so this gives limited evidence for other tasks.

### Full quality suite

All 417 conversations contributed 205,459 assistant targets. This comparison used the quality suite's
top-256 output on both packs. It assigns the smallest listed log probability to reference IDs missing
from the test row. One target outside the reference top K was excluded from perplexity on both runs.
For the seven long conversations, this scoring gave mean KL of 0.3902 for Preview and 0.1857 for hybrid.
Using all Basalt logits on the same seven gave 0.3916 and 0.1859 respectively.

| All conversations vs ordinary BF16 | Mean KL (nats) | Top-1 agreement | PPL ratio |
| --- | ---: | ---: | ---: |
| Preview | 0.09608 ± 0.00485 | 92.323 ± 0.281% | 1.0793 ± 0.0046 |
| Hybrid | 0.09212 ± 0.00430 | 92.417 ± 0.273% | 1.0746 ± 0.0037 |

The paired changes were −0.00396 ± 0.00162 nats and +0.094 ± 0.048 percentage points. Hybrid PPL
divided by Preview PPL was 0.9956 ± 0.0018. The 410 short conversations account for 98% of assistant
targets and never read shared history. Their paired changes of +0.00003 ± 0.00015 nats and
−0.006 ± 0.027 percentage points were within the bootstrap error.

## NVFP4 cache and expert calibration

The [hybrid conversion](../model-file/qwen4-35b-a3b.md#hybrid-lastkv) supports two independent
choices. `--kv nvfp4` stores rotated keys and values in the smaller format. `--expert-stats` uses
calibration data when rounding the routed experts from BF16 to NVFP4. Both packs use the same
dense tensors, tokenizer, output head and LastKV maps. Only the experts and metadata differ.

For the calibrated pack, 120 SmolTalk, 80 non-English Aya and 60 SC2 examples supplied 165,677
tokens. This is one tenth of the default conversation counts in `qwen4_expert_stats.py`.
The BF16 Preview backbone streamed one layer of experts at a time and used the six-consumer
history policy. Statistics came from the selected experts, excluding padding. The converter
used its existing GPTQ rule with per-expert down-projection second moments. Of 10,240 experts,
29 had no visits and used the layer prior. No 64-token span occurred in both calibration and
evaluation. Neither the quality reference nor its prompts supplied calibration data.

### Long prompts with RAM experts

An 8 GiB RTX 5060 Ti held 1,024 experts on the GPU and the remaining 9,216 in system RAM.
These are the same seven long conversations and ordinary BF16 reference as above. The table
uses all 4,011 targets and full-vocabulary Basalt scores. Each uncertainty is one standard
error over 2,000 conversation bootstrap samples. Changing placement can affect rounding, so
compare rows within this table.

| History | Expert rounding | KV | Mean KL (nats) | Top-1 agreement | PPL ratio |
| --- | --- | --- | ---: | ---: | ---: |
| Preview | Uncalibrated | NVFP4 | 0.4186 ± 0.0282 | 83.25 ± 0.60% | 1.535 ± 0.051 |
| Hybrid | Uncalibrated | INT8 | 0.1877 ± 0.0154 | 89.28 ± 0.60% | 1.205 ± 0.025 |
| Hybrid | Uncalibrated | NVFP4 | 0.1990 ± 0.0131 | 88.41 ± 0.49% | 1.224 ± 0.021 |
| Hybrid | Calibrated | INT8 | 0.1877 ± 0.0132 | 89.25 ± 0.64% | 1.198 ± 0.022 |
| Hybrid | Calibrated | NVFP4 | 0.1910 ± 0.0150 | 88.96 ± 0.61% | 1.202 ± 0.022 |

For hybrid with NVFP4 KV, calibration changed KL by −0.00794 ± 0.00335 nats, agreement by
+0.55 ± 0.31 percentage points and PPL by a factor of 0.9825 ± 0.0064. On the four conversations
held out of layer selection, the paired KL change was −0.00631 ± 0.00485 nats. With the same
calibrated experts, switching from INT8 to NVFP4 KV changed KL by +0.00339 ± 0.00376 nats and
agreement by −0.30 ± 0.21 percentage points. These few prompts leave substantial uncertainty.

### Full suite with GPU experts

The full suite used an RTX 5090 with all experts on the GPU and reused the INT8 hybrid
control above. Each run used 32,768 context, 2,048-token prefill chunks, no speculation and
the same top-256 scoring method. All 205,459 assistant targets contribute to KL and agreement.
One target outside the reference top K is excluded from PPL. Basalt scores for missing reference
IDs are bounded by the smallest listed log probability, so these KL values are approximate.

| Hybrid expert rounding | KV | Mean KL (nats) | Top-1 agreement | PPL ratio |
| --- | --- | ---: | ---: | ---: |
| Uncalibrated | INT8 | 0.09212 ± 0.00430 | 92.417 ± 0.273% | 1.0746 ± 0.0037 |
| Uncalibrated | NVFP4 | 0.09634 ± 0.00448 | 92.202 ± 0.282% | 1.0788 ± 0.0039 |
| Calibrated | INT8 | 0.08935 ± 0.00429 | 92.595 ± 0.273% | 1.0697 ± 0.0036 |
| Calibrated | NVFP4 | 0.09379 ± 0.00448 | 92.364 ± 0.280% | 1.0748 ± 0.0039 |

Calibration improved KL with both caches. With INT8 KV the paired change was −0.00277 ± 0.00058
nats and +0.178 ± 0.051 percentage points of agreement. With NVFP4 KV it was −0.00254 ± 0.00060
nats and +0.162 ± 0.048 points. The improvement was concentrated in the short conversations.
On the seven long examples alone the corresponding KL changes were +0.00078 ± 0.00388 and
+0.00203 ± 0.00470 nats. The long-prompt gain from calibration on the smaller card did not
repeat with all experts on the GPU.

For the closest match on this suite, use the calibrated pack with INT8 KV. On that pack,
NVFP4 KV increased KL by 0.00444 ± 0.00039 nats, reduced agreement by 0.231 ± 0.039
percentage points and multiplied PPL by 1.00477 ± 0.00059. It saves 254 MiB per session
at 131,072 tokens. The six adapters occupy the same 90.4 MiB with either cache.

## Transferring the adapters to standard Qwen4

Keep the maps with the checkpoint they were trained on. In a transfer test, the six hybrid maps
were added to the [standard NVFP4 pack](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt/tree/e986e975935d96b01f491dd9f9bf4ca9dce112d5).
All 19 original sections other than metadata retained their SHA-256 digests, including the
tokenizer, FP8 hyper-connections, calibrated experts and output head. The test used the same
token IDs, engine and 10,240 GPU expert slots for each row. Only the adapter section and
metadata changed within each pair.

The seven long conversations above supplied 4,011 assistant targets. Each row compares
full-vocabulary Basalt scores to the ordinary BF16 reference. Errors are one conversation
bootstrap standard error from 2,000 resamples.

| History on standard weights | KV | Mean KL (nats) | Top-1 agreement | PPL ratio |
| --- | --- | ---: | ---: | ---: |
| Independent | INT8 | 0.0559 ± 0.0031 | 94.34 ± 0.24% | 1.037 ± 0.006 |
| Transferred hybrid | INT8 | 0.3492 ± 0.0262 | 86.49 ± 0.66% | 1.415 ± 0.044 |
| Independent | NVFP4 | 0.0669 ± 0.0034 | 93.37 ± 0.27% | 1.053 ± 0.007 |
| Transferred hybrid | NVFP4 | 0.3419 ± 0.0284 | 85.76 ± 0.70% | 1.407 ± 0.047 |

Relative to independent history on the same weights, the transfer multiplied perplexity
by 1.365 ± 0.038 with INT8 KV and 1.336 ± 0.038 with NVFP4 KV. On the four conversations
held out of layer selection, the factors were 1.420 ± 0.045 and 1.405 ± 0.037.
These results measure the cost of using the released maps on a different backbone.

As a control, the INT8 comparison also used the 21 short conversations in the quality
suite's smoke sample. None exceeded 1,570 tokens. Across 13,288 assistant targets the
top-256 scores differed, but the paired changes in KL (+0.00055 ± 0.00084 nats) and
agreement (+0.04 ± 0.09 percentage points) were within one standard error. This sample
never reached the first shared position.

## Comparing builds

Use `--reproducible` for greedy replays and keep the expert placement and prefill chunk size fixed.
The measured host link rate can otherwise change the prompt expert kernel at startup. Even with
the same expert placement, a different reduction order can change a later routing decision.
For timing, measure prefill separately and generate after a long prompt. The short conversation
fixture can finish before any query reads shared history.
