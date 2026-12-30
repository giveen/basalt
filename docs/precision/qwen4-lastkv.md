# LastKV Preview precision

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

## Comparing builds

Use `--reproducible` for greedy replays and keep the expert placement and prefill chunk size fixed.
The measured host link rate can otherwise change the prompt expert kernel at startup. Even with
the same expert placement, a different reduction order can change a later routing decision.
For timing, measure prefill separately and generate after a long prompt. The short conversation
fixture can finish before any query reads shared history.
