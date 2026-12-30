# Qwen4 LastKV evaluation

**Decision, 30 December 2026.** Park the LastKV prototype. For Qwen4-35B-A3B, use the standard NVFP4
pack with ordinary NVFP4 KV when memory is tight. INT8 KV gave the closest match to the BF16 reference.
Keep the branch for future experiments if a new checkpoint preserves long-context quality.

## What changed

The [hybrid implementation](../model-file/qwen4-35b-a3b.md#hybrid-lastkv) retains independent histories
at layers 15, 19, 27 and 31. Six other layers read older positions from layer 27. The maps cost 90.4 MiB.
We tested both the matching Preview checkpoint and a transfer of those maps to the standard pack.
All 19 non-metadata sections of the standard pack retained their original SHA-256 digests.

The [quality evaluation](qwen4-lastkv.md#transferring-the-adapters-to-standard-qwen4) explains the two
references, expert calibration, layer selection and paired tests. On 4,011 assistant tokens from seven
long news summaries, ordinary NVFP4 KV gave 93.37% next-token agreement with Qwen4 BF16. The calibrated
Preview hybrid gave 89.20% with its matching maps. The same maps on standard weights gave 85.76% and
increased perplexity by 33.6% relative to independent histories on the same weights. In a separate
131,011-token retrieval check, the standard pack recovered a planted code with both KV precisions.
Both transfers missed it. One retrieval example cannot establish a general failure rate.

## Memory and throughput

These measurements compare ordinary history against the **transfer** on the same standard NVFP4 weights.
The engine was `ec9c38b27618926c3b61fca60b48840b60c5c6e0` for both arms. The standard pack was
[`e986e97`](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt/tree/e986e975935d96b01f491dd9f9bf4ca9dce112d5)
and the six adapters came from [Preview `d48c500`](https://huggingface.co/ZefanCai/LastKV-Qwen4-Preview/tree/d48c500c8eb7e7bc4a8b2279c2d87c054223d569).
Each comparison ran in A–B–B–A order. A used independent histories and B used the transferred maps.

The timing workload concatenated news articles from the seven conversations into one 129,024-token prompt
and generated 256 greedy tokens. Both packs reserved the full 131,072-token pool. VRAM is the process
reading after generation. The standard engine normally grows KV on demand, which can reduce its memory
cost for short prompts.

| GPU and power limit | KV | VRAM saved | Prefill change | Decode change | Mean prompt + generation time, A to B |
| --- | --- | ---: | ---: | ---: | ---: |
| RTX 5090, 475 W | INT8 | 676 MiB | −35.8% | −14.7% | 4.71 to 7.07 s |
| RTX 5090, 475 W | NVFP4 | 330 MiB | −40.3% | −10.3% | 4.39 to 6.97 s |
| RTX 5060 Ti, 180 W | NVFP4 | 330 MiB | −11.4% | +7.9% | 98.64 to 110.40 s |

The 5060 Ti decoded faster, but the extra prefill time cost more than generation saved.
Expert hit rates differed with the generated text (19.6% for A and 17.4% for B). The desktop was
active on that GPU. This result covers one input. The quality scores above used the 5090.

### Individual measurements

Each cell gives prefill and decode in tokens per second, in run order.

| GPU and power limit | KV | A1 | B1 | B2 | A2 |
| --- | --- | ---: | ---: | ---: | ---: |
| RTX 5090, 475 W | INT8 | 32225.2 / 376.6 | 20808.0 / 321.6 | 20329.0 / 320.6 | 31813.7 / 376.0 |
| RTX 5090, 475 W | NVFP4 | 35035.6 / 378.6 | 21037.1 / 337.1 | 20553.1 / 337.0 | 34625.3 / 373.0 |
| RTX 5060 Ti, 180 W | NVFP4 | 1369.4 / 59.5 | 1211.8 / 63.4 | 1213.4 / 64.8 | 1366.3 / 59.3 |

The 5090 held all 10,240 experts. The 8 GiB 5060 Ti held 896 with the rest in RAM. Runs used
2,048-token chunks, 15 pool workers, fixed expert placement, one request and one GPU. Speculation,
prompt reuse and adaptive swaps were disabled. The prototype does not support batch, peer GPU or
speculative decoding. No combined GPU result is claimed.

### Ordinary KV comparison

On the same 475 W RTX 5090 workload, changing only the ordinary cache from INT8 to NVFP4 saved
600 MiB and improved prefill by 9.36%. Decode changed by −0.12%. Long-prompt perplexity increased
by 1.56% relative to ordinary INT8. This offered a better tradeoff than transferring the adapters.

An initial comparison overlapped a CPU build and showed up to 13% spread in prefill rates.
The repeat after the build load subsided measured 31999.8 / 378.1, 34960.9 / 377.7,
34861.4 / 378.6 and 31847.5 / 379.1 tokens per second in INT8, NVFP4, NVFP4, INT8 order.
The within-arm spread was below 0.5%.
