# Qwen4-35B-A3B pack

`Qwen4-35B-A3B-NVFP4.basalt` is built from Qwen's official BF16 checkpoint ([Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)) and
RadixArk's DFlash 2 block drafter ([RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)). Five
steps, each reading what the one before wrote:

```sh
hf download Qwen/Qwen4-35B-A3B --local-dir Qwen4-35B-A3B
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir Qwen4-35B-A3B-Dflash2

# 1. statistics of the inputs each routed expert sees (vLLM over calibration conversations)
python3 tools/convert/qwen4_expert_stats.py --model Qwen4-35B-A3B --data DATA_DIR --out stats.npz

# 2. the pack: calibrated NVFP4 experts, an IQ4_NL n-gram table, the vision tower, the MTP drafter and its draft vocabulary
python3 tools/convert/convert.py --checkpoint Qwen4-35B-A3B --out BASE.basalt \
    --expert-stats stats.npz --expert-device cuda --ple-q iq4_nl

# 3. the dense projections as int8 rows, the only copy of them
python3 tools/convert/convert.py --checkpoint Qwen4-35B-A3B --dense-i8 only --splice BASE.basalt --out I8.basalt

# 4. the output head's int8 rows, the hyper-connections' FP8 rows and the DFlash 2 drafter; every other section is copied
python3 tools/convert/convert.py --checkpoint Qwen4-35B-A3B --splice I8.basalt --head-i8 --hc-fp8 \
    --drafter Qwen4-35B-A3B-Dflash2 --out HEAD.basalt

# 5. every tensor in one form: the copies the int8 and FP8 sections replace leave the other sections
python3 tools/convert/convert.py --one-copy --splice HEAD.basalt --out Qwen4-35B-A3B-NVFP4.basalt
```

To omit the checkpoint’s embedded MTP drafter, add `--no-checkpoint-mtp` to the standalone conversion in step 2.
The pack’s `meta.sources` omits a separate draft-only file such as `draft.safetensors` and keeps any model shard
that also supplies target weights.

Without `--expert-stats` the experts are rounded without calibration data (per 16 values the UE4M3 scale of least squared error);
`--expert-device cpu` (the default) runs the same rule on the CPU workers, much slower with error feedback. The pack records the
rule in `meta.checkpoint.experts.repack`.
`--expert-device cuda` needs PyTorch with CUDA in the converter's environment; `uv.lock` covers only the CPU path.

`--splice PACK --ple-q iq4_nl --checkpoint Qwen4-35B-A3B --out NEW.basalt` rounds the n-gram table of a pack built from the same
checkpoint again with the converter's current rule: the table keeps its place in `gguf`, `meta` records the new rule, and every
other section is copied byte for byte. `--ple-q q8_0` the same way builds the pack with its table as Q8_0 rows (about 10 GB larger,
20.3 GiB of RAM with `--ple-io ram`); the other tensors of `gguf` keep their bytes and move with the larger table.

`--splice PACK --experts-mxfp8 0-39 --checkpoint Qwen4-35B-A3B --out NEW.basalt` rounds the routed experts of the listed layers
once from the checkpoint's BF16 weights to MXFP8 (type 46: per 32 values the UE8M0 scale that brings the largest magnitude within
448, E4M3 codes to nearest; gate, up and down alike, no tail; 3,244,032 bytes an expert, 33.2 GB for all 40 layers). The other
layers keep PACK's experts and every other section is copied byte for byte; a Q8_0 n-gram table is a separate `--ple-q q8_0`
splice. Decode runs MXFP8 layers on the tensor-core tiles (W8A16, bf16 activations) in every window, the prompt path on the FP8
block-scaled tensor cores; such a pack runs on one GPU (a peer card or a layer split is refused at start).

`--splice PACK --mtp --checkpoint DIR --out NEW.basalt` converts the draft layer of a `--one-copy` pack again from DIR's `mtp.*`
tensors, for a checkpoint revision that changes only its MTP weights: `mtp/dense`, `mtp/experts` and the draft layer's matrices in
`hc_fp8` are written as the five steps write them, `meta.sources` follows DIR's shards, and every other section is copied byte for
byte. DIR needs only `config.json` and the shards that hold `mtp.*` tensors; their shapes must be the pack's.
For a new conversion, `meta.mtp.source_sha256` hashes the source tensor bytes and names, in the same format as a fetched
MTP manifest. Older checkpoint builds recorded a digest of the tensor layout.

## Experimental LastKV Preview

Use the [LastKV Preview checkpoint](https://huggingface.co/ZefanCai/LastKV-Qwen4-Preview) and an engine with
LastKV support. Earlier engines can silently run ordinary Qwen4 attention on the pack. Keep it separate from
the standard Qwen4-35B-A3B pack. This text-only recipe rounds the experts without calibration statistics.

```sh
hf download ZefanCai/LastKV-Qwen4-Preview --revision d48c500c8eb7e7bc4a8b2279c2d87c054223d569 \
    --local-dir LastKV-Qwen4-Preview
python3 tools/convert/convert.py --checkpoint LastKV-Qwen4-Preview --out LastKV-Qwen4-Preview-NVFP4.basalt \
    --expert-device cuda --expert-batch 16 --workers 10 --ple-q iq4_nl --no-checkpoint-mtp --no-vision \
    --dense-i8 only --head-i8
bin/basalt --serve --model LastKV-Qwen4-Preview-NVFP4.basalt --gpu 0 --spec 0 --kv int8 --max-context 32768
```

The converter validates the donor mapping and `lastkv_alphas.safetensors`. By default it writes `qwen4exp.lastkv.version = 1`
and the `lastkv` section with nine FP32 records in consumer layer order. Each record holds the two RoPE maps,
the key and value maps and six per-head dynamic projections. The engine selects this layout from the pack.

Layer 27 retains all its keys and values. Each layer that shares history keeps its own indexer, first
1,024 tokens and most recent 2,048 tokens. Earlier selected positions read layer 27 through the trained maps.
The local allocation includes another 2,048 slots for writes during prefill. Chunks are capped at 2,048 tokens
so a layer before 27 can always read the donor history from previous chunks. The first shared position is
query 3,072 (zero-based). Use a longer prompt to exercise this path.

The FP32 maps occupy 135.6 MiB on the GPU. For a single fully resident session the smaller cache
offsets that cost at about 20,100 allocated tokens with INT8 KV or 12,800 with FP16. For example,
at 131,072 tokens the INT8 session layout drops from 1,582.4 to 441.9 MiB, before adding the maps.
This compares session layouts at equal capacity. Actual device use also depends on scratch space,
expert placement and how many pages an ordinary elastic cache has committed.

Use one GPU and one request at a time, with resident `fp16`, `int8` or `nvfp4` KV and speculation off.
Prompt and conversation reuse are disabled because the rolling pages cannot restore an arbitrary prefix.
The ordinary Qwen4 BF16 quality reference measures the combined effect of the model change and conversion.
Use a matching BF16 LastKV reference to check conversion and runtime precision. See the
[long-context comparisons](../precision/qwen4-lastkv.md) for both references.

### Hybrid LastKV

Add `--lastkv-hybrid` to the conversion command and give the output a separate name. This experimental
Basalt layout uses the same Preview weights and keeps full history at layers 15, 19, 27 and 31 (zero-based).
Layers 3, 7, 11, 23, 35 and 39 still read old positions from layer 27. The same serving restrictions apply.
Check for `LastKV Preview hybrid` and `6 consumers` in the startup log.
Use the matching Preview checkpoint. [Transferring the maps to standard Qwen4](../precision/qwen4-lastkv.md#transferring-the-adapters-to-standard-qwen4)
substantially reduced long-context agreement with the BF16 reference.

The cache and the expert weights can be quantized independently. Set `--kv nvfp4` at launch to use
NVFP4 for both the local and donor caches. The maps operate on unrotated data. The kernels rotate the
queries after projection and undo the rotation on each weighted value before the output map. At 131,072
tokens this uses 568.0 MiB for the session plus 90.4 MiB for the maps, versus 982.4 MiB for ten independent
NVFP4 histories. The maps start paying for themselves at about 32,600 allocated tokens.

For calibrated NVFP4 experts, add `--expert-stats STATS.npz` alongside `--lastkv-hybrid` when converting
from the BF16 checkpoint. Use routed input statistics from the Preview weights with the same layer policy.
The pack records the rounding method in `meta.checkpoint.experts.repack`.

The pack sets `qwen4exp.lastkv.version = 2` and `qwen4exp.lastkv.consumer_mask = 807`. Bit `i` marks
a sharing layer at index `4*i + 3`. The converter validates all nine maps and writes only the six selected
records in increasing layer order. They occupy 90.4 MiB. At 131,072 tokens with INT8 KV, the session takes
822.1 MiB, saving 669.9 MiB after accounting for the maps. At 16,384 tokens the maps cost 22.4 MiB more
than the cache saves. See the [layer selection and quality results](../precision/qwen4-lastkv.md#hybrid-lastkv).

## The 8-bit pack

For cards with the VRAM for it (a 96 GB card holds every expert), one command builds the 8-bit pack straight from the BF16
checkpoint and the DFlash 2 drafter (CPU only; the routed experts take most of the time):

```sh
python3 tools/convert/convert.py --checkpoint Qwen4-35B-A3B --experts-mxfp8 0-39 --dense-q8-0 --ple-q q8_0 --head-i8 \
    --drafter Qwen4-35B-A3B-Dflash2 --out Qwen4-35B-A3B-MXFP8.basalt
```

| Part | Form |
| --- | --- |
| Routed experts | MXFP8 (type 46), every layer, rounded once from BF16 (as `--splice --experts-mxfp8` above) |
| Attention, GDN and shared-expert projections | Q8_0 blocks in `gguf` (`--dense-q8-0`), the prompt path on the int8 tensor cores, per-32 activation rounding |
| Hyper-connections | `hc8`: int8 codes with an fp16 scale per 32 values, from the BF16 matrices |
| Output head | `head_i8` (`--head-i8`), beside the Q8_0 `output.weight` |
| n-gram table | Q8_0 (`--ple-q q8_0`) |
| Drafters | the MTP layer from the checkpoint's `mtp.*` tensors, DFlash 2 as `dflash2` (`--drafter`) |

A checkpoint revision that changes only the MTP weights is built from a directory that links the base shards and holds the new
ones. The pack runs on one GPU or across peer GPUs (`--gpu-mode peer`); its experts are 33.2 GB, and what fits on peer GPUs or in RAM stays off the SSD while uncached experts stream over PCIe.

## Sections

- `experts`, `experts.layout`: 256 routed experts per layer, NVFP4 blobs ending in an FP32 tail `{s_gate, s_up, s_down, 0}`. The
  codes come from error-feedback (GPTQ) rounding of the BF16 weights against the statistics file.
- `dense_i8`: every dense projection of the layers (attention, GDN, QSA, shared expert), the indexer's q and k as int8
  codes `[out][in]`, then one FP32 scale per row (amax / 127). It is the only copy of the layers' attention, GDN and shared-expert
  projections; the prompt and decode paths read it.
- `gguf`: the n-gram table as IQ4_NL and the token embedding as Q8_0, in llama.cpp-style names.
- `hc_fp8`: the hyper-connections' down and up matrices (and the draft layer's) as E4M3 codes with one BF16 scale per row,
  rounded once from BF16, their only copy; the prompt and decode paths read it.
- `head_i8`: the output head as int8 rows with one FP32 scale per row (amax / 127), rounded once from the BF16 `lm_head`, its
  only copy.
- `dense`, `dense.index`: the small tensors the decode path reads from one pool (routers, convolutions and norms), their only copy.
- `mtp/dense`, `mtp/experts`, `mtp/draft_vocab`: the model's MTP layer (Q8_0 and BF16 dense, Q2_0 experts) and its draft vocabulary.
- `dflash2`: RadixArk's drafter, its fc, attention and MLP projections NVFP4_PLANES where their dimensions fit (rows a
  multiple of 128, K of 64; a layer's q, k and v, and its gate and up, only together), else Q8_0; the convolutions'
  kernel projections and the candidate selector BF16.
- `vision/mmproj`, `vision/text_vocab`, `tokenizer/*`, `meta`: the vision tower, the tokenizer and chat protocol, the checkpoint's
  geometry and the Apache License 2.0.

A pack without `hc_fp8`, `head_i8` or `dense_i8` runs too: the engine reads each tensor in the form the pack holds (hyper-connections
from `hc8` int8 copies, the head from the GGUF `output.weight`, the dense projections from the GGUF Q6_K or Q8_0 tensors), chosen
once at load and never by window size.

How each stage rounds and what it costs in quality: [precision](../precision/qwen4-35b-a3b.md).

## Qwen4-35B-A3B EXL3 pack

From an ExLlamaV3 checkpoint ([Qwen4-35B-A3B-exl3](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3), one branch per bitrate),
as the [Flash-Next EXL3 pack](qwen38-flash-next.md#flash-next-exl3-pack) is; the tokenizer, chat protocol, drafter and
vision come from BASE, and the n-gram table from the checkpoint (from BASE with `--ngram-from-base`). BASE is either the
published pack, which needs no other download, or a Q8_0 pack converted from a GGUF
([Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)):

```sh
hf download turboderp/Qwen4-35B-A3B-exl3 --revision 6.08bpw_h6_ng8 --local-dir exl3-608 --exclude "cal_trace.*"

# BASE: the published pack
python3 tools/convert/convert.py --sections-from Qwen4-35B-A3B-NVFP4.basalt --exl3 exl3-608 \
    --out Qwen4-35B-A3B-EXL3-6.08.basalt

# or BASE: a Q8_0 pack from the GGUF, with the published pack's DFlash 2 drafter and vision, and its Q8_0 n-gram table
hf download unsloth/Qwen4-35B-A3B-GGUF --include "Q8_0/*" --local-dir gguf
python3 tools/convert/convert.py --gguf gguf/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf --compat-bf16 \
    --sections-from Qwen4-35B-A3B-NVFP4.basalt --name "Qwen4-35B-A3B Q8_0" --out Qwen4-35B-A3B-Q8_0.basalt
python3 tools/convert/convert.py --sections-from Qwen4-35B-A3B-Q8_0.basalt --exl3 exl3-608 --ngram-from-base \
    --out Qwen4-35B-A3B-EXL3-6.08.basalt
```

The n-gram table is the checkpoint's `ngram_embedding.safetensors`: 8-bit EXL3 rows of 128 values (`n_embd` 2048 / 16),
`EXL3R_8`, 19.4 GiB. `--ngram-from-base` keeps BASE's instead: the published pack's IQ4_NL table (10.7 GiB) or the GGUF's
Q8_0 one (20.3 GiB). KLD 0.0316 with the checkpoint's, 0.0360 with IQ4_NL and 0.0321 with Q8_0. All three decode at the same
speed without drafting; with DFlash 2 the checkpoint's is 3-8% slower from a short prompt
([precision](../precision/qwen4-35b-a3b.md#exl3-packs)).

- Leave `cal_trace.safetensors` (calibration input ids) out of the download: the converter refuses a non-shard file that is
  not a model file.
- The published pack names the unused ids 248077 and up `<|reserved_token_n|>` and lists every split of each `tiktoken.model`
  entry as a merge (500,709); the checkpoint's `merges.txt` has one split each (247,587). `--exl3` takes both as the
  checkpoint's tokenizer. The GGUF names those ids `[PADn]` and has no `bos_token_id`, which `--sections-from` and `--exl3`
  accept (neither side adds a BOS).
- The drafter is BASE's `dflash2`, with `mtp/draft_vocab`. `hc_fp8`, `dense_i8` and `head_i8` are the published pack's own
  roundings of its weights and are not copied. The published pack is `--one-copy`, so without `hc_fp8` its MTP layer cannot run:
  it is left out with a note (by `--exl3`, or by `--sections-from` with `--gguf` or `--checkpoint`), and the pack
  drafts with DFlash 2 only, so a layer split runs without a drafter ([drafting](../models/qwen4-35b-a3b.md#drafting)).
