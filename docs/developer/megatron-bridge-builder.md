---
title: Megatron-Bridge builder for ERNIE 5.5
description: Use a Bridge model builder with Miles, including the Full-60 DAPO-Math recipe.
---

## Stage construction

Select `--megatron-to-hf-mode bridge --megatron-bridge-model-api builder` to build a single
pipeline stage from the Bridge model config. The default API is `provider`. The builder derives
architecture from the HF checkpoint, applies Miles runtime settings, runs the optional
`--custom-megatron-model-config-path` hook and finalizes the config. The hook receives the
model config and a read-only `args` view, modifies the config in place and returns `None`.

Bridge builds the bare module using the caller's process groups. Miles runs stage-local
pre-wrap hooks and owns mixed precision, distributed wrapping and the optimizer. The ERNIE
plugin preserves FP32 parameters, freezes the DSA indexer and connects the Bridge routers
to Miles routing replay. A 43-layer checkpoint maps to 86 hybrid positions. The rollout
engine must return one row of physical routes per input token except the last.

## Full-60 DAPO-Math example

Start with an existing Ray cluster of 16 nodes with four GPUs each. Use the same environment
and accessible paths on every node. Provide a BF16-compatible no-MTP HF checkpoint with
`num_nextn_predict_layers` set to zero and `mtp_shared_last_layer` disabled. Use a Megatron-LM
and Megatron-Bridge distribution with ERNIE 5.5, zigzag CP, cuDNN DSA and HybridEP support.
The recipe also needs the ERNIE CUDA head library, fused weight-gradient extension and MoK.

Use a MoK build whose workspace supports `max_local_tokens`, such as
`jingqiny-99/mixture-of-kittens@b4363794`. The SGLang patch in `examples/ernie55/patches/`
targets SGLang 1.0.0. Apply it from the directory containing `sglang/` to support streaming
weight buckets, or skip it if the installed version already implements that behavior. The
patch does not change Megatron-LM or Bridge.

Set the following environment on the workers before starting Ray and on the driver.
Set `ERNIE55_CUDA_HEAD_LIBRARY` to the library path, make the SDK sources importable and
keep expandable CUDA allocator segments disabled for colocated offload.

```bash
export MCORE_DSV4_GROUP_PROJ_BMM=1 MCORE_DSA_STABLE_INDEXER_TOPK=0
export CUDA_DEVICE_MAX_CONNECTIONS=1 NCCL_CUMEM_ENABLE=1 NCCL_MNNVL_ENABLE=1
```

Use a JSONL file with a `prompt` message list and a `label` per row. For message data with a
single math verifier and ground truth, `python -m examples.ernie55.make_dapo_math_miles INPUT OUTPUT`
converts and deduplicates the prompts. Set `RAY_ADDRESS` to the existing cluster address and
run the following command from the Miles repository root.

```bash
python -m examples.ernie55.full60_rl_args --checkpoint "$HF_CHECKPOINT" --data "$DAPO_JSONL"
```

The example overrides the model defaults with PP2, CP16, EP32 and MoK, using uniform full
recomputation. Documents keep Miles' natural zigzag CP layout. Under MoK each micro batch
gets a tail pad document that brings every EP peer to the same local row count (at least 512,
a multiple of 256), and the padding rows are masked from routing. With
`--use-dynamic-batch-size`, a step whose packed rows exceed MoK `max_local_tokens` is split
into more micro batches. The 256K context is an upper bound.
The Miles router forwards the physical routing request to SGLang. Colocated weight updates
use Miles CUDA IPC and a fresh SGLang admin key for each run.

The `gspo` path combines prompt-group advantages with a sequence-level likelihood ratio
and dual-clipped PPO loss. Token-level TIS and rejection sampling use the same CP layout.
The DAPO scorer reads the decoded answer without chat markers. Training uses `score` and
evaluation uses `acc`. Use `--help` for batch, response length and rollout count options.
