"""ERNIE 5.5 CLI shape mirror; the external Bridge remains the architecture owner.

The default mirrors the locally inspected 43-layer ERNIE config artifact. Pass a
local ``hf_checkpoint`` to derive the CLI shapes for another checkpoint. Neither
path imports the external runtime, accesses the network, or starts a launcher.
"""

import json
from pathlib import Path


# Source-backed baseline from the 43-layer ERNIE config, not runtime defaults.
# Store only the CLI mirror: Bridge derives the actual H/D layers and parameters.
_BASELINE_SHAPE = (
    ("num_hidden_layers", 43),
    ("hidden_size", 4096),
    ("intermediate_size", 14336),
    ("num_attention_heads", 64),
    ("vocab_size", 201216),
    ("rms_norm_eps", 1e-6),
    ("rope_theta", 8000000),
    ("q_lora_rank", 1024),
    ("kv_lora_rank", 512),
    ("qk_nope_head_dim", 448),
    ("qk_rope_head_dim", 64),
    ("v_head_dim", 512),
    ("first_k_dense_replace", 1),
    ("moe_intermediate_size", 2048),
    ("n_routed_experts", 512),
    ("n_shared_experts", 1),
    ("num_experts_per_tok", 10),
)


def model_args(hf_checkpoint: str | None = None) -> str:
    """Return builder-mode flags, optionally deriving shapes from local config.json."""
    shape = dict(_BASELINE_SHAPE) if hf_checkpoint is None else _load_shape(hf_checkpoint)
    n_layers = shape["num_hidden_layers"]
    first_dense = shape["first_k_dense_replace"]
    # One attention position and one MLP position per HF ERNIE layer. This is a
    # global CLI shape mirror; the Bridge's H/D hybrid pattern owns construction.
    moe_positions = [value for layer in range(n_layers) for value in (0, int(layer >= first_dense))]
    moe_freq = "[" + ",".join(map(str, moe_positions)) + "]"
    return (
        # Integration and first-version training envelope.
        "--megatron-to-hf-mode bridge "
        "--megatron-bridge-model-api builder "
        "--custom-megatron-model-config-path miles_plugins.models.ernie55.configure_ernie55_model_config "
        "--bf16 "
        "--tensor-model-parallel-size 1 "
        "--pipeline-model-parallel-size 1 "
        "--context-parallel-size 1 "
        "--qkv-format thd "
        "--log-probs-backend torch "
        # HF-derived global shapes, with two hybrid positions per ERNIE layer.
        f"--num-layers {2 * n_layers} "
        f"--hidden-size {shape['hidden_size']} "
        f"--ffn-hidden-size {shape['intermediate_size']} "
        f"--num-attention-heads {shape['num_attention_heads']} "
        f"--vocab-size {shape['vocab_size']} "
        "--disable-bias-linear "
        "--normalization RMSNorm "
        f"--norm-epsilon {shape['rms_norm_eps']} "
        "--swiglu "
        "--untie-embeddings-and-output-weights "
        "--position-embedding-type none "
        f"--rotary-base {shape['rope_theta']} "
        "--no-rope-fusion "
        "--multi-latent-attention "
        "--qk-layernorm "
        f"--q-lora-rank {shape['q_lora_rank']} "
        f"--kv-lora-rank {shape['kv_lora_rank']} "
        f"--qk-head-dim {shape['qk_nope_head_dim']} "
        f"--qk-pos-emb-head-dim {shape['qk_rope_head_dim']} "
        f"--v-head-dim {shape['v_head_dim']} "
        # No EP-size restriction: alltoall may be validated with EP after v1.
        f"--num-experts {shape['n_routed_experts']} "
        f"--moe-ffn-hidden-size {shape['moe_intermediate_size']} "
        f"--moe-shared-expert-intermediate-size {shape['n_shared_experts'] * shape['moe_intermediate_size']} "
        f"--moe-router-topk {shape['num_experts_per_tok']} "
        f"--moe-layer-freq {moe_freq} "
        "--moe-router-score-function sigmoid "
        "--moe-router-enable-expert-bias "
        "--moe-router-dtype fp32 "
        "--moe-router-bias-update-rate 0 "
        "--moe-aux-loss-coeff 0 "
        "--moe-token-dispatcher-type alltoall "
        "--moe-grouped-gemm "
    )


def _load_shape(hf_checkpoint: str) -> dict:
    path = Path(hf_checkpoint) / "config.json"
    with path.open(encoding="utf-8") as file:
        config = json.load(file)
    if not isinstance(config, dict) or config.get("model_type") != "ernie5_5_moe":
        raise ValueError(f"{path} must contain an ERNIE 5.5 model config (model_type='ernie5_5_moe').")
    shape = {}
    for name, _ in _BASELINE_SHAPE:
        if name not in config:
            raise ValueError(f"{path} must set {name!r}; model_args does not guess checkpoint shapes.")
        value = config[name]
        if name in ("rms_norm_eps", "rope_theta"):
            valid = isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0
        else:
            minimum = 0 if name in ("first_k_dense_replace", "n_shared_experts") else 1
            valid = type(value) is int and value >= minimum
        if not valid:
            raise ValueError(f"{path}: invalid shape field {name!r}={value!r}.")
        shape[name] = value
    if shape["num_experts_per_tok"] > shape["n_routed_experts"]:
        raise ValueError(f"{path}: num_experts_per_tok exceeds n_routed_experts.")
    return shape
