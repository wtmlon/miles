"""ERNIE 5.5 Full-60 RL on DAPO-Math: colocated SGLang rollout + Megatron trainer over 64 GPUs.

Runs on an already-running Ray cluster (`MILES_SCRIPT_EXTERNAL_RAY=1`, `RAY_ADDRESS` set): 16 nodes x 4 GPUs,
sixteen TP4 SGLang engines and the Full-60 trainer (PP2/CP16/EP32, MoK) share the GPUs, and weights move
through Miles CUDA IPC. The algorithm is GSPO with token-level TIS/RS and physical routing replay.

python scripts/run_ernie55_full60.py prepare-data
python scripts/run_ernie55_full60.py train --hardware GB300 --ray-submission-id ernie55-full60

Checkpoint and data defaults match the shared ERNIE 5.5 workspace; pass `--hf-checkpoint` for another no-MTP
HF directory and `--data` for a prompt/label JSONL converted by `prepare-data`.
"""

import os
import secrets
import shlex
from dataclasses import dataclass, field
from typing import Literal

import typer

import miles.utils.external_utils.command_utils as U

app = typer.Typer()

_MIS_PATH = "examples.infra_features.train_infer_mismatch_helper.mis.compute_mis_weights_with_cp"
_HEAD_LIBRARY = "/root/paddlejob/ernie55-work/libernie55_multimax_sm103.so"
_BRIDGE_SRC = "/root/paddlejob/ernie55-work/Megatron-Bridge/src"

_RECIPE_ENV = {
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "MCORE_DSV4_GROUP_PROJ_BMM": "1",
    "MCORE_DSA_STABLE_INDEXER_TOPK": "0",
    "NCCL_CUMEM_ENABLE": "1",
    "NCCL_MNNVL_ENABLE": "1",
    "NCCL_NVLS_ENABLE": "0",
    "ERNIE55_CUDA_HEAD_LIBRARY": _HEAD_LIBRARY,
    "CUDA_HOME": "/usr/local/cuda",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "PYTHONNOUSERSITE": "1",
}


@dataclass
class ScriptArgs(U.ExecuteTrainConfig):
    hardware: Literal["auto", "H200", "B200", "B300", "GB200", "GB300"] = "auto"
    num_nodes: int = 16
    num_gpus_per_node: int = 4
    # Looked up per instance: snapshot tests freeze create_run_id after this module is imported.
    run_id: str = field(default_factory=lambda: U.create_run_id())
    hf_checkpoint: str = "/root/paddlejob/hf_view_nomtp_local"
    data: str = (
        "/root/paddlejob/pfsl3-rl-public/liuting19/miles_ernie55_live_sync/data/dapo-math-17k-miles.jsonl"
    )
    raw_data: str = (
        "/root/paddlejob/pfsl3-rl-public/paddlerl/data/dapo_math_17k_paddlerl_40k_messages.jsonl"
    )
    num_rollout: int = 1000
    rollout_batch_size: int = 256
    n_samples_per_prompt: int = 8
    rollout_max_response_len: int = 16384
    enable_mismatch_metrics: bool = True
    # Colocated SGLang releases and resumes memory through its admin endpoints. Generated per run when omitted.
    admin_api_key: str | None = None
    save_debug_rollout_data: str | None = None
    save: str | None = None
    megatron_path: str = "/root/paddlejob/ernie55-work/Megatron-LM"
    extra_python_paths: str = _BRIDGE_SRC
    # The launcher must never pkill the node's other Ray/SGLang workloads.
    graceful_ray_stop: bool = True
    extra_args: str = ""

    def __post_init__(self):
        self.hardware = U.resolve_hardware(self)
        assert self.num_nodes * self.num_gpus_per_node == 64, (
            "the Full-60 layout is validated on 64 GPUs (16 nodes x 4 GPUs), got "
            f"{self.num_nodes} nodes x {self.num_gpus_per_node} GPUs"
        )

    @property
    def megatron_model_type(self) -> str:
        return "ernie55"


def _prepare_data(args: ScriptArgs):
    backend = args.create_backend()
    script = shlex.quote(str(U.repo_base_dir / "examples/ernie55/make_dapo_math_miles.py"))
    data_dir = shlex.quote(os.path.dirname(args.data))
    backend.exec_command_cpu(
        f"mkdir -p {data_dir} && python3 {script} {shlex.quote(args.raw_data)} {shlex.quote(args.data)}"
    )


def _train_args(args: ScriptArgs, admin_api_key: str) -> str:
    num_samples = args.rollout_batch_size * args.n_samples_per_prompt
    ckpt_args = (
        "--train-backend megatron "
        f"--hf-checkpoint {shlex.quote(args.hf_checkpoint)} "
        f"--load {shlex.quote(args.hf_checkpoint)} "
        "--finetune "
        f"--tokenizer-model {shlex.quote(args.hf_checkpoint)} "
        "--tokenizer-type HuggingFaceTokenizer "
        "--trust-remote-code "
    )
    parallel_args = (
        f"--actor-num-nodes {args.num_nodes} "
        f"--actor-num-gpus-per-node {args.num_gpus_per_node} "
        f"--num-gpus-per-node {args.num_gpus_per_node} "
        "--colocate "
        f"--rollout-num-gpus-per-engine {args.num_gpus_per_node} "
        "--pipeline-model-parallel-size 2 "
        "--context-parallel-size 16 "
        "--expert-model-parallel-size 32 "
        "--expert-tensor-parallel-size 1 "
        # Full-60 MoK takes one document per microbatch, so no dynamic packing.
        "--seq-length 262144 "
        "--micro-batch-size 1 "
        "--dsa-attention-backend megatron "
        "--dsa-kernel-backend cudnn "
        "--moe-token-dispatcher-type flex "
        "--moe-flex-dispatcher-backend hybridep "
        "--moe-megakernel-backend mok "
        "--moe-megakernel-backend-config "
        '\'{"macrobatch_size": 16384, "schedule_capacity_multiplier": 0.5, "max_local_tokens": 16384}\' '
        "--moe-virtual-expert-load-balance "
        "--recompute-granularity full "
        "--recompute-method uniform "
        "--recompute-num-layers 2 "
    )
    optimizer_args = (
        "--use-distributed-optimizer "
        "--optimizer adam "
        "--lr 1e-6 "
        "--lr-decay-style constant "
        "--attention-dropout 0 "
        "--hidden-dropout 0 "
        "--distributed-timeout-minutes 60 "
        "--log-probs-chunk-size 512 "
    )
    data_args = (
        f"--prompt-data {shlex.quote(args.data)} "
        "--input-key prompt "
        "--label-key label "
        "--apply-chat-template "
        "--rollout-shuffle "
        "--rm-type dapo "
        "--reward-key score "
        "--eval-reward-key acc "
        f"--num-rollout {args.num_rollout} "
        f"--rollout-batch-size {args.rollout_batch_size} "
        f"--n-samples-per-prompt {args.n_samples_per_prompt} "
        f"--global-batch-size {num_samples} "
        f"--rollout-max-response-len {args.rollout_max_response_len} "
        "--rollout-temperature 1.0 "
        "--rollout-top-p 1.0 "
        # The DAPO verifier reads the last `Answer:` line; an end-of-turn token glued to it fails the match.
        "--rollout-skip-special-tokens "
    )
    algorithm_args = (
        "--loss-type policy_loss "
        "--advantage-estimator gspo "
        "--eps-clip 1e-3 "
        "--eps-clip-high 1e-3 "
        "--eps-clip-c 3.0 "
        "--kl-coef 0 "
        "--entropy-coef 0 "
        "--use-tis "
        f"--custom-tis-function-path {_MIS_PATH} "
        f"{'--get-mismatch-metrics ' if args.enable_mismatch_metrics else ''}"
        "--tis-level token "
        "--tis-mode clip "
        "--tis-lower-bound 0.997 "
        "--tis-upper-bound 1.003 "
        "--use-rs "
        "--rs-level token "
        "--rs-lower-bound 0 "
        "--rs-upper-bound 1e30 "
        "--rs-veto-threshold 1e-4 "
        "--use-routing-replay "
        "--use-rollout-routing-replay "
        "--ernie55-physical-routing-payload "
        "--use-miles-router "
    )
    sglang_args = (
        "--sglang-kv-cache-dtype fp8_e4m3 "
        "--sglang-mem-fraction-static 0.75 "
        "--sglang-chunked-prefill-size 16384 "
        "--sglang-context-length 262154 "
        "--sglang-enable-fp32-lm-head "
        "--sglang-max-running-requests 128 "
        f"--sglang-admin-api-key {shlex.quote(admin_api_key)} "
    )
    if args.save_debug_rollout_data:
        sglang_args += f"--save-debug-rollout-data {shlex.quote(args.save_debug_rollout_data)} "
    if args.save:
        sglang_args += f"--save {shlex.quote(args.save)} "
    return f"{ckpt_args}{parallel_args}{optimizer_args}{data_args}{algorithm_args}{sglang_args}{args.extra_args} "


def _train(args: ScriptArgs):
    # The recipe runs on a pre-started external Ray cluster, on nodes that may host other Ray workloads:
    # never let the backend run `ray stop` or the `pkill -9` sweep.
    os.environ.setdefault("MILES_SCRIPT_EXTERNAL_RAY", "1")
    # Colocated SGLang releases and resumes memory through its admin endpoints; fresh shared secret per run.
    admin_api_key = args.admin_api_key or secrets.token_hex(16)
    train_args = _train_args(args, admin_api_key)
    args.create_backend().execute_train(
        train_args=train_args,
        num_gpus_per_node=args.num_gpus_per_node,
        megatron_model_type=args.megatron_model_type,
        extra_env_vars=dict(_RECIPE_ENV),
        megatron_path=args.megatron_path,
    )


@app.command()
@U.dataclass_cli
def prepare_data(args: ScriptArgs):
    _prepare_data(args)


@app.command()
@U.dataclass_cli
def train(args: ScriptArgs):
    _train(args)


if __name__ == "__main__":
    app()
