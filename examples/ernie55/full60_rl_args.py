"""Build Miles train.py arguments for colocated ERNIE 5.5 on DAPO-Math.

Run from the repository root with a 16 x 4 GPU Ray cluster already available.
Use --checkpoint for a no-MTP HF directory and --data for the prompt/label JSONL.
Example invocation is in docs/developer/megatron-bridge-builder.md.
"""

import argparse
import json
import runpy
import secrets
import shlex
import sys

from scripts.models.ernie55 import model_args

MIS = "examples.infra_features.train_infer_mismatch_helper.mis.compute_mis_weights_with_cp"


def build(
    *, checkpoint: str, data: str, num_rollout: int, prompts: int, max_response: int, save: str | None
) -> list[str]:
    flags = shlex.split(model_args(checkpoint)) + [
        "--train-backend",
        "megatron",
        "--hf-checkpoint",
        checkpoint,
        "--load",
        checkpoint,
        "--finetune",
        "--tokenizer-model",
        checkpoint,
        "--tokenizer-type",
        "HuggingFaceTokenizer",
        "--trust-remote-code",
        # Placement: every GPU trains and every GPU serves.
        "--actor-num-nodes",
        "16",
        "--actor-num-gpus-per-node",
        "4",
        "--num-gpus-per-node",
        "4",
        "--colocate",
        "--rollout-num-gpus-per-engine",
        "4",
        # Full-60 trainer topology, as in the 64-GPU 256K train-step workload.
        "--pipeline-model-parallel-size",
        "2",
        "--context-parallel-size",
        "16",
        "--expert-model-parallel-size",
        "32",
        "--expert-tensor-parallel-size",
        "1",
        # Full-60 MoK takes one document per microbatch, so no dynamic packing.
        "--seq-length",
        "262144",
        "--micro-batch-size",
        "1",
        "--dsa-attention-backend",
        "megatron",
        "--dsa-kernel-backend",
        "cudnn",
        "--moe-token-dispatcher-type",
        "flex",
        "--moe-flex-dispatcher-backend",
        "hybridep",
        "--moe-megakernel-backend",
        "mok",
        "--moe-megakernel-backend-config",
        json.dumps(
            {
                "macrobatch_size": 16384,
                "schedule_capacity_multiplier": 0.5,
                "max_local_tokens": 16384,
            }
        ),
        "--moe-virtual-expert-load-balance",
        "--recompute-granularity",
        "full",
        "--recompute-method",
        "uniform",
        "--recompute-num-layers",
        "2",
        "--use-distributed-optimizer",
        "--optimizer",
        "adam",
        "--lr",
        "1e-6",
        "--lr-decay-style",
        "constant",
        "--attention-dropout",
        "0",
        "--hidden-dropout",
        "0",
        "--distributed-timeout-minutes",
        "60",
        "--log-probs-chunk-size",
        "512",
        # Data and reward: Miles' demo DAPO-Math set with its rule-based verifier.
        "--prompt-data",
        data,
        "--input-key",
        "prompt",
        "--label-key",
        "label",
        "--apply-chat-template",
        "--rollout-shuffle",
        "--rm-type",
        "dapo",
        "--reward-key",
        "score",
        "--eval-reward-key",
        "acc",
        "--num-rollout",
        str(num_rollout),
        "--rollout-batch-size",
        str(prompts),
        "--n-samples-per-prompt",
        "8",
        "--global-batch-size",
        str(prompts * 8),
        "--rollout-max-response-len",
        str(max_response),
        "--rollout-temperature",
        "1.0",
        "--rollout-top-p",
        "1.0",
        # The DAPO verifier reads the last `Answer:` line; an end-of-turn token glued to it fails the match.
        "--rollout-skip-special-tokens",
        # Full-60 algorithm: GRPO advantages + GSPO sequence ratio + PPO dual clip.
        # Miles uses `gspo` as the combined GRPO-advantage/GSPO-policy path.
        "--loss-type",
        "policy_loss",
        "--advantage-estimator",
        "gspo",
        "--eps-clip",
        "1e-3",
        "--eps-clip-high",
        "1e-3",
        "--eps-clip-c",
        "3.0",
        "--kl-coef",
        "0",
        "--entropy-coef",
        "0",
        "--use-tis",
        "--custom-tis-function-path",
        MIS,
        "--tis-level",
        "token",
        "--tis-mode",
        "clip",
        "--tis-lower-bound",
        "0.997",
        "--tis-upper-bound",
        "1.003",
        "--use-rs",
        "--rs-level",
        "token",
        "--rs-lower-bound",
        "0",
        "--rs-upper-bound",
        "1e30",
        "--rs-veto-threshold",
        "1e-4",
        # R3: the engines return physical routes; training replays them.
        "--use-routing-replay",
        "--use-rollout-routing-replay",
        "--ernie55-physical-routing-payload",
        # sglang-router 0.3.2 re-serializes /generate without return_routed_experts; Miles' router forwards the body.
        "--use-miles-router",
        # Open-source SGLang, as validated on 64 GPUs.
        "--sglang-kv-cache-dtype",
        "fp8_e4m3",
        "--sglang-mem-fraction-static",
        "0.75",
        "--sglang-chunked-prefill-size",
        "16384",
        "--sglang-context-length",
        "262154",
        "--sglang-enable-fp32-lm-head",
        # Without a request cap the DSV4 pool falls back to ratio SWA sizing and gets a 0-token SWA pool.
        "--sglang-max-running-requests",
        "128",
    ]
    if save:
        flags += ["--save", save]
    return flags


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--num-rollout", type=int, default=1000)
    parser.add_argument("--prompts", type=int, default=256)
    parser.add_argument("--max-response", type=int, default=16384)
    parser.add_argument("--save")
    flags = build(**vars(parser.parse_args()))
    # Colocated SGLang releases and resumes memory through its admin endpoints.
    flags.extend(["--sglang-admin-api-key", secrets.token_hex(16)])
    sys.argv = ["train.py", *flags]
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
