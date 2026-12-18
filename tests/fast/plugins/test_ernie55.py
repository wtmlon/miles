import json
from types import SimpleNamespace

import pytest

from miles.utils.external_utils.model_args_utils import load_model_args
from miles_plugins.models.ernie55.config import _validate_runtime_args


def _args(**overrides):
    values = dict(
        megatron_to_hf_mode="bridge",
        megatron_bridge_model_api="builder",
        bf16=True,
        fp16=False,
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        qkv_format="thd",
        allgather_cp=False,
        log_probs_backend="torch",
        mtp_num_layers=None,
        custom_model_provider_path=None,
        routed_expert_qat=None,
        lora_rank=0,
        enable_witness=False,
        use_routing_replay=False,
        use_rollout_routing_replay=False,
        use_indexer_replay=False,
        use_rollout_indexer_replay=False,
        ernie55_physical_routing_payload=False,
        use_output_store=False,
    )
    return SimpleNamespace(**(values | overrides))


def _mok_args(**overrides):
    values = dict(
        moe_megakernel_backend="mok",
        moe_megakernel_backend_config={
            "max_local_tokens": 16384,
            "macrobatch_size": 16384,
            "schedule_capacity_multiplier": 0.5,
        },
        moe_token_dispatcher_type="flex",
        moe_flex_dispatcher_backend="hybridep",
        moe_virtual_expert_load_balance=True,
        gradient_accumulation_fusion=True,
        pipeline_model_parallel_size=2,
        context_parallel_size=16,
        expert_model_parallel_size=32,
        expert_tensor_parallel_size=1,
        recompute_granularity="full",
        recompute_method="uniform",
        recompute_num_layers=2,
        use_routing_replay=True,
        use_rollout_routing_replay=True,
        ernie55_physical_routing_payload=True,
    )
    return _args(**(values | overrides))


@pytest.mark.parametrize(
    "overrides",
    [{"bf16": False}, {"tensor_model_parallel_size": 2}, {"qkv_format": "bshd"}, {"mtp_num_layers": 1}],
)
def test_unsupported_training_envelopes_fail_early(overrides):
    with pytest.raises(ValueError, match="ERNIE55"):
        _validate_runtime_args(_args(**overrides))


def test_r3_requires_inline_physical_routes():
    r3 = dict(use_routing_replay=True, use_rollout_routing_replay=True, ernie55_physical_routing_payload=True)
    _validate_runtime_args(_args(**r3))
    with pytest.raises(ValueError, match="requires inline routes"):
        _validate_runtime_args(_args(**r3, use_output_store=True))


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"moe_megakernel_backend": "other"}, "only the MoK"),
        ({"expert_model_parallel_size": 8}, "expert_model_parallel_size"),
        ({"moe_token_dispatcher_type": "alltoall"}, "Flex"),
    ],
)
def test_reject_incomplete_full60_mok_runtime(overrides, reason):
    with pytest.raises(ValueError, match=reason):
        _validate_runtime_args(_mok_args(**overrides))


def test_model_args_hybrid_schedule():
    tokens = load_model_args("ernie55").split()
    assert tokens[tokens.index("--num-layers") + 1] == "86"
    schedule = json.loads(tokens[tokens.index("--moe-layer-freq") + 1])
    assert schedule[0::2] == [0] * 43
    assert tokens[tokens.index("--megatron-bridge-model-api") + 1] == "builder"
