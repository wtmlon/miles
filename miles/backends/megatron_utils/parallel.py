import logging
from argparse import Namespace
from collections.abc import Sequence
from dataclasses import dataclass, field

import torch
from megatron.core import mpu
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.utils import get_model_config
from megatron.training.global_vars import get_args

from miles.utils.ft_utils.process_group_utils import GroupInfo

from ..training_utils.data.rollout import ThdRowBudget
from ..training_utils.parallel import ParallelState, get_parallel_state

logger = logging.getLogger(__name__)


def create_megatron_parallel_state(
    indep_dp: GroupInfo,
) -> ParallelState:
    vpp_size, microbatch_group_size_per_vp_stage = _compute_vpp_fields()
    args = get_args()
    tp_dp_cp_group = mpu.get_tensor_and_data_parallel_group(with_context_parallel=True)

    def _create_intra_dp(with_context_parallel: bool):
        return GroupInfo(
            rank=mpu.get_data_parallel_rank(with_context_parallel=with_context_parallel),
            size=mpu.get_data_parallel_world_size(with_context_parallel=with_context_parallel),
            group=mpu.get_data_parallel_group(with_context_parallel=with_context_parallel),
            gloo_group=mpu.get_data_parallel_group_gloo(with_context_parallel=with_context_parallel),
        )

    return ParallelState(
        intra_dp=_create_intra_dp(with_context_parallel=False),
        intra_dp_cp=_create_intra_dp(with_context_parallel=True),
        cp=GroupInfo(
            rank=mpu.get_context_parallel_rank(),
            size=mpu.get_context_parallel_world_size(),
            group=mpu.get_context_parallel_group(),
        ),
        cp_comm_type=args.cp_comm_type,
        tp=GroupInfo(
            rank=mpu.get_tensor_model_parallel_rank(),
            size=mpu.get_tensor_model_parallel_world_size(),
            group=mpu.get_tensor_model_parallel_group(),
        ),
        pp=GroupInfo(
            rank=mpu.get_pipeline_model_parallel_rank(),
            size=mpu.get_pipeline_model_parallel_world_size(),
            group=mpu.get_pipeline_model_parallel_group(),
        ),
        ep=GroupInfo(
            rank=mpu.get_expert_model_parallel_rank(),
            size=mpu.get_expert_model_parallel_world_size(),
            group=mpu.get_expert_model_parallel_group(),
        ),
        etp=GroupInfo(
            rank=mpu.get_expert_tensor_parallel_rank(),
            size=mpu.get_expert_tensor_parallel_world_size(),
            group=mpu.get_expert_tensor_parallel_group(),
        ),
        edp=GroupInfo(
            rank=mpu.get_expert_data_parallel_rank(),
            size=mpu.get_expert_data_parallel_world_size(),
            group=mpu.get_expert_data_parallel_group(),
        ),
        tp_dp_cp=GroupInfo(
            rank=torch.distributed.get_rank(tp_dp_cp_group),
            size=torch.distributed.get_world_size(tp_dp_cp_group),
            group=tp_dp_cp_group,
        ),
        indep_dp=indep_dp,
        is_pp_last_stage=mpu.is_pipeline_last_stage(),
        vpp_size=vpp_size,
        microbatch_group_size_per_vp_stage=microbatch_group_size_per_vp_stage,
    )


def _compute_vpp_fields() -> tuple[int, int | None]:
    vpp_size_value = mpu.get_virtual_pipeline_model_parallel_world_size()
    if vpp_size_value is None or vpp_size_value <= 1:
        return 1, None

    return vpp_size_value, get_args().pipeline_model_parallel_size


def verify_megatron_parallel_state(
    model: torch.nn.Module | Sequence[torch.nn.Module],
) -> None:
    """Verify that ParallelState fields match what the model config produces."""
    parallel_state = get_parallel_state()
    vpp_size_value = mpu.get_virtual_pipeline_model_parallel_world_size()
    if vpp_size_value is not None and vpp_size_value > 1:
        model_to_check = model[0] if isinstance(model, Sequence) else model
        config = get_model_config(model_to_check)
        expected = config.microbatch_group_size_per_vp_stage
        actual = parallel_state.microbatch_group_size_per_vp_stage
        assert (
            actual == expected
        ), f"microbatch_group_size_per_vp_stage mismatch: ParallelState has {actual}, model config has {expected}"


@dataclass
class PackedSeqParamsWithHostCuSeqlens(PackedSeqParams):
    """``PackedSeqParams`` plus the host copy of ``cu_seqlens_q`` that ``get_batch`` already built."""

    cu_seqlens_host: tuple[int, ...] = field(kw_only=True)


def get_packed_seq_params(
    batch: dict[str, torch.Tensor], args: Namespace, model_config=None
) -> PackedSeqParams | None:
    if args.qkv_format != "thd":
        return None

    cu_seqlens = batch["cu_seqlens"]
    ernie_cp = getattr(
        model_config, "context_parallel_size", 1
    ) > 1 and hasattr(  # config-access-exempt: optional ERNIE CP flag varies by Megatron SDK version
        model_config, "ernie_cp_key_gather_inverse_grad"
    )
    cp_metadata = {}
    if ernie_cp:
        if model_config.cp_partition_mode != "zigzag" or args.allgather_cp:
            raise ValueError("ERNIE 5.5 CP requires Miles' per-sample zigzag THD packing")
        # The fused zigzag scorer expects both padded boundaries on the same tensor.
        cp_metadata = dict(
            cu_seqlens_q_padded=cu_seqlens,
            cu_seqlens_kv_padded=cu_seqlens,
            cp_partition_mode="zigzag",
        )

    packed_seq_params = PackedSeqParamsWithHostCuSeqlens(
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_kv=cu_seqlens,
        max_seqlen_q=batch["max_seqlen"],
        max_seqlen_kv=batch["max_seqlen"],
        qkv_format="thd",
        cu_seqlens_host=batch["cu_seqlens_host"],
        total_tokens=batch["cu_seqlens_host"][-1],
        **cp_metadata,
    )
    if ernie_cp:
        # Match Bridge's batch builder, without importing the optional ERNIE SDK for other models.
        from megatron.bridge.models.ernie.modeling_ernie55.context_parallel import (
            prebuild_zigzag_cp_geometry,
            require_cp_layout_api,
        )

        cp_group = get_parallel_state().cp.group
        api = require_cp_layout_api("Miles ERNIE 5.5 THD batching")
        api.prebuild_thd_cp_partition_routes(packed_seq_params, cp_group)
        prebuild_zigzag_cp_geometry(
            packed_seq_params,
            cp_group=cp_group,
            local_rows=batch["tokens"].size(-1),
            device=cu_seqlens.device,
            what="Miles ERNIE 5.5 THD batching",
            with_inverse=model_config.ernie_cp_key_gather_inverse_grad,
        )

    batch["packed_seq_params"] = packed_seq_params
    return packed_seq_params


# MoK addresses routed activations as one `num_local_tokens` block per expert-parallel rank, identical
# across the group: at least this many tokens and a multiple of this alignment (mok.functional).
_MOK_MIN_LOCAL_TOKENS = 512
_MOK_LOCAL_TOKENS_ALIGNMENT = 256


def get_thd_row_budget(model_config, args: Namespace) -> ThdRowBudget | None:
    """The local THD rows a MoK MoE layer needs per micro batch, or None without the MoK megakernel."""
    if (
        getattr(model_config, "moe_megakernel_backend", None) != "mok"
    ):  # config-access-exempt: optional MoK field varies by Megatron SDK version
        return None
    if args.qkv_format != "thd" or args.allgather_cp:
        raise ValueError("MoK training needs --qkv-format thd without --allgather-cp")
    # Under sequence parallelism each TP rank's MoE layer holds 1/TP of the rows.
    tokens_per_row = model_config.tensor_model_parallel_size if model_config.sequence_parallel else 1
    capacity = (model_config.moe_megakernel_backend_config or {}).get("max_local_tokens")
    return ThdRowBudget(
        multiple=_MOK_LOCAL_TOKENS_ALIGNMENT * tokens_per_row,
        minimum=_MOK_MIN_LOCAL_TOKENS * tokens_per_row,
        capacity=None if capacity is None else capacity * tokens_per_row,
    )
