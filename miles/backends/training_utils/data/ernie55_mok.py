"""Full-60 ERNIE MoK: agree once on single-document slots before any CP slicing."""

from collections.abc import Sequence

import torch
import torch.distributed as dist

from miles.platforms import current_platform
from miles.utils.ft_utils.process_group_utils import GeneralPGUtil

_CP_SIZE = 16
_CHUNK_ROWS = 128  # D-window and compression block alignment
_MIN_ROWS = 512
_MAX_ROWS = 16384


def use_full60_mok_schedule(model_config, args, parallel_state) -> bool:
    """Select the 43-layer Bridge/MoK profile from the built model, never rollout data."""
    if not (
        hasattr(
            model_config, "ernie_cp_key_gather_inverse_grad"
        )  # config-access-exempt: optional model config field varies by Megatron SDK version
        and model_config.num_layers == 2 * 43
        and model_config.moe_megakernel_backend == "mok"
        and parallel_state.cp.size == _CP_SIZE
    ):
        return False
    topology = (
        parallel_state.tp.size,
        parallel_state.pp.size,
        parallel_state.ep.size,
        parallel_state.etp.size,
        parallel_state.intra_dp.size,
        parallel_state.indep_dp.size,
    )
    if topology != (1, 2, 32, 1, 2, 1) or parallel_state.ep.group is None:
        raise ValueError("Full-60 MoK requires TP1/PP2/CP16/EP32/ETP1 and two intra-DP replicas")
    # Token packing and R3 both align local rows to TP * multiplier. At TP1
    # every slot is a power-of-two multiple of the smallest one. Check it now:
    # a 256K-only run can hide a second padding document on shorter samples.
    multiplier = args.data_pad_size_multiplier
    if type(multiplier) is not int or multiplier <= 0 or _MIN_ROWS % multiplier:
        raise ValueError(f"Full-60 MoK requires data_pad_size_multiplier to be a positive divisor of {_MIN_ROWS}")
    # One document per microbatch does not imply a fixed THD row count. In 1F1B
    # the outgoing activation and incoming gradient can even use different slots.
    if not model_config.variable_seq_lengths or model_config.pipeline_p2p_fixed_shape:
        raise ValueError(
            "Full-60 MoK requires dynamic pipeline P2P shapes "
            "(variable_seq_lengths=True, pipeline_p2p_fixed_shape=False)"
        )
    # Bridge's TE graphs capture a fixed packed row and no padding_mask input.
    if (
        getattr(model_config, "cuda_graph_impl", "none") == "transformer_engine"
    ):  # config-access-exempt: optional model config field varies by Megatron SDK version
        raise ValueError("Full-60 variable MoK slots require padding_mask outside static TE CUDA graphs")
    capacity = model_config.moe_megakernel_backend_config or {}
    if any(capacity.get(key) != _MAX_ROWS for key in ("macrobatch_size", "max_local_tokens")):
        raise ValueError("Full-60 MoK requires macrobatch_size and max_local_tokens of 16384")
    if args.use_dynamic_batch_size or args.backend.micro_batch_size != 1 or args.multi_lora:
        raise ValueError("Full-60 MoK requires static single-document microbatches without multi-LoRA")
    return True


def _required_rows(length: int) -> int:
    # Each rank owns two mirrored chunks, including the padded tail.
    block = 2 * _CP_SIZE * _CHUNK_ROWS
    return 2 * _CHUNK_ROWS * ((length + block - 1) // block)


def plan_ernie55_mok_slots(
    lengths: Sequence[int],
    micro_batch_indices: Sequence[Sequence[int]],
    num_microbatches: Sequence[int],
    *,
    ep_group: dist.ProcessGroup,
    cp_size: int,
    shard_valid: bool = True,
    score_schema: int = 0,
    num_rollouts: Sequence[int] | None = None,
) -> list[int]:
    """Return slots in shard order, reducing rows in *execution* order on the EP group.

    All EP ranks enter once per precomputed schedule, not once per consumer or VPP chunk.
    Reject bad local schedules collectively, before reducing any variable-sized tensor.
    """
    if ep_group is None:
        raise ValueError("An explicit expert parallel group is required")
    pg = GeneralPGUtil.create(ep_group)
    device = current_platform.current_device()

    def ep_max(values: list[int]) -> list[int]:
        tensor = torch.tensor(values, device=device, dtype=torch.int64)
        pg.all_reduce(tensor, ep_group, op=dist.ReduceOp.MAX)
        return tensor.tolist()

    # A malformed container must not raise on one rank before its peers enter MAX.
    # Only the precomputed single-document schedule is supported here.
    structured = (
        isinstance(lengths, Sequence)
        and isinstance(num_microbatches, Sequence)
        and isinstance(micro_batch_indices, Sequence)
        and all(isinstance(batch, Sequence) and len(batch) == 1 for batch in micro_batch_indices)
    )
    count = len(lengths) if structured else 0
    steps = len(num_microbatches) if structured else 0
    order = [batch[0] for batch in micro_batch_indices] if structured else []
    valid = (
        shard_valid
        and cp_size == _CP_SIZE
        and count > 0
        and all(type(n) is int and 0 < n <= _CP_SIZE * _MAX_ROWS for n in lengths)
        and all(type(n) is int and n > 0 for n in num_microbatches)
        and sum(num_microbatches) == count
        and (
            num_rollouts is None
            or (
                isinstance(num_rollouts, Sequence)
                and len(num_rollouts) == steps
                # Full-60 has two DP replicas and exactly one sample per microbatch.
                and all(type(r) is int and 0 < r <= 2 * n for r, n in zip(num_rollouts, num_microbatches, strict=True))
            )
        )
        and all(type(i) is int for i in order)
        and sorted(order) == list(range(count))
    )
    # Even optional columns must be present on every replica or absent on all of them.
    invalid, largest, neg_smallest, most_steps, neg_fewest, schema_max, neg_schema_min = ep_max(
        [int(not valid), count, -count, steps, -steps, score_schema, -score_schema]
    )
    if invalid or largest != -neg_smallest or most_steps != -neg_fewest:
        raise ValueError(
            "Full-60 needs matching EP schedules of single-document CP16 microbatches within 256K and aligned rollout rows"
        )
    if schema_max != -neg_schema_min:
        raise ValueError("Full-60 EP replicas disagree on rollout score columns")

    # A compact rollout can span multiple microbatches. Compare the actual global loss
    # divisors independently of step boundaries. Zero marks legacy schedules without counts.
    counts = num_rollouts if num_rollouts is not None else [0] * steps
    maxima = ep_max(
        [
            *num_microbatches,
            *(-n for n in num_microbatches),
            *counts,
            *(-n for n in counts),
            *(_required_rows(lengths[i]) for i in order),
        ]
    )
    if maxima[:steps] != [-n for n in maxima[steps : 2 * steps]]:
        raise ValueError("EP replicas disagree on optimizer step boundaries")
    if maxima[2 * steps : 3 * steps] != [-n for n in maxima[3 * steps : 4 * steps]]:
        raise ValueError("EP replicas disagree on per-step rollout counts")
    slots = [0] * count
    for index, rows in zip(order, maxima[4 * steps :], strict=True):
        slots[index] = _CP_SIZE * max(_MIN_ROWS, 1 << (rows - 1).bit_length())
    return slots
