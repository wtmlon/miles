from argparse import Namespace
from collections.abc import Sequence

import torch
import torch.distributed as dist

from miles.backends.training_utils.data.context_parallel import get_local_response_loss_masks
from miles.backends.training_utils.loss.hub.math_utils import (
    get_advantages_and_returns_batch,
    get_grpo_returns,
    get_reinforce_plus_plus_baseline_advantages,
    get_reinforce_plus_plus_returns,
)
from miles.backends.training_utils.parallel import get_parallel_state
from miles.utils.distributed_utils import distributed_masked_whiten


def compute_advantages(
    args: Namespace,
    kl: list[torch.Tensor],
    rewards: list[float],
    log_probs: list[torch.Tensor],
    loss_masks: list[torch.Tensor],
    total_lengths: list[int],
    response_lengths: list[int],
    values: list[torch.Tensor] | None = None,
    max_seq_lens: list[int] | None = None,
    *,
    thd_padded_lengths: Sequence[int] | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Dispatch to the configured advantage estimator.

    Shape symbols:
        `B`: Number of samples in the current local batch.
        `T_i`: Prompt-plus-response length of sample `i`, excluding BSHD padding.
        `R_i`: Full response length of sample `i` before CP splitting.
        `C_i`: Number of response-aligned positions of sample `i` stored on this CP rank; prompt and padding positions are excluded.
        `P_i`: Padded sequence length of sample `i` used by BSHD CP splitting.

    Args:
        args: `Namespace`; no tensor shape.
        kl: List length `B`; `kl[i]` has shape `[C_i]`.
        rewards: List length `B`; `rewards[i]` is a scalar.
        log_probs: `None` or list length `B`; `log_probs[i]` has shape `[C_i]`.
        loss_masks: List length `B`; `loss_masks[i]` has shape `[R_i]`.
        total_lengths: List length `B`; `total_lengths[i] = T_i`.
        response_lengths: List length `B`; `response_lengths[i] = R_i`.
        values: `None` or list length `B`; `values[i]` has shape `[C_i]`. PPO requires this input.
        max_seq_lens: `None` or list length `B`; `max_seq_lens[i] = P_i`. Required for BSHD with CP.

    `C_i = R_i` when CP size is 1. With CP size greater than 1, `0 <= C_i <= R_i`; `C_i` can be zero and can differ across ranks. THD partitions the scheduled slot in `thd_padded_lengths` if present, otherwise `T_i`, while BSHD partitions the padded maximum sequence length, so the two formats do not guarantee the same `C_i`.

    Returns:
        `advantages`: List length `B`; `advantages[i]` has shape `[C_i]`.
        `returns`: List length `B`; `returns[i]` has shape `[C_i]`.
    """
    if args.advantage_estimator in ["grpo", "gspo"]:
        rewards = torch.tensor(rewards, dtype=torch.float32, device=kl[0].device)
        returns = get_grpo_returns(rewards, kl)
        # TODO: is the copy necessary?
        advantages = [r for r in returns]

    elif args.advantage_estimator == "ppo":
        terminal_rewards = rewards
        token_rewards = []
        kl_coef = -args.kl_coef
        for k in kl:
            k *= kl_coef
            token_rewards.append(k)
        advantages, returns = get_advantages_and_returns_batch(
            total_lengths=total_lengths,
            response_lengths=response_lengths,
            values_list=values,
            rewards_list=token_rewards,
            terminal_rewards=terminal_rewards,
            qkv_format=args.qkv_format,
            max_seq_lens=max_seq_lens,
            loss_masks=loss_masks,
            gamma=args.gamma,
            thd_padded_lengths=thd_padded_lengths,
            lambd=args.lambd,
        )

    elif args.advantage_estimator == "reinforce_plus_plus":
        rewards = torch.tensor(rewards, dtype=torch.float32, device=kl[0].device)
        returns = get_reinforce_plus_plus_returns(
            rewards=rewards,
            kl=kl,
            loss_masks=loss_masks,
            response_lengths=response_lengths,
            total_lengths=total_lengths,
            kl_coef=args.kl_coef,
            gamma=args.gamma,
            thd_padded_lengths=thd_padded_lengths,
        )
        advantages = [r for r in returns]

    elif args.advantage_estimator == "reinforce_plus_plus_baseline":
        rewards = torch.tensor(rewards, dtype=torch.float32, device=kl[0].device)
        advantages = get_reinforce_plus_plus_baseline_advantages(
            rewards=rewards,
            kl=kl,
            loss_masks=loss_masks,
            kl_coef=args.kl_coef,
        )
        returns = advantages

    else:
        raise NotImplementedError(f"advantage_estimator {args.advantage_estimator} is not supported. ")

    return advantages, returns


def normalize_advantages(
    args: Namespace,
    advantages: list[torch.Tensor],
    loss_masks: list[torch.Tensor],
    total_lengths: list[int],
    response_lengths: list[int],
    max_seq_lens: list[int] | None = None,
    *,
    thd_padded_lengths: Sequence[int] | None = None,
    whiten_group: dist.ProcessGroup | Sequence[dist.ProcessGroup] | None = None,
) -> list[torch.Tensor]:
    """Whiten advantages across the DP x CP group using `loss_masks` for weighting.

    Each CP rank holds a different slice of every response, so the statistics
    must span the CP ranks too, or one sample's slices are whitened with
    different means. Under CP > 1 even a rank without local response rows
    contributes to the group's statistics (with zero weight). Output shapes
    match `advantages`. `whiten_group` is the group, or inner-to-outer groups,
    the statistics reduce over; None is the effective DP x CP groups, whose
    backend reduces device tensors (a caller with host-resident advantages
    passes the gloo groups).
    """
    num_samples = len(advantages)
    assert len(loss_masks) == num_samples
    assert len(total_lengths) == num_samples
    assert len(response_lengths) == num_samples
    if max_seq_lens is not None:
        assert len(max_seq_lens) == num_samples

    parallel_state = get_parallel_state()
    all_advs = torch.cat(advantages)
    local_masks = get_local_response_loss_masks(
        total_lengths,
        response_lengths,
        loss_masks,
        args.qkv_format,
        max_seq_lens,
        thd_padded_lengths=thd_padded_lengths,
    )
    all_masks = torch.cat(local_masks)
    assert (
        all_advs.size() == all_masks.size()
    ), f"Shape mismatch before whitening: advantages {all_advs.size()}, masks {all_masks.size()}"
    whitened_advs_flat = distributed_masked_whiten(
        all_advs,
        all_masks,
        process_group=parallel_state.effective_dp_cp.groups_inner_to_outer if whiten_group is None else whiten_group,
        shift_mean=True,
    )
    chunk_lengths = [chunk.size(0) for chunk in advantages]
    return list(torch.split(whitened_advs_flat, chunk_lengths))
