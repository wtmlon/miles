from argparse import Namespace

import pytest
import torch
import torch.distributed as dist
from tests.ci.ci_register import register_cpu_ci
from tests.fast.dist_utils import init_gloo, run_multiprocess

from miles.backends.training_utils.data.context_parallel import all_gather_with_cp, slice_log_prob_with_cp
from miles.backends.training_utils.loss.hub.advantages import compute_advantages, normalize_advantages
from miles.backends.training_utils.loss.objective import compute_advantages_and_returns
from miles.backends.training_utils.parallel import GroupInfo, ParallelState, set_parallel_state

register_cpu_ci(est_time=80, suite="stage-b-cpu", labels=["algorithm", "precision"])


def _parallel_state(rank: int = 0, world_size: int = 1) -> ParallelState:
    trivial_group = GroupInfo(rank=0, size=1, group=None)
    cp_group = dist.group.WORLD if world_size > 1 else None
    return ParallelState(
        intra_dp=trivial_group,
        intra_dp_cp=GroupInfo(rank=rank, size=world_size, group=cp_group),
        cp=GroupInfo(rank=rank, size=world_size, group=cp_group),
        tp=trivial_group,
        pp=trivial_group,
        ep=trivial_group,
        etp=trivial_group,
        indep_dp=trivial_group,
    )


def _run_ppo_case(rank: int, total_length: int, response_length: int, expected_local_sizes: list[int]) -> None:
    args = Namespace(advantage_estimator="ppo", kl_coef=0.1, gamma=0.0, lambd=0.0, qkv_format="thd")
    full_kl = torch.arange(1, response_length + 1, dtype=torch.float32)
    full_values = torch.zeros(response_length)

    set_parallel_state(_parallel_state(rank=rank, world_size=2))
    local_kl = slice_log_prob_with_cp(full_kl, total_length, response_length)
    local_values = slice_log_prob_with_cp(full_values, total_length, response_length)
    assert local_kl.numel() == expected_local_sizes[rank]

    advantages, returns = compute_advantages(
        args=args,
        kl=[local_kl],
        rewards=[10.0],
        log_probs=[torch.empty_like(local_kl)],
        loss_masks=[torch.ones(response_length)],
        total_lengths=[total_length],
        response_lengths=[response_length],
        max_seq_lens=None,
        values=[local_values],
    )
    cp_advantages = all_gather_with_cp(advantages[0], total_length, response_length)
    cp_returns = all_gather_with_cp(returns[0], total_length, response_length)

    set_parallel_state(_parallel_state())
    baseline_advantages, baseline_returns = compute_advantages(
        args=args,
        kl=[full_kl.clone()],
        rewards=[10.0],
        log_probs=[torch.empty_like(full_kl)],
        loss_masks=[torch.ones(response_length)],
        total_lengths=[total_length],
        response_lengths=[response_length],
        max_seq_lens=None,
        values=[full_values],
    )

    expected = -0.1 * full_kl
    expected[-1] += 10.0
    torch.testing.assert_close(cp_advantages, expected)
    torch.testing.assert_close(cp_returns, expected)
    torch.testing.assert_close(cp_advantages, baseline_advantages[0])
    torch.testing.assert_close(cp_returns, baseline_returns[0])


def _run_ppo_masked_case(rank: int) -> None:
    total_length, response_length = 7, 6
    loss_mask = torch.tensor([1.0, 1.0, 0.0, 0.0, 1.0, 0.0])

    for gamma, lambd in [(0.0, 0.0), (0.9, 0.8)]:
        args = Namespace(advantage_estimator="ppo", kl_coef=0.1, gamma=gamma, lambd=lambd, qkv_format="thd")
        full_kl = torch.arange(1, response_length + 1, dtype=torch.float32)
        full_values = torch.tensor([0.5, -0.3, 0.7, 0.1, -0.2, 0.4])

        set_parallel_state(_parallel_state(rank=rank, world_size=2))
        local_kl = slice_log_prob_with_cp(full_kl, total_length, response_length).clone()
        local_values = slice_log_prob_with_cp(full_values, total_length, response_length).clone()

        advantages, returns = compute_advantages(
            args=args,
            kl=[local_kl],
            rewards=[10.0],
            log_probs=[torch.empty_like(local_kl)],
            loss_masks=[loss_mask.clone()],
            total_lengths=[total_length],
            response_lengths=[response_length],
            values=[local_values],
        )
        cp_advantages = all_gather_with_cp(advantages[0], total_length, response_length)
        cp_returns = all_gather_with_cp(returns[0], total_length, response_length)

        set_parallel_state(_parallel_state())
        baseline_advantages, baseline_returns = compute_advantages(
            args=args,
            kl=[full_kl.clone()],
            rewards=[10.0],
            log_probs=[torch.empty_like(full_kl)],
            loss_masks=[loss_mask.clone()],
            total_lengths=[total_length],
            response_lengths=[response_length],
            values=[full_values.clone()],
        )

        torch.testing.assert_close(cp_advantages, baseline_advantages[0])
        torch.testing.assert_close(cp_returns, baseline_returns[0])
        assert torch.all(cp_advantages[loss_mask == 0] == 0)
        assert torch.all(cp_returns[loss_mask == 0] == 0)

        if gamma == 0.0 and lambd == 0.0:
            # Terminal reward lands on the last trainable token (index 4), and
            # with gamma = 0 each trainable advantage is reward - value.
            expected = torch.zeros(response_length)
            expected[0] = -0.1 * 1.0 - 0.5
            expected[1] = -0.1 * 2.0 - (-0.3)
            expected[4] = -0.1 * 5.0 + 10.0 - (-0.2)
            torch.testing.assert_close(cp_advantages, expected)


def _worker_tail_on_rank_one(rank: int, world_size: int, port: int) -> None:
    init_gloo(rank, world_size, port=port)
    try:
        _run_ppo_case(rank, total_length=7, response_length=6, expected_local_sizes=[2, 4])
    finally:
        dist.destroy_process_group()


def _worker_empty_rank_zero(rank: int, world_size: int, port: int) -> None:
    init_gloo(rank, world_size, port=port)
    try:
        _run_ppo_case(rank, total_length=7, response_length=2, expected_local_sizes=[0, 2])
    finally:
        dist.destroy_process_group()


def _worker_bshd_layout_metadata(rank: int, world_size: int, port: int) -> None:
    init_gloo(rank, world_size, port=port)
    try:
        args = Namespace(
            advantage_estimator="ppo",
            use_rollout_logprobs=False,
            skip_actor_forward_only=False,
            kl_coef=0.1,
            kl_loss_type="k1",
            gamma=0.0,
            lambd=0.0,
            qkv_format="bshd",
            use_opd=False,
            normalize_advantages=False,
        )
        total_lengths = [8, 11]
        response_lengths = [5, 6]
        max_seq_lens = [12, 12]
        rewards = [10.0, 20.0]
        full_log_probs = [
            torch.arange(1, response_length + 1, dtype=torch.float32) for response_length in response_lengths
        ]
        full_ref_log_probs = [torch.zeros_like(log_probs) for log_probs in full_log_probs]
        full_values = [torch.zeros_like(log_probs) for log_probs in full_log_probs]

        set_parallel_state(_parallel_state(rank=rank, world_size=world_size))
        local_log_probs = [
            slice_log_prob_with_cp(log_probs, total_length, response_length, "bshd", max_seq_len)
            for log_probs, total_length, response_length, max_seq_len in zip(
                full_log_probs, total_lengths, response_lengths, max_seq_lens, strict=True
            )
        ]
        local_ref_log_probs = [torch.zeros_like(log_probs) for log_probs in local_log_probs]
        local_values = [torch.zeros_like(log_probs) for log_probs in local_log_probs]
        expected_local_sizes = [[1, 1], [4, 5]][rank]
        assert [tensor.numel() for tensor in local_log_probs] == expected_local_sizes

        rollout_data = {
            "log_probs": local_log_probs,
            "ref_log_probs": local_ref_log_probs,
            "rewards": rewards,
            "values": local_values,
            "response_lengths": response_lengths,
            "loss_masks": [torch.ones(response_length) for response_length in response_lengths],
            "total_lengths": total_lengths,
            "max_seq_lens": max_seq_lens,
        }
        compute_advantages_and_returns(args, rollout_data)
        cp_advantages = [
            all_gather_with_cp(advantage, total_length, response_length, "bshd", max_seq_len)
            for advantage, total_length, response_length, max_seq_len in zip(
                rollout_data["advantages"], total_lengths, response_lengths, max_seq_lens, strict=True
            )
        ]
        cp_returns = [
            all_gather_with_cp(ret, total_length, response_length, "bshd", max_seq_len)
            for ret, total_length, response_length, max_seq_len in zip(
                rollout_data["returns"], total_lengths, response_lengths, max_seq_lens, strict=True
            )
        ]

        set_parallel_state(_parallel_state())
        baseline_data = {
            "log_probs": [tensor.clone() for tensor in full_log_probs],
            "ref_log_probs": [tensor.clone() for tensor in full_ref_log_probs],
            "rewards": rewards,
            "values": [tensor.clone() for tensor in full_values],
            "response_lengths": response_lengths,
            "loss_masks": [torch.ones(response_length) for response_length in response_lengths],
            "total_lengths": total_lengths,
            "max_seq_lens": max_seq_lens,
        }
        compute_advantages_and_returns(args, baseline_data)

        for cp_advantage, cp_return, baseline_advantage, baseline_return in zip(
            cp_advantages,
            cp_returns,
            baseline_data["advantages"],
            baseline_data["returns"],
            strict=True,
        ):
            torch.testing.assert_close(cp_advantage, baseline_advantage)
            torch.testing.assert_close(cp_return, baseline_return)
    finally:
        dist.destroy_process_group()


def _worker_masked_case(rank: int, world_size: int, port: int) -> None:
    init_gloo(rank, world_size, port=port)
    try:
        _run_ppo_masked_case(rank)
    finally:
        dist.destroy_process_group()


def test_ppo_terminal_reward_is_added_to_global_response_tail() -> None:
    run_multiprocess(_worker_tail_on_rank_one)


def test_ppo_terminal_reward_handles_empty_rank_zero_shard() -> None:
    run_multiprocess(_worker_empty_rank_zero)


def test_ppo_bshd_cp_uses_padded_layout_metadata() -> None:
    run_multiprocess(_worker_bshd_layout_metadata)


def test_ppo_masked_gae_matches_single_rank_baseline() -> None:
    run_multiprocess(_worker_masked_case)


def _worker_reused_zero_kl(rank: int, world_size: int, port: int) -> None:
    init_gloo(rank, world_size, port=port)
    try:
        args = Namespace(
            advantage_estimator="grpo",
            use_rollout_logprobs=False,
            skip_actor_forward_only=True,
            kl_coef=0.0,
            kl_loss_type="k1",
            gamma=1.0,
            lambd=0.95,
            qkv_format="thd",
            use_opd=False,
            normalize_advantages=False,
        )
        total_length, response_length = 7, 6
        rollout_data = {
            "rewards": [3.0],
            "response_lengths": [response_length],
            "loss_masks": [torch.ones(response_length)],
            "total_lengths": [total_length],
        }

        set_parallel_state(_parallel_state(rank=rank, world_size=world_size))
        compute_advantages_and_returns(args, rollout_data)
        cp_advantages = all_gather_with_cp(rollout_data["advantages"][0], total_length, response_length)
        cp_returns = all_gather_with_cp(rollout_data["returns"][0], total_length, response_length)

        set_parallel_state(_parallel_state())
        baseline = {
            **rollout_data,
            "log_probs": [torch.zeros(response_length)],
        }
        baseline.pop("advantages")
        baseline.pop("returns")
        args.skip_actor_forward_only = False
        compute_advantages_and_returns(args, baseline)

        torch.testing.assert_close(cp_advantages, baseline["advantages"][0])
        torch.testing.assert_close(cp_returns, baseline["returns"][0])
    finally:
        dist.destroy_process_group()


def test_reused_zero_kl_matches_single_rank_baseline_with_context_parallelism() -> None:
    run_multiprocess(_worker_reused_zero_kl)


def _worker_scheduled_advantages(rank: int, world_size: int, port: int) -> None:
    init_gloo(rank, world_size, port=port)
    try:
        for estimator, gamma in [("ppo", 0.0), ("ppo", 0.9), ("reinforce_plus_plus", 0.9)]:
            args = Namespace(
                advantage_estimator=estimator,
                use_rollout_logprobs=False,
                skip_actor_forward_only=False,
                kl_coef=0.1,
                kl_loss_type="k1",
                gamma=gamma,
                lambd=0.8,
                qkv_format="thd",
                use_opd=False,
                normalize_advantages=False,
            )
            totals, slots = [13, 10, 7], [32, 32, 64]
            masks = [torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0, 0.0]) for _ in totals]
            if estimator == "ppo":
                masks[-1].zero_()
            scores = torch.arange(1.0, 7.0)
            data = dict(
                total_lengths=totals,
                response_lengths=[6] * 3,
                rewards=[10.0, 20.0, 30.0],
                loss_masks=masks,
                log_probs=[scores.clone() for _ in totals],
                ref_log_probs=[torch.zeros(6) for _ in totals],
                values=[scores * 0.5 for _ in totals],
            )
            set_parallel_state(_parallel_state())
            compute_advantages_and_returns(args, data)
            if gamma == 0:
                torch.testing.assert_close(data["returns"][0], torch.tensor([-0.1, 0.0, -0.3, 0.0, 9.5, 0.0]))
            # Independent CP2 oracle: natural logit positions, with chunks of slot/4 rows.
            rows = []
            for total, slot in zip(totals, slots, strict=True):
                chunk = (torch.arange(6) + total - 7) // (slot // 4)
                rows.append((chunk == rank) | (chunk == 3 - rank))
            assert [int(m.sum()) for m in rows] == [[2, 5, 6], [4, 1, 0]][rank]
            local = dict(data, thd_padded_lengths=slots)
            for key in ("log_probs", "ref_log_probs", "values"):
                local[key] = [x[m] for x, m in zip(data[key], rows, strict=True)]
            set_parallel_state(_parallel_state(rank, world_size))
            compute_advantages_and_returns(args, local)
            for key in ("advantages", "returns"):
                for part, full, mask in zip(local[key], data[key], rows, strict=True):
                    torch.testing.assert_close(part, full[mask])

        # Now WORLD represents two DP peers at the same simulated CP16 rank.
        state = _parallel_state()
        state.cp = GroupInfo(rank=1, size=16, group=None)
        state.intra_dp = GroupInfo(rank=rank, size=world_size, group=dist.group.WORLD)
        set_parallel_state(state)
        args = Namespace(qkv_format="thd")

        def whiten(total, values, mask):
            return normalize_advantages(
                args, [values], [mask], [total], [6], thd_padded_lengths=[8192], whiten_group=dist.group.WORLD
            )[0]

        empty = torch.empty(0)
        mask = torch.tensor([0.0, 1.0, 1.0, 0.0, 1.0, 0.0])
        values = torch.tensor([1.0, 2.0, 3.0, 4.0]) if rank else empty
        result = whiten(261 if rank else 71, values, mask)
        torch.testing.assert_close(result, (values - 2) / (2**0.5))
        assert whiten(71, empty, mask).numel() == 0
        with pytest.raises(ValueError, match="global mask sum"):
            whiten(261 if rank else 71, values, torch.zeros(6))
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_scheduled_thd_advantages_and_empty_dp_shards() -> None:
    run_multiprocess(_worker_scheduled_advantages)


@pytest.mark.parametrize("estimator", ["grpo", "gspo"])
def test_scheduled_zero_kl_response_ownership(monkeypatch, estimator):
    from miles.backends.training_utils import parallel

    args = Namespace(
        advantage_estimator=estimator,
        skip_actor_forward_only=True,
        use_rollout_logprobs=False,
        qkv_format="thd",
        use_opd=False,
        normalize_advantages=False,
        kl_coef=0.0,
    )
    for rank in range(16):
        monkeypatch.setattr(parallel, "_parallel_state", _parallel_state(rank, 16))
        data = dict(
            total_lengths=[4098],
            response_lengths=[3001],
            thd_padded_lengths=[131072],
            loss_masks=[torch.ones(3001)],
            rewards=[2.0],
        )
        compute_advantages_and_returns(args, data)
        expected = torch.full((({0: 3000, 1: 1}.get(rank, 0)),), 2.0)
        for key in ("advantages", "returns"):
            torch.testing.assert_close(data[key][0], expected)
