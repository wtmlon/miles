"""A THD row budget pads each micro batch to agreed rows and re-splits a dynamic schedule over capacity."""

from types import SimpleNamespace

import pytest
import torch

from miles.backends.training_utils.data import context_parallel
from miles.backends.training_utils.data import rollout as data_utils
from miles.backends.training_utils.parallel import GroupInfo, ParallelState

BUDGET = data_utils.ThdRowBudget(multiple=256, minimum=512, capacity=1024)


def _parallel_state(cp_size: int = 1, cp_rank: int = 0) -> ParallelState:
    group = GroupInfo(rank=0, size=1, group=None)
    cp_group = GroupInfo(rank=cp_rank, size=cp_size, group=None)
    return ParallelState(
        intra_dp=group,
        intra_dp_cp=cp_group,
        cp=cp_group,
        tp=group,
        pp=group,
        ep=group,
        etp=group,
        indep_dp=group,
    )


@pytest.fixture
def single_rank(monkeypatch: pytest.MonkeyPatch):
    def use(state: ParallelState) -> None:
        monkeypatch.setattr(data_utils, "get_parallel_state", lambda: state)
        monkeypatch.setattr(context_parallel, "get_parallel_state", lambda: state)

    monkeypatch.setattr(data_utils.current_platform, "current_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(
        data_utils.GeneralPGUtil,
        "create",
        staticmethod(lambda group: SimpleNamespace(all_reduce=lambda *a, **k: None)),
    )
    use(_parallel_state())
    return use


def _args(*, dynamic: bool) -> SimpleNamespace:
    return SimpleNamespace(
        multimodal_token_space_processing=False,
        qkv_format="thd",
        allgather_cp=False,
        data_pad_size_multiplier=128,
        use_dynamic_global_batch_size=False,
        use_dynamic_batch_size=dynamic,
        max_tokens_per_gpu=2000,
        backend=SimpleNamespace(global_batch_size=4, micro_batch_size=4),
    )


def _rollout(lengths):
    return {"tokens": [torch.arange(1, n + 1) for n in lengths], "total_lengths": list(lengths)}


def test_budget_rounds_up_to_mok_geometry() -> None:
    assert BUDGET.rows(1) == 512
    assert BUDGET.rows(600) == 768
    # Zigzag CP pads each sample to 2 * cp chunks before the pack pad.
    assert data_utils.thd_packed_rows([13, 5], cp_size=2, pad_size=128) == 128


@pytest.mark.parametrize("cp_size", [1, 2])
def test_get_batch_appends_tail_pad_document(single_rank, cp_size: int) -> None:
    lengths = [13, 5]
    rollout = _rollout(lengths)
    rollout.update(loss_masks=[torch.ones(4, dtype=torch.int), torch.ones(2, dtype=torch.int)])
    rollout.update(response_lengths=[4, 2])
    valid = 0
    for cp_rank in range(cp_size):
        single_rank(_parallel_state(cp_size, cp_rank))
        iterator = data_utils.DataIterator(rollout, micro_batch_size=2)
        iterator.thd_local_rows = [512]
        batch = data_utils.get_batch(iterator, ["tokens", "loss_masks", "total_lengths", "response_lengths"])
        assert batch["tokens"].shape == batch["padding_mask"].shape == batch["input_loss_masks"].shape == (1, 512)
        # Samples keep their natural layout; one tail document takes the budget's extra rows.
        assert len(batch["cu_seqlens_host"]) == len(lengths) + 2
        assert batch["cu_seqlens_host"][-1] == 512 * cp_size
        assert not (batch["tokens"][~batch["padding_mask"]] == 0).any()
        assert (batch["tokens"][batch["padding_mask"]] == 0).all()
        valid += int((~batch["padding_mask"]).sum())
    assert valid == sum(lengths)


def test_dynamic_schedule_resplits_over_capacity(single_rank) -> None:
    rollout = _rollout([300] * 4)
    iterators, num_microbatches = data_utils.get_data_iterator(
        _args(dynamic=True), None, rollout, thd_row_budget=BUDGET
    )
    # One micro batch packs 1280 rows, over the 1024 capacity; two pack 640 rows, budgeted to 768.
    assert num_microbatches == [2]
    assert iterators[0].thd_local_rows == [768, 768]


def test_fixed_schedule_over_capacity_raises(single_rank) -> None:
    with pytest.raises(ValueError, match="capacity 1024"):
        data_utils.get_data_iterator(_args(dynamic=False), None, _rollout([300] * 4), thd_row_budget=BUDGET)
