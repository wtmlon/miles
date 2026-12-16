from argparse import Namespace

import torch
import torch.distributed as dist
from tests.fast.dist_utils import init_gloo, run_multiprocess

from miles.backends.training_utils.data.context_parallel import slice_log_prob_with_cp
from miles.backends.training_utils.parallel import GroupInfo, ParallelState, set_parallel_state

# Full-60 MoK packs each sample into a slot longer than the sample; CP chunks follow the slot.
_TOTAL, _RESPONSE, _SLOT = 71, 26, 128


def _parallel_state(rank: int, world_size: int) -> ParallelState:
    trivial = GroupInfo(rank=0, size=1, group=None)
    cp = GroupInfo(rank=rank, size=world_size, group=dist.group.WORLD)
    return ParallelState(
        intra_dp=trivial, intra_dp_cp=cp, cp=cp, tp=trivial, pp=trivial, ep=trivial, etp=trivial, indep_dp=trivial
    )


def _weights_are_the_gathered_train_log_probs(args, train_log_probs, rollout_log_probs, loss_masks):
    assert [len(t) for t in train_log_probs] == [_RESPONSE]
    assert torch.equal(train_log_probs[0], torch.arange(_RESPONSE, dtype=torch.float32))
    return [t.detach().clone() for t in train_log_probs], loss_masks, {}


def _run(rank: int, world_size: int, port: int) -> None:
    init_gloo(rank, world_size, port=port)
    from examples.infra_features.train_infer_mismatch_helper import mis

    mis.compute_mis_weights = _weights_are_the_gathered_train_log_probs
    set_parallel_state(_parallel_state(rank, world_size))
    full = torch.arange(_RESPONSE, dtype=torch.float32)
    local = slice_log_prob_with_cp(full, _TOTAL, _RESPONSE, thd_padded_length=_SLOT)
    pg_loss = torch.ones_like(local)
    out, _, _ = mis.compute_mis_weights_with_cp(
        Namespace(qkv_format="thd"),
        pg_loss=pg_loss,
        train_log_probs=[local],
        rollout_log_probs=[local.clone()],
        loss_masks=[torch.ones(_RESPONSE)],
        total_lengths=[_TOTAL],
        response_lengths=[_RESPONSE],
        thd_padded_lengths=[_SLOT],
    )
    assert torch.equal(out, local)
    dist.destroy_process_group()


def test_mis_gathers_and_reslices_log_probs_on_the_slot_layout():
    """Run 12 died here: MIS gathered slot-sliced log-probs with the bare-length zigzag offsets
    (context_parallel.py:377). Gather then re-slice must round-trip on the slot layout."""
    run_multiprocess(_run, world_size=2)
