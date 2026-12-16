from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from miles.backends.training_utils.data import context_parallel, rollout
from miles.backends.training_utils.data.ernie55_mok import plan_ernie55_mok_slots, use_full60_mok_schedule
from miles.utils.object_store import ObjectStoreGetResult


@pytest.fixture
def ep(monkeypatch):
    group = object()
    state = SimpleNamespace(
        cp=SimpleNamespace(rank=0, size=16),
        ep=SimpleNamespace(group=group),
        tp=SimpleNamespace(size=1),
        effective_dp=SimpleNamespace(rank=0),
        vpp_size=1,
    )
    monkeypatch.setattr(rollout.current_platform, "current_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(rollout, "get_parallel_state", lambda: state)
    monkeypatch.setattr(context_parallel, "get_parallel_state", lambda: state)
    return group


def test_ep_schedule_precedes_response_slicing_and_survives_iterator_reset(monkeypatch, ep):
    calls = []

    def reduce(tensor, op, group):
        assert group is ep and op == dist.ReduceOp.MAX
        calls.append(tensor.tolist())
        if len(calls) == 2:
            # Peer executes 67421, 71, 262144 tokens, in that order.
            tensor.copy_(torch.maximum(tensor, torch.tensor([1, 2, -1, -2, 0, 0, 0, 0, 4352, 256, 16384])))

    monkeypatch.setattr(dist, "all_reduce", reduce)
    args = SimpleNamespace(
        qkv_format="thd",
        allgather_cp=False,
        multimodal_token_space_processing=False,
        enable_witness=False,
        true_on_policy_mode=False,
        use_dynamic_global_batch_size=False,
    )
    lengths = [71, 4097, 9517]
    data = dict(
        total_lengths=lengths,
        response_lengths=[26, 3000, 4101],
        tokens=[list(range(n)) for n in lengths],
        loss_masks=[[1] * n for n in (26, 3000, 4101)],
        micro_batch_indices=[[1], [0], [2]],
        num_microbatches=[1, 2],
        rollout_log_probs=[list(range(n)) for n in (26, 3000, 4101)],
    )
    rollout.prepare_rollout_data(args, data, plan_full60_mok=True)
    assert data["thd_padded_lengths"] == [8192, 131072, 262144]
    assert data["total_lengths"] == [71, 4097, 9517]
    assert calls == [[0, 3, -3, 2, -2, 1, -1], [1, 2, -1, -2, 0, 0, 0, 0, 512, 256, 768]]
    (iterator,), counts = rollout.get_data_iterator(args, None, data)
    assert counts == [1, 2]
    keys = ["tokens", "total_lengths", "response_lengths", "loss_masks", "rollout_log_probs"]
    with pytest.raises(ValueError, match="override"):
        rollout.get_batch(iterator, keys, thd_padded_lengths=[8192])
    for _ in range(2):
        iterator.reset()
        for slot, scored in [(131072, 3000), (8192, 26), (262144, 2777)]:
            batch = rollout.get_batch(iterator, keys)
            assert batch["cu_seqlens_host"] == (0, slot)
            assert batch["thd_padded_lengths"] == (slot,)
            assert batch["tokens"].shape[-1] == slot // 16
            torch.testing.assert_close(batch["rollout_log_probs"][0], torch.arange(scored, dtype=torch.float32))
    assert len(calls) == 2


@pytest.mark.parametrize("lengths,order", [([0], [[0]]), ([262145], [[0]]), ([5, 9], [[0, 1]]), ([5, 9], [[0], [0]])])
def test_invalid_schedule_stops_at_fixed_shape_collective(monkeypatch, ep, lengths, order):
    calls = []
    monkeypatch.setattr(dist, "all_reduce", lambda tensor, **kwargs: calls.append(tensor.tolist()))
    with pytest.raises(ValueError, match="matching EP schedules"):
        plan_ernie55_mok_slots(lengths, order, [len(order)], ep_group=ep, cp_size=16)
    assert len(calls) == 1 and calls[0][0] == 1


@pytest.mark.parametrize("peer", [[1, 3, -3, 2, -2], [0, 4, -4, 2, -2], [0, 3, -3, 1, -1]])
def test_remote_invalid_or_different_shape_blocks_second_collective(monkeypatch, ep, peer):
    def reduce(tensor, **kwargs):
        assert tensor.numel() == 7
        tensor.copy_(torch.maximum(tensor, torch.tensor([*peer, 0, 0])))

    monkeypatch.setattr(dist, "all_reduce", reduce)
    with pytest.raises(ValueError, match="matching EP schedules"):
        plan_ernie55_mok_slots([1, 2, 3], [[0], [1], [2]], [1, 2], ep_group=ep, cp_size=16)


def _reference_slot(length: int, ep_max_rows: int) -> int:
    # Full-60 pack layout: two mirrored 128-row chunks per CP rank, power-of-two MoK workspace of 512..16384 rows.
    half = max(-(-length // 32), 128)
    assert 2 * -(-half // 128) * 128 <= ep_max_rows <= 16384
    return 16 * max(512, 1 << (ep_max_rows - 1).bit_length())


def test_slots_match_full60_pack_layout(monkeypatch, ep):
    lengths = [262144, 4097, 67421, 71, 9517, 4096, 4098, 131072, 131073, 1]
    monkeypatch.setattr(dist, "all_reduce", lambda tensor, **kwargs: None)
    slots = plan_ernie55_mok_slots(
        lengths, [[i] for i in range(len(lengths))], [len(lengths)], ep_group=ep, cp_size=16
    )
    rows = [2 * -(-max(-(-n // 32), 128) // 128) * 128 for n in lengths]
    assert slots == [_reference_slot(n, r) for n, r in zip(lengths, rows, strict=True)]
    assert slots[:5] == [262144, 8192, 131072, 8192, 16384]


def _ceil_div(n: int, d: int) -> int:
    return (n + d - 1) // d


@dataclass(frozen=True)
class _ReferencePackPlan:
    cp_size: int = 16
    chunk_multiple: int = 128
    min_chunk_rows: int = 128
    min_local_rows: int = 512
    max_local_rows: int = 16384

    def required_local_rows(self, length: int) -> int:
        """Call per microbatch; the EP MAX is over this number at the same schedule ordinal."""
        if not 0 < length <= self.cp_size * self.max_local_rows:
            raise ValueError(f"input length {length} is outside the Full-60 context")
        half_rows = max(_ceil_div(length, 2 * self.cp_size), self.min_chunk_rows)
        return 2 * _ceil_div(half_rows, self.chunk_multiple) * self.chunk_multiple

    def padded_length(self, length: int, *, ep_max_local_rows: int) -> int:
        """Pad the sample tail, keeping original lengths for loss and policy log-probs."""
        required = self.required_local_rows(length)
        if not required <= ep_max_local_rows <= self.max_local_rows:
            raise ValueError("invalid EP maximum local rows for this sample")
        rows = max(self.min_local_rows, 1 << (ep_max_local_rows - 1).bit_length())
        if rows > self.max_local_rows or rows % (2 * self.chunk_multiple) or rows < 2 * self.min_chunk_rows:
            raise ValueError("the padded MoK workspace violates ERNIE chunk or capacity constraints")
        return self.cp_size * rows

    def ranges(self, padded_length: int, cp_rank: int) -> tuple[tuple[int, int], tuple[int, int]]:
        """Natural token/route positions kept by this CP rank, including its masked tail padding."""
        if not 0 <= cp_rank < self.cp_size:
            raise ValueError("invalid CP rank")
        half, remainder = divmod(padded_length, 2 * self.cp_size)
        if remainder or half % self.chunk_multiple or not self.min_local_rows <= 2 * half <= self.max_local_rows:
            raise ValueError("invalid padded length for the Full-60 single-document zigzag")
        peer = 2 * self.cp_size - cp_rank - 1
        return (cp_rank * half, (cp_rank + 1) * half), (peer * half, (peer + 1) * half)


def test_pack_plan_layout_matches_the_production_slots_and_cp_ranges(monkeypatch, ep):
    """The reference Full-60 pack plan is the layout the formal path is supposed to carry into the
    token packer and the response/R3 slicing, but Miles computes its slots and CP ranges itself and
    the helper above re-derives the formula inline. Nothing pins the two together, so pin them:
    for every planned length the production slot and all 16 CP chunk ranges -- masked tail padding
    included -- must equal what the plan says, or the plan would describe a packing nobody runs.
    """
    plan = _ReferencePackPlan()

    # Chunk edges, the 512-row floor, both sides of a power-of-two boundary, and the 256k maximum.
    lengths = [1, 71, 4096, 4097, 9517, 67421, 131072, 131073, 262144]
    monkeypatch.setattr(dist, "all_reduce", lambda tensor, **kwargs: None)
    slots = plan_ernie55_mok_slots(
        lengths, [[i] for i in range(len(lengths))], [len(lengths)], ep_group=ep, cp_size=16
    )

    for length, slot in zip(lengths, slots, strict=True):
        rows = plan.required_local_rows(length)
        assert slot == plan.padded_length(length, ep_max_local_rows=rows)
        for cp_rank in range(16):
            _, chunks_offset, _, _ = context_parallel.get_logits_and_tokens_offset_with_cp(
                length, 1, "thd", cp_rank=cp_rank, cp_size=16, thd_padded_length=slot
            )
            assert tuple(tuple(c) for c in chunks_offset) == plan.ranges(slot, cp_rank)


def test_ep_vote_rows_follow_the_plan_and_the_slot_takes_the_peer_maximum(monkeypatch, ep):
    """Agreeing with the plan on one rank is not enough. The EP MAX is taken over
    `required_local_rows` at the same schedule ordinal, so the number Miles *votes* has to be the
    plan's row count, and the slot it derives once a peer votes higher has to be the plan's
    `padded_length` for that maximum. A rank voting its own rows on a different scale would still
    match the plan locally while padding every peer's sample at that ordinal wrong.
    """
    plan = _ReferencePackPlan()
    lengths = [71, 4097, 9517]
    order = [[2], [0], [1]]  # execution order runs 9517, 71, 4097
    executed = [microbatch[0] for microbatch in order]
    # The peer's 4352-row document sits at ordinal 1, where this rank holds its shortest sample.
    peer_rows = [0, 4352, 128]
    voted = []

    def reduce(tensor, **kwargs):
        voted.append(tensor.tolist())
        if len(voted) == 2:  # the schedule vote ends with the rows of each executed ordinal
            tensor[-len(lengths) :] = torch.maximum(tensor[-len(lengths) :], torch.tensor(peer_rows))

    monkeypatch.setattr(dist, "all_reduce", reduce)
    slots = plan_ernie55_mok_slots(lengths, order, [len(lengths)], ep_group=ep, cp_size=16)

    own = voted[1][-len(lengths) :]
    assert own == [plan.required_local_rows(lengths[sample]) for sample in executed]
    maxima = [max(rows, peer) for rows, peer in zip(own, peer_rows, strict=True)]
    assert maxima != own  # otherwise the peer side of the MAX would go untested
    for ordinal, sample in enumerate(executed):
        assert slots[sample] == plan.padded_length(lengths[sample], ep_max_local_rows=maxima[ordinal])
    assert slots == [131072, 8192, 16384]


def test_slots_take_ep_max_at_same_ordinal(monkeypatch, ep):
    calls = []

    def reduce(tensor, **kwargs):
        calls.append(tensor.numel())
        if len(calls) == 2:
            tensor[-2:] = torch.maximum(tensor[-2:], torch.tensor([4352, 256]))

    monkeypatch.setattr(dist, "all_reduce", reduce)
    slots = plan_ernie55_mok_slots([4097, 71], [[1], [0]], [2], ep_group=ep, cp_size=16)
    # Execution order runs sample 1 first, so the peer's 4352 rows pad sample 1, not sample 0.
    assert slots == [_reference_slot(4097, 512), _reference_slot(71, 4352)] == [8192, 131072]
    assert calls == [7, 6]


@pytest.mark.parametrize(
    "total,response,ep_max_rows",
    [(9517, 4101, 912), (262144, 131072, 16384), (4097, 4096, 4352), (71, 1, 256), (131073, 65000, 8448)],
)
def test_padded_cp16_scores_each_response_token_once(total, response, ep_max_rows):
    slot = _reference_slot(total, ep_max_rows)
    half = slot // 32
    # The logit predicting token t sits at t - 1, even when t belongs to another chunk.
    lo, hi = total - response - 1, total - 1
    scored = []
    for rank in range(16):
        _, _, logits_offset, _ = context_parallel.get_logits_and_tokens_offset_with_cp(
            total, response, "thd", cp_rank=rank, cp_size=16, thd_padded_length=slot
        )
        owned = [(rank * half, (rank + 1) * half), ((31 - rank) * half, (32 - rank) * half)]
        for (start, end), (own_start, own_end) in zip(logits_offset, owned, strict=True):
            assert start == end or own_start <= start <= end <= own_end
            scored.extend(range(start, end))
    assert sorted(scored) == list(range(lo, hi))


def test_local_rows_and_loss_masks_share_one_cp_padding(monkeypatch, ep):
    state = rollout.get_parallel_state()
    lengths, responses = [9517, 71, 67421], [4101, 26, 300]
    monkeypatch.setattr(dist, "all_reduce", lambda tensor, **kwargs: None)
    slots = plan_ernie55_mok_slots(
        lengths, [[i] for i in range(len(lengths))], [len(lengths)], ep_group=ep, cp_size=16
    )
    starts = [0]
    for slot in slots:
        starts.append(starts[-1] + slot // 16)
    tokens = [torch.arange(n) for n in lengths]
    masks = [torch.ones(n) for n in responses]
    scored = [[] for _ in lengths]
    for rank in range(16):
        state.cp.rank = rank
        local_rows = list(
            context_parallel.iter_local_response_rows(
                starts[-1],
                unconcat_tokens=tokens,
                total_lengths=lengths,
                response_lengths=responses,
                qkv_format="thd",
                allgather_cp=False,
                include_response_indices=True,
                thd_padded_lengths=slots,
            )
        )
        local_masks = context_parallel.get_local_response_loss_masks(
            lengths, responses, masks, "thd", thd_padded_lengths=slots
        )
        for i, (sample, mask) in enumerate(zip(local_rows, local_masks, strict=True)):
            # Each run stays inside its own sample's padded slot, and the loss mask
            # is sliced to exactly the log-prob rows this rank holds.
            assert all(starts[i] <= a <= b <= starts[i + 1] for a, b in sample.row_ranges)
            assert mask.numel() == sum(b - a for a, b in sample.row_ranges) == sample.tokens.numel()
            prompt = lengths[i] - responses[i]
            assert sample.tokens.tolist() == [prompt + j for j in sample.response_indices]
            scored[i].extend(sample.response_indices)
    for indices, response in zip(scored, responses, strict=True):
        assert sorted(indices) == list(range(response))


@pytest.mark.parametrize("length,ep_max_rows", [(71, 256), (9517, 912), (67421, 4352), (262144, 16384)])
def test_cp_chunks_tile_the_planned_slot_exactly_once(length, ep_max_rows):
    slot = _reference_slot(length, ep_max_rows)
    half = slot // 32
    covered = []
    for rank in range(16):
        chunk_size, chunks_offset, _, tokens_offset = context_parallel.get_logits_and_tokens_offset_with_cp(
            length, 1, "thd", cp_rank=rank, cp_size=16, thd_padded_length=slot
        )
        assert chunk_size == half
        assert chunks_offset == ((rank * half, (rank + 1) * half), ((31 - rank) * half, (32 - rank) * half))
        # Row ownership covers the padded tail; the scored tokens never come from it.
        assert all(end <= length for _, end in tokens_offset)
        covered.extend(index for start, end in chunks_offset for index in range(start, end))
    assert sorted(covered) == list(range(slot))


def test_rollout_log_probs_loss_masks_and_local_rows_agree_per_rank(monkeypatch, ep):
    """The last pairing of the one-CP-padding chain: what the rollout sent, what the trainer masks
    and what this rank actually holds must be the same number of rows on every rank."""
    state = rollout.get_parallel_state()
    lengths, responses = [9517, 71, 67421], [4101, 26, 300]
    monkeypatch.setattr(dist, "all_reduce", lambda tensor, **kwargs: None)
    slots = plan_ernie55_mok_slots(
        lengths, [[i] for i in range(len(lengths))], [len(lengths)], ep_group=ep, cp_size=16
    )
    rollout_log_probs = [torch.rand(n) for n in responses]
    tokens = [torch.arange(n) for n in lengths]
    masks = [torch.ones(n) for n in responses]
    total_rows = sum(slot // 16 for slot in slots)
    gathered = [{} for _ in lengths]
    for rank in range(16):
        state.cp.rank = rank
        local_rows = list(
            context_parallel.iter_local_response_rows(
                total_rows,
                unconcat_tokens=tokens,
                total_lengths=lengths,
                response_lengths=responses,
                qkv_format="thd",
                allgather_cp=False,
                include_response_indices=True,
                thd_padded_lengths=slots,
            )
        )
        local_masks = context_parallel.get_local_response_loss_masks(
            lengths, responses, masks, "thd", thd_padded_lengths=slots
        )
        for i, (sample, mask) in enumerate(zip(local_rows, local_masks, strict=True)):
            sliced = context_parallel.slice_log_prob_with_cp(
                rollout_log_probs[i], lengths[i], responses[i], thd_padded_length=slots[i]
            )
            assert sliced.numel() == mask.numel() == sample.tokens.numel()
            gathered[i][rank] = sliced
    for i, chunks in enumerate(gathered):
        restored = context_parallel.assemble_log_prob_from_cp(
            chunks, lengths[i], responses[i], 16, thd_padded_length=slots[i]
        )
        torch.testing.assert_close(restored, rollout_log_probs[i])


def test_each_scored_log_prob_replays_a_route_row_this_rank_holds(monkeypatch, ep):
    """Closing the chain: the rows a rank replays R3 from are the rows it scores log-probs on.
    The local block is indexed by position, so the row's place in it, not its global id, is
    what the kernel reads — a correct row at the wrong position is the failure to catch."""
    import numpy as np

    from miles.backends.training_utils.replay.data import _local_inline_block

    state = rollout.get_parallel_state()
    lengths, responses = [9517, 71], [4101, 26]
    monkeypatch.setattr(dist, "all_reduce", lambda tensor, **kwargs: None)
    slots = plan_ernie55_mok_slots(
        lengths, [[i] for i in range(len(lengths))], [len(lengths)], ep_group=ep, cp_size=16
    )
    layers, topk = 4, 8
    for length, response, slot in zip(lengths, responses, slots, strict=True):
        # Row r of every stream carries r, so a misplaced local row shows up as a wrong id.
        routes = np.ascontiguousarray(
            np.broadcast_to(np.arange(slot, dtype=np.int16)[:, None, None], (slot, layers, topk))
        )
        log_probs = torch.rand(response)
        for rank in range(16):
            state.cp.rank = rank
            _, chunks_offset, logits_offset, _ = context_parallel.get_logits_and_tokens_offset_with_cp(
                length, response, "thd", cp_rank=rank, cp_size=16, thd_padded_length=slot
            )
            local = _local_inline_block(routes, chunks_offset, (1, 3))
            owned = {
                row: position
                for position, row in enumerate([row for start, end in chunks_offset for row in range(start, end)])
            }
            scored = [row for start, end in logits_offset for row in range(start, end)]
            assert all(row in owned for row in scored), "a scored logit has no local route row"
            positions = [owned[row] for row in scored]
            assert local[positions, 0, 0].tolist() == scored
            sliced = context_parallel.slice_log_prob_with_cp(log_probs, length, response, thd_padded_length=slot)
            assert sliced.numel() == len(scored)


@pytest.mark.parametrize("length,ep_max_rows", [(71, 256), (9517, 912), (67421, 4352)])
def test_cp_split_routes_reassemble_into_the_original_stream(length, ep_max_rows):
    """Per-rank blocks are only right if the sixteen of them put the stream back together:
    every recorded row once and in place, and the padded tail reading -1 rather than a
    stale route a rank happened to hold."""
    import numpy as np

    from miles.backends.training_utils.replay.data import _local_inline_block

    slot = _reference_slot(length, ep_max_rows)
    layers, topk = 4, 8
    rows = length - 1  # R3 records one route row per predicted token, never the padded tail.
    # int32, not the int16 the shorter fixtures use: a row id past 32767 must stay itself.
    routes = np.ascontiguousarray(
        np.broadcast_to(np.arange(rows, dtype=np.int32)[:, None, None], (rows, layers, topk))
    )
    # -2 marks a row no rank claimed; it survives into the comparison below.
    restored = torch.full((slot, 2, topk), -2, dtype=torch.int32)
    for rank in range(16):
        _, chunks_offset, _, _ = context_parallel.get_logits_and_tokens_offset_with_cp(
            length, 1, "thd", cp_rank=rank, cp_size=16, thd_padded_length=slot
        )
        owned = [row for start, end in chunks_offset for row in range(start, end)]
        restored[owned] = _local_inline_block(routes, chunks_offset, (1, 3))
    ids = torch.arange(slot, dtype=torch.int32)
    expected = torch.where(ids < rows, ids, torch.tensor(-1, dtype=torch.int32))
    torch.testing.assert_close(restored, expected[:, None, None].expand(slot, 2, topk).contiguous())


@pytest.mark.parametrize(
    "total,ep_max_rows,first_logit",
    [(9517, 912, 0), (9517, 912, 511), (9517, 912, 512), (9517, 912, 8192), (9517, 912, 9216), (67421, 4352, 65536)],
)
def test_log_probs_starting_on_a_chunk_boundary_reassemble_exactly(ep, total, ep_max_rows, first_logit):
    """An off-by-one between ranks shows up where the response's first logit (row prompt - 1) lands:
    at the very start, just before and on a chunk's first row, and at the zigzag fold."""
    state = rollout.get_parallel_state()
    slot = _reference_slot(total, ep_max_rows)
    response = total - 1 - first_logit
    log_probs = torch.arange(response, dtype=torch.float32)
    chunks = {}
    for rank in range(16):
        state.cp.rank = rank
        chunks[rank] = context_parallel.slice_log_prob_with_cp(log_probs, total, response, thd_padded_length=slot)
    assert sum(chunk.numel() for chunk in chunks.values()) == response
    restored = context_parallel.assemble_log_prob_from_cp(chunks, total, response, 16, thd_padded_length=slot)
    torch.testing.assert_close(restored, log_probs)


def test_local_loss_mask_entries_weight_the_log_prob_they_sit_beside(monkeypatch, ep):
    """Equal counts are not enough: the loss multiplies mask and log-prob element by element, so
    each local mask entry must belong to the same response position as the local log-prob."""
    state = rollout.get_parallel_state()
    lengths, responses = [9517, 71, 67421], [4101, 26, 300]
    monkeypatch.setattr(dist, "all_reduce", lambda tensor, **kwargs: None)
    slots = plan_ernie55_mok_slots(
        lengths, [[i] for i in range(len(lengths))], [len(lengths)], ep_group=ep, cp_size=16
    )
    tool_rows = [torch.ones(n) for n in responses]
    # Tool-output spans across a chunk edge (row 6144) and the zigzag fold (row 8192) of the 16K slot.
    tool_rows[0][700:760] = 0
    tool_rows[0][2770:2790] = 0
    tool_rows[2][100:200] = 0
    position_ids = [torch.arange(n, dtype=torch.float32) for n in responses]
    for rank in range(16):
        state.cp.rank = rank
        local_masks = context_parallel.get_local_response_loss_masks(
            lengths, responses, tool_rows, "thd", thd_padded_lengths=slots
        )
        local_ids = context_parallel.get_local_response_loss_masks(
            lengths, responses, position_ids, "thd", thd_padded_lengths=slots
        )
        for i, (mask, ids) in enumerate(zip(local_masks, local_ids, strict=True)):
            log_prob_ids = context_parallel.slice_log_prob_with_cp(
                position_ids[i], lengths[i], responses[i], thd_padded_length=slots[i]
            )
            torch.testing.assert_close(ids, log_prob_ids)
            torch.testing.assert_close(mask, tool_rows[i][log_prob_ids.long()])


def test_every_supervised_log_prob_replays_its_own_recorded_route(monkeypatch, ep):
    """Mask, log-prob and R3 meet at one local position: where the mask trains a log-prob, the
    route block at that logit's row must be the route recorded for it, not padding or a neighbour."""
    import numpy as np

    from miles.backends.training_utils.replay.data import _local_inline_block

    state = rollout.get_parallel_state()
    lengths, responses = [9517, 67421], [4101, 300]
    monkeypatch.setattr(dist, "all_reduce", lambda tensor, **kwargs: None)
    slots = plan_ernie55_mok_slots(
        lengths, [[i] for i in range(len(lengths))], [len(lengths)], ep_group=ep, cp_size=16
    )
    masks = [torch.ones(n) for n in responses]
    masks[0][700:760] = 0
    masks[1][100:200] = 0
    routes = [
        np.ascontiguousarray(np.broadcast_to(np.arange(n - 1, dtype=np.int32)[:, None, None], (n - 1, 4, 8)))
        for n in lengths
    ]
    trained = [0, 0]
    for rank in range(16):
        state.cp.rank = rank
        local_masks = context_parallel.get_local_response_loss_masks(
            lengths, responses, masks, "thd", thd_padded_lengths=slots
        )
        for i, (length, response, slot) in enumerate(zip(lengths, responses, slots, strict=True)):
            _, chunks_offset, logits_offset, _ = context_parallel.get_logits_and_tokens_offset_with_cp(
                length, response, "thd", cp_rank=rank, cp_size=16, thd_padded_length=slot
            )
            local_routes = _local_inline_block(routes[i], chunks_offset, (1, 3))
            owned = [row for start, end in chunks_offset for row in range(start, end)]
            position = {row: index for index, row in enumerate(owned)}
            ids = context_parallel.slice_log_prob_with_cp(
                torch.arange(response, dtype=torch.float32), length, response, thd_padded_length=slot
            ).long()
            logit_rows = (length - response - 1 + ids).tolist()
            assert logit_rows == [row for start, end in logits_offset for row in range(start, end)]
            for row, weight in zip(logit_rows, local_masks[i].tolist(), strict=True):
                if weight:
                    assert local_routes[position[row], :, 0].tolist() == [row, row]
                    trained[i] += 1
    assert trained == [int(mask.sum()) for mask in masks]


@pytest.mark.parametrize(
    "order,steps,peer_rows,expected_slots",
    [
        ([0, 1, 2], [3], [0, 0, 0], [8192, 8192, 16384]),
        # Executed 9517, 514, 71: a peer's 4352-row document at ordinal 1 stretches the 514-token
        # sample to a 128K slot, so its few real rows sit far from the zigzag fold.
        ([2, 0, 1], [3], [0, 4352, 0], [131072, 8192, 16384]),
        # The same three samples split over two optimizer steps, one then two microbatches:
        # the slot of an ordinal in the second step must still come from its execution
        # ordinal, not from the sample count or from a per-step restart of the ordinals.
        ([1, 0, 2], [1, 2], [0, 4352, 0], [131072, 8192, 16384]),
        ([1, 2, 0], [2, 1], [4352, 0, 0], [8192, 131072, 16384]),
    ],
)
def test_packed_batch_rows_line_up_on_every_cp_rank(monkeypatch, ep, order, steps, peer_rows, expected_slots):
    """The same chain through the real batch path rather than the helpers: whatever get_batch
    hands the kernel on a rank — tokens, padding, loss mask, rollout log-probs and R3 rows —
    must describe one and the same set of packed positions."""
    import numpy as np

    from miles.backends.training_utils.replay.data import _local_inline_block

    state = rollout.get_parallel_state()
    _, args = _full60_profile(state)
    args.use_rollout_routing_replay = True
    votes = []

    def reduce(tensor, **kwargs):
        votes.append(tensor.numel())
        if len(votes) % 2 == 0:  # the schedule vote ends with the rows of each executed ordinal
            tensor[-3:] = torch.maximum(tensor[-3:], torch.tensor(peer_rows))

    monkeypatch.setattr(dist, "all_reduce", reduce)
    lengths, responses = [514, 71, 9517], [4, 26, 300]
    masks = [[1] * n for n in responses]
    masks[0][1] = 0
    masks[1][5:9] = [0] * 4
    masks[2][100:200] = [0] * 100  # spans a chunk edge of the 16K slot
    # Row r of every stream carries r, so a misplaced local row shows up as a wrong id.
    routes = [
        np.ascontiguousarray(np.broadcast_to(np.arange(n - 1, dtype=np.int32)[:, None, None], (n - 1, 86, 10)))
        for n in lengths
    ]
    keys = ["tokens", "total_lengths", "response_lengths", "loss_masks", "rollout_log_probs"]
    for rank in range(16):
        state.cp.rank = rank
        # prepare_rollout_data slices the score columns in place, so each rank starts from its own copy.
        data = dict(
            total_lengths=list(lengths),
            response_lengths=list(responses),
            tokens=[list(range(n)) for n in lengths],
            loss_masks=[list(mask) for mask in masks],
            rollout_log_probs=[[float(j) for j in range(n)] for n in responses],
            rollout_routed_experts=list(routes),
            micro_batch_indices=[[i] for i in order],
            num_microbatches=list(steps),
        )
        rollout.prepare_rollout_data(args, data, plan_full60_mok=True)
        assert len(votes) == 2 * (rank + 1)
        slots = data["thd_padded_lengths"]
        assert slots == expected_slots
        (iterator,), counts = rollout.get_data_iterator(args, None, data)
        assert counts == list(steps)
        for i in order:
            length, response, slot = lengths[i], responses[i], slots[i]
            batch = rollout.get_batch(iterator, keys, pad_multiplier=args.data_pad_size_multiplier)
            assert batch["cu_seqlens_host"] == (0, slot)
            half = slot // 32
            pos = torch.cat(
                (torch.arange(rank * half, (rank + 1) * half), torch.arange((31 - rank) * half, (32 - rank) * half))
            )
            padding = batch["padding_mask"].flatten()
            torch.testing.assert_close(padding, pos >= length)
            torch.testing.assert_close(batch["tokens"].flatten(), pos.masked_fill(padding, 0))
            prompt = length - response
            supervised = batch["input_loss_masks"].flatten().bool()
            expected = torch.tensor([bool(prompt <= p < length and masks[i][p - prompt]) for p in pos.tolist()])
            torch.testing.assert_close(supervised, expected)
            # The logit predicting token t sits at t - 1, so the response's scores start at prompt - 1.
            scored = (pos >= prompt - 1) & (pos < length - 1)
            torch.testing.assert_close(batch["rollout_log_probs"][0], (pos[scored] - (prompt - 1)).float())
            chunks = ((rank * half, (rank + 1) * half), ((31 - rank) * half, (32 - rank) * half))
            local = _local_inline_block(data["rollout_routed_experts"][i], chunks, (1, 3))
            # Every row this rank replays is its own recorded route; the padded tail reads -1.
            torch.testing.assert_close(
                local[:, 0, 0], torch.where(pos < length - 1, pos, torch.full_like(pos, -1)).to(torch.int32)
            )


@pytest.mark.parametrize("bf16", [False, True])
def test_every_score_column_lands_on_the_same_packed_rows(monkeypatch, ep, bf16):
    """TIS and OPD columns ride the rollout log-prob's CP padding. Through the real batch path
    each rank must get the same scored positions for all three, and only the rollout column may
    drop to the training dtype — a column sliced against its own padding would still have the
    right row count, so the values, not the lengths, are what pins the positions down."""
    state = rollout.get_parallel_state()
    _, args = _full60_profile(state)
    args.use_rollout_logprobs = True
    args.true_on_policy_mode = bf16
    args.backend.bf16, args.backend.fp16 = bf16, False
    monkeypatch.setattr(rollout.current_platform, "true_on_policy_fp32_logprobs", False, raising=False)
    expected_dtype = torch.bfloat16 if bf16 else torch.float32
    votes = []
    monkeypatch.setattr(dist, "all_reduce", lambda tensor, **kw: votes.append(tensor.tolist()))
    # Responses stay under 256 rows so every encoded position is exact in bfloat16 too.
    lengths, responses = [9517, 514], [250, 4]
    fields = ("rollout_log_probs", "teacher_log_probs", "opd_reverse_kl")
    # One distinct value per column and position: a swapped column or a shifted row both show up.
    encode = {
        "rollout_log_probs": lambda j: -float(j),
        "teacher_log_probs": lambda j: j + 0.25,
        "opd_reverse_kl": lambda j: 3 * j - 7.0,
    }
    keys = ["tokens", "total_lengths", "response_lengths", "loss_masks", *fields]
    order = [1, 0]
    held = [0, 0]
    for rank in range(16):
        state.cp.rank = rank
        data = dict(
            total_lengths=list(lengths),
            response_lengths=list(responses),
            tokens=[list(range(n)) for n in lengths],
            loss_masks=[[1] * n for n in responses],
            micro_batch_indices=[[i] for i in order],
            num_microbatches=[2],
        )
        for key, value in encode.items():
            data[key] = [[value(j) for j in range(n)] for n in responses]
        rollout.prepare_rollout_data(args, data, plan_full60_mok=True)
        # The EP vote carries which score columns exist, so a peer cannot slice a different set.
        assert votes[-2][5] == 0b111
        slots = data["thd_padded_lengths"]
        assert slots == [16384, 8192]
        (iterator,), counts = rollout.get_data_iterator(args, None, data)
        assert counts == [2]
        for i in order:
            length, response, slot = lengths[i], responses[i], slots[i]
            batch = rollout.get_batch(iterator, keys, pad_multiplier=args.data_pad_size_multiplier)
            assert batch["cu_seqlens_host"] == (0, slot)
            half = slot // 32
            pos = torch.cat(
                (torch.arange(rank * half, (rank + 1) * half), torch.arange((31 - rank) * half, (32 - rank) * half))
            )
            prompt = length - response
            # The logit predicting token t sits at t - 1, so the response's scores start at prompt - 1.
            ids = (pos[(pos >= prompt - 1) & (pos < length - 1)] - (prompt - 1)).float()
            held[i] += ids.numel()
            for key, value in encode.items():
                column = batch[key][0]
                dtype = expected_dtype if key == "rollout_log_probs" else torch.float32
                assert column.dtype == dtype
                torch.testing.assert_close(column, torch.tensor([value(j) for j in ids.tolist()], dtype=dtype))
    assert held == responses


@pytest.mark.parametrize("per_token", [False, True])
def test_rollout_denominators_weight_each_supervised_row_once(monkeypatch, ep, per_token):
    """The RL loss divides by a rollout-wide denominator while each rank holds only part of the
    response. Summed over the sixteen CP ranks the reduction must equal the global one: every
    supervised position counted exactly once, under its own rollout's denominator and never a
    rank-local or padded row count."""
    state = rollout.get_parallel_state()
    _, args = _full60_profile(state)
    args.backend.calculate_per_token_loss = per_token
    monkeypatch.setattr(dist, "all_reduce", lambda tensor, **kwargs: None)
    lengths, responses = [9517, 514, 71], [300, 4, 26]
    masks = [[1] * n for n in responses]
    masks[0][100:200] = [0] * 100  # spans a chunk edge of the 16K slot
    masks[2][5:9] = [0] * 4
    own = [sum(mask) for mask in masks]
    # Samples 0 and 1 are siblings of one rollout, so they share the pair's mask sum.
    mask_sums = [own[0] + own[1], own[0] + own[1], own[2]]
    assert mask_sums != own
    slots = plan_ernie55_mok_slots(
        lengths, [[i] for i in range(len(lengths))], [len(lengths)], ep_group=ep, cp_size=16
    )
    mask_tensors = [torch.tensor(mask, dtype=torch.float32) for mask in masks]
    denominators = torch.tensor(mask_sums, dtype=torch.float32)
    totals = {"rollout": 0.0, "own": 0.0}
    for rank in range(16):
        state.cp.rank = rank
        local_masks = context_parallel.get_local_response_loss_masks(
            lengths, responses, mask_tensors, "thd", thd_padded_lengths=slots
        )
        # Distinct value per sample and response position: a row counted on the wrong rank,
        # at the wrong position or under the wrong denominator changes the total.
        values = torch.cat(
            [
                1000 * (i + 1)
                + context_parallel.slice_log_prob_with_cp(
                    torch.arange(response, dtype=torch.float32), length, response, thd_padded_length=slot
                )
                for i, (length, response, slot) in enumerate(zip(lengths, responses, slots, strict=True))
            ]
        )
        assert values.numel() == sum(mask.numel() for mask in local_masks)
        for name, divisors in [("rollout", denominators), ("own", None)]:
            reducer = context_parallel.get_sum_of_sample_mean(
                lengths,
                responses,
                mask_tensors,
                per_token,
                "thd",
                thd_padded_lengths=slots,
                denominators=divisors,
            )
            totals[name] += float(reducer(values))
    supervised = [[1000 * (i + 1) + j for j, keep in enumerate(mask) if keep] for i, mask in enumerate(masks)]
    if per_token:
        # Per-token loss ignores the denominators entirely; both reductions are the plain sum.
        expected = {name: float(sum(sum(rows) for rows in supervised)) for name in totals}
    else:
        expected = {
            name: float(sum(sum(rows) / divisor for rows, divisor in zip(supervised, divisors, strict=True)))
            for name, divisors in [("rollout", mask_sums), ("own", own)]
        }
        assert expected["rollout"] != expected["own"]
    for name, value in totals.items():
        assert value == pytest.approx(expected[name], rel=1e-6)


@pytest.mark.parametrize("estimator", ["reinforce_plus_plus", "ppo"])
def test_discounted_estimators_see_the_whole_response_under_planned_slots(monkeypatch, ep, estimator):
    """REINFORCE++ returns and PPO GAE run backwards over the whole response, so every rank
    gathers the CP slices, computes on the full sequence and keeps its own rows again. Both
    halves must use the planned slot: each rank's result has to equal a single-rank computation
    sliced the same way, including for a sample a peer stretched to a 128K slot."""
    import torch.distributed.nn  # noqa: F401

    from miles.backends.training_utils.loss.hub import math_utils

    state = rollout.get_parallel_state()
    state.cp.group = None
    monkeypatch.setattr(math_utils, "get_parallel_state", lambda: state)
    votes = []

    def reduce(tensor, **kwargs):
        votes.append(tensor.numel())
        if len(votes) == 2:  # the schedule vote: a peer's 4352-row document at ordinal 1
            tensor[-3:] = torch.maximum(tensor[-3:], torch.tensor([0, 4352, 0]))

    monkeypatch.setattr(dist, "all_reduce", reduce)
    lengths, responses = [9517, 514, 71], [300, 4, 26]
    slots = plan_ernie55_mok_slots(lengths, [[0], [1], [2]], [3], ep_group=ep, cp_size=16)
    assert slots == [16384, 131072, 8192]
    masks = [torch.ones(n) for n in responses]
    masks[0][100:200] = 0  # spans a chunk edge of the 16K slot
    masks[2][5:9] = 0
    # Distinct per sample and position, so a misplaced or doubled row changes the result.
    kl = [0.001 * (i + 1) * torch.arange(1, n + 1, dtype=torch.float32) for i, n in enumerate(responses)]
    values = [0.5 - 0.002 * (i + 1) * torch.arange(n, dtype=torch.float32) for i, n in enumerate(responses)]
    rewards = [1.0, -0.5, 2.0]

    def run(local_kl, local_values):
        if estimator == "reinforce_plus_plus":
            returns = math_utils.get_reinforce_plus_plus_returns(
                torch.tensor(rewards),
                local_kl,
                masks,
                responses,
                lengths,
                kl_coef=0.1,
                gamma=0.9,
                thd_padded_lengths=slots,
            )
            return [[r.detach()] for r in returns]
        advantages, returns = math_utils.get_advantages_and_returns_batch(
            lengths,
            responses,
            local_values,
            [-0.1 * k for k in local_kl],
            rewards,
            "thd",
            None,
            masks,
            gamma=0.9,
            lambd=0.8,
            thd_padded_lengths=slots,
        )
        return [[a, r] for a, r in zip(advantages, returns, strict=True)]

    state.cp.size = 1
    reference = run(kl, values)
    state.cp.size = 16
    local = {}
    for rank in range(16):
        state.cp.rank = rank
        local[rank] = [
            [
                context_parallel.slice_log_prob_with_cp(x, n, r, thd_padded_length=s)
                for x, n, r, s in zip(xs, lengths, responses, slots, strict=True)
            ]
            for xs in (kl, values)
        ]
    # Pass one records what each rank contributes to every CP all-reduce, in call order;
    # pass two hands every rank their sum, as the real collective would.
    contributions = [[] for _ in range(16)]
    monkeypatch.setattr(
        torch.distributed.nn,
        "all_reduce",
        lambda t, group=None: contributions[state.cp.rank].append(t.detach().clone()) or t,
    )
    for rank in range(16):
        state.cp.rank = rank
        run(*local[rank])
    summed = [sum(parts) for parts in zip(*contributions, strict=True)]
    # The gathered sequences are the originals: every rank's rows land once and in place.
    gathered = (
        kl
        if estimator == "reinforce_plus_plus"
        else [x for v, k in zip(values, kl, strict=True) for x in (v, -0.1 * k)]
    )
    for got, want in zip(summed, gathered, strict=True):
        torch.testing.assert_close(got, want)
    held = [0, 0, 0]
    for rank in range(16):
        state.cp.rank = rank
        collective = iter(summed)
        monkeypatch.setattr(
            torch.distributed.nn, "all_reduce", lambda t, group=None, _collective=collective: next(_collective).clone()
        )
        for i, (parts, full) in enumerate(zip(run(*local[rank]), reference, strict=True)):
            for part, whole in zip(parts, full, strict=True):
                expected = context_parallel.slice_log_prob_with_cp(
                    whole, lengths[i], responses[i], thd_padded_length=slots[i]
                )
                torch.testing.assert_close(part, expected)
            held[i] += parts[0].numel()
    assert held == responses


def test_advantage_whitening_spans_every_cp_slice_of_a_response(monkeypatch, ep):
    """With --normalize-advantages each CP rank whitens its own slice of every response. The
    statistics must cover all sixteen slices: reduced over DP alone, one response's rows would be
    whitened with sixteen different means and scales."""
    from miles.backends.training_utils.loss.hub import advantages as hub
    from miles.utils import distributed_utils

    state = rollout.get_parallel_state()
    dp_cp = object()
    state.effective_dp.group = object()
    state.effective_dp_cp = SimpleNamespace(groups_inner_to_outer=[dp_cp])
    monkeypatch.setattr(hub, "get_parallel_state", lambda: state)
    monkeypatch.setattr(dist, "all_reduce", lambda tensor, **kwargs: None)
    lengths, responses = [9517, 514, 71], [300, 4, 26]
    slots = plan_ernie55_mok_slots(lengths, [[0], [1], [2]], [3], ep_group=ep, cp_size=16)
    masks = [torch.ones(n) for n in responses]
    masks[0][100:200] = 0  # spans a chunk edge of the 16K slot
    masks[2][5:9] = 0
    full = [torch.linspace(-1, 3, n) * (i + 1) for i, n in enumerate(responses)]
    values, weights = torch.cat(full), torch.cat(masks)
    total = torch.stack(
        [(values * weights).sum(), (values**2 * weights).sum(), weights.sum(), torch.tensor(float(values.numel()))]
    )
    mean = total[0] / total[2]
    scale = torch.rsqrt(((values - mean) ** 2 * weights).sum() / (total[2] - 1) + 1e-8)
    contributions = []

    def all_reduce(tensor, group, op):
        # Each rank brings its own slices' statistics; the DP x CP collective hands back their sum.
        assert group is dp_cp and op == dist.ReduceOp.SUM
        contributions.append(tensor.clone())
        tensor.copy_(total)

    monkeypatch.setattr(
        distributed_utils,
        "GeneralPGUtil",
        SimpleNamespace(create=lambda group: SimpleNamespace(all_reduce=all_reduce)),
    )
    for rank in range(16):
        state.cp.rank = rank
        local = [
            context_parallel.slice_log_prob_with_cp(x, n, r, thd_padded_length=s)
            for x, n, r, s in zip(full, lengths, responses, slots, strict=True)
        ]
        whitened = hub.normalize_advantages(
            SimpleNamespace(qkv_format="thd"), local, masks, lengths, responses, thd_padded_lengths=slots
        )
        for got, x, n, r, s in zip(whitened, full, lengths, responses, slots, strict=True):
            expected = context_parallel.slice_log_prob_with_cp((x - mean) * scale, n, r, thd_padded_length=s)
            torch.testing.assert_close(got, expected)
    # The sixteen slices partition the responses, so their statistics add up to the global ones.
    assert len(contributions) == 16
    torch.testing.assert_close(sum(contributions), total)


def test_normalized_advantages_reach_every_rank_through_the_real_entry_point(monkeypatch, ep):
    """The trainer calls compute_advantages_and_returns, not the helpers. Under CP16 with
    --normalize-advantages it has to thread the planned slots into the local masks and whiten
    over DP x CP, so each rank's advantages equal the single-device result sliced the same way,
    while the returns it stores alongside them stay unwhitened."""
    from miles.backends.training_utils.loss import objective
    from miles.backends.training_utils.loss.hub import advantages as hub
    from miles.utils import distributed_utils

    state = rollout.get_parallel_state()
    _full60_profile(state)
    state.is_pp_last_stage = True
    dp_cp = object()
    state.effective_dp = SimpleNamespace(rank=0, group=object())
    state.effective_dp_cp = SimpleNamespace(groups_inner_to_outer=[dp_cp])
    monkeypatch.setattr(objective, "get_parallel_state", lambda: state)
    monkeypatch.setattr(hub, "get_parallel_state", lambda: state)
    votes = []

    def reduce(tensor, **kwargs):
        votes.append(tensor.numel())
        if len(votes) == 2:  # the schedule vote: a peer's 4352-row document at ordinal 1
            tensor[-3:] = torch.maximum(tensor[-3:], torch.tensor([0, 4352, 0]))

    monkeypatch.setattr(dist, "all_reduce", reduce)
    args = SimpleNamespace(
        advantage_estimator="reinforce_plus_plus_baseline",
        kl_coef=0.2,
        kl_loss_type="k1",
        qkv_format="thd",
        use_opd=False,
        normalize_advantages=True,
        skip_actor_forward_only=False,
        use_rollout_logprobs=False,
    )
    lengths, responses = [9517, 514, 71], [300, 4, 26]
    slots = plan_ernie55_mok_slots(lengths, [[0], [1], [2]], [3], ep_group=ep, cp_size=16)
    assert slots == [16384, 131072, 8192]
    masks = [torch.ones(n) for n in responses]
    masks[0][100:200] = 0  # spans a chunk edge of the 16K slot
    masks[2][5:9] = 0
    rewards = [1.0, -0.5, 2.0]
    # Distinct per sample and position, so a row whitened on the wrong rank changes the result.
    log_probs = [-0.5 - 0.001 * (i + 1) * torch.arange(n, dtype=torch.float32) for i, n in enumerate(responses)]
    ref_log_probs = [0.002 * (i + 1) * torch.arange(1, n + 1, dtype=torch.float32) for i, n in enumerate(responses)]
    full = [
        torch.ones(n) * reward - args.kl_coef * (lp - ref)
        for n, reward, lp, ref in zip(responses, rewards, log_probs, ref_log_probs, strict=True)
    ]
    values, weights = torch.cat(full), torch.cat(masks)
    total = torch.stack(
        [(values * weights).sum(), (values**2 * weights).sum(), weights.sum(), torch.tensor(float(values.numel()))]
    )
    mean = total[0] / total[2]
    scale = torch.rsqrt(((values - mean) ** 2 * weights).sum() / (total[2] - 1) + 1e-8)
    groups = []

    def all_reduce(tensor, group, op):
        assert op == dist.ReduceOp.SUM
        groups.append(group)
        tensor.copy_(total)

    monkeypatch.setattr(
        distributed_utils,
        "GeneralPGUtil",
        SimpleNamespace(create=lambda group: SimpleNamespace(all_reduce=all_reduce)),
    )

    def slice_all(xs):
        return [
            context_parallel.slice_log_prob_with_cp(x, n, r, thd_padded_length=s)
            for x, n, r, s in zip(xs, lengths, responses, slots, strict=True)
        ]

    for rank in range(16):
        state.cp.rank = rank
        data = dict(
            log_probs=slice_all(log_probs),
            ref_log_probs=slice_all(ref_log_probs),
            rewards=rewards,
            response_lengths=responses,
            loss_masks=masks,
            total_lengths=lengths,
            thd_padded_lengths=slots,
        )
        objective.compute_advantages_and_returns(args, data)
        for i, (advantage, returns) in enumerate(zip(data["advantages"], data["returns"], strict=True)):
            whitened = context_parallel.slice_log_prob_with_cp(
                (full[i] - mean) * scale, lengths[i], responses[i], thd_padded_length=slots[i]
            )
            torch.testing.assert_close(advantage, whitened)
            # Only the advantages are whitened; the returns keep the estimator's own scale.
            torch.testing.assert_close(
                returns,
                context_parallel.slice_log_prob_with_cp(full[i], lengths[i], responses[i], thd_padded_length=slots[i]),
            )
    assert groups == [dp_cp] * 16


@pytest.mark.parametrize("skip_forward", [False, True])
def test_grpo_advantages_cover_each_rank_rows_with_their_own_rollout_reward(monkeypatch, ep, skip_forward):
    """GRPO broadcasts one reward over the response, sized by the rows the rank holds: the local
    log-prob slice, or the local loss mask when the actor forward is skipped. Under planned CP16
    slots every rank must get exactly its rows of each sample at that sample's reward, and the
    loss reduction under rollout denominators must add up to the global one across the ranks."""
    from miles.backends.training_utils.loss import objective

    state = rollout.get_parallel_state()
    _full60_profile(state)
    state.is_pp_last_stage = True
    monkeypatch.setattr(objective, "get_parallel_state", lambda: state)
    votes = []

    def reduce(tensor, **kwargs):
        votes.append(tensor.numel())
        if len(votes) == 2:  # the schedule vote: a peer's 4352-row document at ordinal 1
            tensor[-3:] = torch.maximum(tensor[-3:], torch.tensor([0, 4352, 0]))

    monkeypatch.setattr(dist, "all_reduce", reduce)
    args = SimpleNamespace(
        advantage_estimator="grpo",
        kl_coef=0.2,
        kl_loss_type="k1",
        qkv_format="thd",
        use_opd=False,
        normalize_advantages=False,
        skip_actor_forward_only=skip_forward,
        use_rollout_logprobs=False,
    )
    lengths, responses = [9517, 514, 71], [300, 4, 26]
    slots = plan_ernie55_mok_slots(lengths, [[0], [1], [2]], [3], ep_group=ep, cp_size=16)
    assert slots == [16384, 131072, 8192]
    masks = [torch.ones(n) for n in responses]
    masks[0][100:200] = 0  # spans a chunk edge of the 16K slot
    masks[2][5:9] = 0
    own = [int(mask.sum()) for mask in masks]
    # Samples 0 and 1 are siblings of one rollout: one shared reward and one shared mask sum.
    rewards = [0.75, 0.75, -1.25]
    mask_sums = [own[0] + own[1], own[0] + own[1], own[2]]
    log_probs = [-0.5 - 0.001 * (i + 1) * torch.arange(n, dtype=torch.float32) for i, n in enumerate(responses)]
    ref_log_probs = [0.002 * (i + 1) * torch.arange(1, n + 1, dtype=torch.float32) for i, n in enumerate(responses)]

    def slice_all(xs):
        return [
            context_parallel.slice_log_prob_with_cp(x, n, r, thd_padded_length=s)
            for x, n, r, s in zip(xs, lengths, responses, slots, strict=True)
        ]

    held = [0, 0, 0]
    total = 0.0
    for rank in range(16):
        state.cp.rank = rank
        data = dict(
            rewards=list(rewards),
            response_lengths=responses,
            loss_masks=masks,
            total_lengths=lengths,
            thd_padded_lengths=slots,
        )
        if not skip_forward:
            data.update(log_probs=slice_all(log_probs), ref_log_probs=slice_all(ref_log_probs))
        objective.compute_advantages_and_returns(args, data)
        local_masks = context_parallel.get_local_response_loss_masks(
            lengths, responses, masks, "thd", thd_padded_lengths=slots
        )
        for i, (advantage, returns) in enumerate(zip(data["advantages"], data["returns"], strict=True)):
            rows = local_masks[i].numel()
            # GRPO carries no per-token KL shaping: every held row is the sample's reward.
            torch.testing.assert_close(advantage, torch.full((rows,), rewards[i]))
            torch.testing.assert_close(returns, advantage)
            held[i] += rows
        reducer = context_parallel.get_sum_of_sample_mean(
            lengths,
            responses,
            masks,
            False,
            "thd",
            thd_padded_lengths=slots,
            denominators=torch.tensor(mask_sums, dtype=torch.float32),
        )
        total += float(reducer(torch.cat(data["advantages"])))
    assert held == responses
    expected = sum(r * n / d for r, n, d in zip(rewards, own, mask_sums, strict=True))
    # The rollout denominators matter: per-sample ones would give a different total.
    assert expected != pytest.approx(sum(r for r in rewards))
    assert total == pytest.approx(expected, rel=1e-6)


def test_grpo_advantages_ride_the_iterator_beside_their_own_microbatch(monkeypatch, ep):
    """The trainer pulls "advantages" and "returns" out of the same `get_batch` call as the tokens
    (megatron_utils/model.py:528). They are per-sample CP slices computed once for the whole shard,
    so the iterator has to hand each microbatch the entry of the sample whose tokens it carries.
    Execution order differs from sample order here, and the slots differ between samples, so a
    pairing by position rather than by sample shows up as the wrong reward or the wrong row count."""
    from miles.backends.training_utils.loss import objective

    state = rollout.get_parallel_state()
    _, args = _full60_profile(state)
    state.is_pp_last_stage = True
    monkeypatch.setattr(objective, "get_parallel_state", lambda: state)
    vars(args).update(
        advantage_estimator="grpo",
        kl_coef=0.0,
        kl_loss_type="k1",
        use_opd=False,
        normalize_advantages=False,
        skip_actor_forward_only=True,
        use_rollout_logprobs=False,
    )
    votes = []

    def reduce(tensor, **kwargs):
        votes.append(tensor.numel())
        if len(votes) % 2 == 0:  # the schedule vote: a peer's 4352-row document at ordinal 1
            tensor[-3:] = torch.maximum(tensor[-3:], torch.tensor([0, 4352, 0]))

    monkeypatch.setattr(dist, "all_reduce", reduce)
    lengths, responses = [9517, 514, 71], [300, 4, 26]
    masks = [[1] * n for n in responses]
    masks[0][100:200] = [0] * 100  # spans a chunk edge of the 16K slot
    masks[2][5:9] = [0] * 4
    # Distinct per sample, so an advantage paired with another sample's rows is caught.
    rewards = [0.75, -1.25, 2.5]
    # Execution order runs sample 2 first, so the peer's 4352 rows at ordinal 1 stretch sample 0.
    order = [2, 0, 1]
    keys = ["tokens", "total_lengths", "response_lengths", "loss_masks", "advantages", "returns"]
    held = [0, 0, 0]
    for rank in range(16):
        state.cp.rank = rank
        data = dict(
            total_lengths=list(lengths),
            response_lengths=list(responses),
            tokens=[list(range(n)) for n in lengths],
            loss_masks=[list(mask) for mask in masks],
            rewards=list(rewards),
            micro_batch_indices=[[i] for i in order],
            num_microbatches=[3],
        )
        rollout.prepare_rollout_data(args, data, plan_full60_mok=True)
        slots = data["thd_padded_lengths"]
        assert slots == [131072, 8192, 8192]
        objective.compute_advantages_and_returns(args, data)
        (iterator,), counts = rollout.get_data_iterator(args, None, data)
        assert counts == [3]
        for i in order:
            batch = rollout.get_batch(iterator, keys, pad_multiplier=args.data_pad_size_multiplier)
            assert batch["thd_padded_lengths"] == (slots[i],)
            rows = context_parallel.slice_log_prob_with_cp(
                torch.arange(responses[i], dtype=torch.float32),
                lengths[i],
                responses[i],
                thd_padded_length=slots[i],
            ).numel()
            (advantage,) = batch["advantages"]
            (returns,) = batch["returns"]
            # This microbatch's rows, at this sample's own reward -- not its neighbour's.
            torch.testing.assert_close(advantage, torch.full((rows,), rewards[i]))
            torch.testing.assert_close(returns, advantage)
            held[i] += rows
    assert held == responses


def test_rollout_denominators_reach_the_loss_through_the_real_batch_path(monkeypatch, ep):
    """The denominator test above builds the reducer by hand. Here the divisors travel the real
    path: validated in the EP vote, turned into a tensor, sliced per microbatch by the iterator
    and read back out of `get_batch` the way `objective.loss_function` reads them. Summed over the
    sixteen CP ranks the reduction must equal the global one, under each sample's own rollout's
    denominator rather than its own supervised row count."""
    import numpy as np

    state = rollout.get_parallel_state()
    _, args = _full60_profile(state)
    args.backend.calculate_per_token_loss = False
    votes = []

    def reduce(tensor, **kwargs):
        votes.append(tensor.numel())
        if len(votes) % 2 == 0:  # the schedule vote: a peer's 4352-row document at ordinal 1
            tensor[-3:] = torch.maximum(tensor[-3:], torch.tensor([0, 4352, 0]))

    monkeypatch.setattr(dist, "all_reduce", reduce)
    lengths, responses = [9517, 514, 71], [300, 4, 26]
    masks = [[1] * n for n in responses]
    masks[0][100:200] = [0] * 100  # spans a chunk edge of the 16K slot
    masks[2][5:9] = [0] * 4
    own = [sum(mask) for mask in masks]
    # Samples 0 and 1 are siblings of one rollout, so they share the pair's mask sum.
    mask_sums = [own[0] + own[1], own[0] + own[1], own[2]]
    assert mask_sums != own
    order = [0, 1, 2]
    keys = ["tokens", "total_lengths", "response_lengths", "loss_masks", "rollout_mask_sums"]
    total = 0.0
    for rank in range(16):
        state.cp.rank = rank
        # prepare_rollout_data rewrites the score columns in place, so each rank starts from its own copy.
        data = dict(
            total_lengths=list(lengths),
            response_lengths=list(responses),
            tokens=[list(range(n)) for n in lengths],
            loss_masks=[list(mask) for mask in masks],
            rollout_mask_sums=np.array(mask_sums, dtype=np.int64),
            micro_batch_indices=[[i] for i in order],
            num_microbatches=[3],
        )
        rollout.prepare_rollout_data(args, data, plan_full60_mok=True)
        slots = data["thd_padded_lengths"]
        assert slots == [16384, 131072, 8192]
        (iterator,), counts = rollout.get_data_iterator(args, None, data)
        assert counts == [3]
        for i in order:
            batch = rollout.get_batch(iterator, keys, pad_multiplier=args.data_pad_size_multiplier)
            assert batch["thd_padded_lengths"] == (slots[i],)
            # Exactly the reducer `objective.loss_function` builds from the batch it is handed.
            reducer = context_parallel.get_sum_of_sample_mean(
                batch["total_lengths"],
                batch["response_lengths"],
                batch["loss_masks"],
                args.backend.calculate_per_token_loss,
                args.qkv_format,
                batch.get("max_seq_lens", None),
                denominators=batch.get("rollout_mask_sums", None),
                thd_padded_lengths=batch.get("thd_padded_lengths"),
            )
            # Distinct value per sample and response position: a row counted on the wrong rank,
            # at the wrong position or under the wrong denominator changes the total.
            values = 1000 * (i + 1) + context_parallel.slice_log_prob_with_cp(
                torch.arange(responses[i], dtype=torch.float32),
                lengths[i],
                responses[i],
                thd_padded_length=slots[i],
            )
            total += float(reducer(values))
    supervised = [[1000 * (i + 1) + j for j, keep in enumerate(mask) if keep] for i, mask in enumerate(masks)]
    expected = sum(sum(rows) / divisor for rows, divisor in zip(supervised, mask_sums, strict=True))
    # The sibling denominators are what the rollout sent, not each sample's own row count.
    assert expected != sum(sum(rows) / divisor for rows, divisor in zip(supervised, own, strict=True))
    assert total == pytest.approx(expected, rel=1e-6)


def test_tis_weights_pair_each_rollout_score_with_its_own_trainer_row(monkeypatch, ep):
    """TIS multiplies the policy loss by exp(trainer - rollout) per row. The two columns reach the
    loss by different routes -- the rollout score rides the batch's CP padding, the trainer score is
    laid out by the response layout -- so a shift between them would still leave the right row count.
    Through the real batch path each rank's weights must belong to the response positions it holds,
    rows outside the loss mask must weigh exactly 1, and the sixteen reductions must sum to the
    global one."""
    import math

    from miles.backends.training_utils.loss.hub.corrections import truncated_importance_sampling
    from miles.backends.training_utils.loss.hub.response_layout import PackedSlices

    state = rollout.get_parallel_state()
    _, args = _full60_profile(state)
    args.backend.calculate_per_token_loss = False
    args.backend.bf16, args.backend.fp16 = False, False
    args.use_rollout_logprobs = True
    args.use_tis, args.custom_tis_function_path = True, None
    args.tis_clip, args.tis_clip_low = 1.5, 0.8
    monkeypatch.setattr(rollout.current_platform, "true_on_policy_fp32_logprobs", False, raising=False)
    votes = []

    def reduce(tensor, **kwargs):
        votes.append(tensor.numel())
        if len(votes) % 2 == 0:  # the schedule vote: a peer's 4352-row document at ordinal 1
            tensor[-3:] = torch.maximum(tensor[-3:], torch.tensor([0, 4352, 0]))

    monkeypatch.setattr(dist, "all_reduce", reduce)
    lengths, responses = [9517, 514, 71], [300, 4, 26]
    masks = [[1] * n for n in responses]
    masks[0][100:200] = [0] * 100  # spans a chunk edge of the 16K slot
    masks[2][5:9] = [0] * 4
    own = [sum(mask) for mask in masks]
    rollout_scores = [[-1.0 - 0.01 * j for j in range(n)] for n in responses]

    def delta(i, j):
        # Distinct per sample and position, and straddling both clip bounds.
        return 0.4 * ((i + j) % 5 - 2)

    order = [0, 1, 2]
    keys = ["tokens", "total_lengths", "response_lengths", "loss_masks", "rollout_log_probs"]
    total = 0.0
    for rank in range(16):
        state.cp.rank = rank
        # prepare_rollout_data slices the score columns in place, so each rank starts from its own copy.
        data = dict(
            total_lengths=list(lengths),
            response_lengths=list(responses),
            tokens=[list(range(n)) for n in lengths],
            loss_masks=[list(mask) for mask in masks],
            rollout_log_probs=[list(row) for row in rollout_scores],
            micro_batch_indices=[[i] for i in order],
            num_microbatches=[3],
        )
        rollout.prepare_rollout_data(args, data, plan_full60_mok=True)
        slots = data["thd_padded_lengths"]
        assert slots == [16384, 131072, 8192]
        (iterator,), counts = rollout.get_data_iterator(args, None, data)
        assert counts == [3]
        for i in order:
            batch = rollout.get_batch(iterator, keys, pad_multiplier=args.data_pad_size_multiplier)
            layout = PackedSlices.build(args, batch, torch.zeros(1))
            rollout_rows = layout.rows(batch["rollout_log_probs"])
            ids = context_parallel.slice_log_prob_with_cp(
                torch.arange(responses[i], dtype=torch.float32),
                lengths[i],
                responses[i],
                thd_padded_length=slots[i],
            ).tolist()
            torch.testing.assert_close(rollout_rows, torch.tensor([rollout_scores[i][int(j)] for j in ids]))
            # The trainer scores the same rows, shifted by a known per-position amount.
            trainer_rows = rollout_rows + torch.tensor([delta(i, int(j)) for j in ids])
            active = layout.loss_masks().bool()
            # Exactly the built-in TIS path of `policy_loss`: masked rows contribute a zero log-ratio.
            log_ratio = torch.where(active, trainer_rows - rollout_rows, 0.0)
            weighted, metrics = truncated_importance_sampling(
                args, pg_loss=torch.ones_like(log_ratio), log_ratio=log_ratio
            )
            ratios = [
                math.exp(delta(i, int(j))) if keep else 1.0 for j, keep in zip(ids, active.tolist(), strict=True)
            ]
            torch.testing.assert_close(metrics["tis"], torch.tensor(ratios))
            expected = torch.tensor([min(max(r, args.tis_clip_low), args.tis_clip) for r in ratios])
            torch.testing.assert_close(weighted, expected)
            torch.testing.assert_close(metrics["tis_clipfrac"], (expected != torch.tensor(ratios)).float())
            total += float(layout.sum_of_sample_mean(weighted))
    expected_total = sum(
        sum(min(max(math.exp(delta(i, j)), args.tis_clip_low), args.tis_clip) for j, keep in enumerate(mask) if keep)
        / own[i]
        for i, mask in enumerate(masks)
    )
    assert total == pytest.approx(expected_total, rel=1e-6)


@pytest.mark.parametrize("length,ep_max_rows", [(71, 256), (9517, 912)])
def test_r3_routes_follow_the_same_cp_padding_as_the_logits(length, ep_max_rows):
    import numpy as np

    from miles.backends.training_utils.replay.data import _local_inline_block

    slot = _reference_slot(length, ep_max_rows)
    layers, topk = 4, 8
    # Row r of every stream carries r, so a misplaced local slice shows up as a wrong row id.
    routes = np.broadcast_to(np.arange(slot, dtype=np.int16)[:, None, None], (slot, layers, topk))
    read = []
    for rank in range(16):
        _, chunks_offset, _, _ = context_parallel.get_logits_and_tokens_offset_with_cp(
            length, 1, "thd", cp_rank=rank, cp_size=16, thd_padded_length=slot
        )
        local = _local_inline_block(np.ascontiguousarray(routes), chunks_offset, (1, 3))
        expected = [index for start, end in chunks_offset for index in range(start, end)]
        # The R3 rows this rank replays are exactly the rows its logits chunks own, in the same order.
        assert local.shape == (slot // 16, 2, topk)
        assert local.dtype == torch.int32
        assert local[:, :, 0].tolist() == [[index, index] for index in expected]
        read.extend(expected)
    assert sorted(read) == list(range(slot))
    with pytest.raises(ValueError, match="outside the available inline streams"):
        _local_inline_block(np.ascontiguousarray(routes), ((0, 1),), (2, layers + 1))


@pytest.mark.parametrize("pad_size", [1, 128, 256, 512])
def test_planned_slots_need_no_pack_level_padding_document(monkeypatch, ep, pad_size):
    lengths = [71, 4097, 9517, 67421, 131073, 262144]
    monkeypatch.setattr(dist, "all_reduce", lambda tensor, **kwargs: None)
    slots = plan_ernie55_mok_slots(
        lengths, [[i] for i in range(len(lengths))], [len(lengths)], ep_group=ep, cp_size=16
    )
    context_parallel.validate_thd_pack_alignment(slots, cp_size=16, pad_size=pad_size)
    for length, slot in zip(lengths, slots, strict=True):
        context_parallel.validate_thd_pack_alignment([slot], cp_size=16, pad_size=pad_size)
        assert context_parallel._thd_slot_length(length, slot, 16) == slot


@pytest.mark.parametrize("slot", [8192, 9517, 16385, 262145, 16384.0, True])
def test_off_plan_padded_length_is_rejected_before_cp_slicing(slot):
    with pytest.raises(ValueError, match="THD padded length"):
        context_parallel.get_logits_and_tokens_offset_with_cp(
            9517, 4101, "thd", cp_rank=0, cp_size=16, thd_padded_length=slot
        )


def test_evenly_split_slot_off_the_mok_workspace_grid_is_rejected():
    # 16416 rows do split into equal zigzag chunks, but the MoK workspace is not
    # a power-of-two row count, so the pack would acquire another padding document.
    assert context_parallel._thd_slot_length(9517, 16416, 16) == 16416
    with pytest.raises(ValueError, match="padding document"):
        context_parallel.validate_thd_pack_alignment([16416], cp_size=16, pad_size=512)


def test_rejected_plan_releases_shard_once(monkeypatch, ep):
    released = []
    data = {"total_lengths": [71]}
    result = ObjectStoreGetResult(data, released.append)
    monkeypatch.setattr(rollout, "process_rollout_data", lambda *args, **kwargs: (data, result))
    monkeypatch.setattr(dist, "all_reduce", lambda tensor, **kwargs: None)
    args = SimpleNamespace(qkv_format="thd", allgather_cp=False, multimodal_token_space_processing=False)
    with pytest.raises(ValueError, match="matching EP schedules"):
        rollout.get_rollout_data(args, None, train_parallel_config=None, plan_full60_mok=True)
    assert released == [data]
    assert "thd_padded_lengths" not in data


def test_equal_total_with_different_step_boundaries_is_rejected(monkeypatch, ep):
    def reduce(tensor, **kwargs):
        if tensor[0].item() == 1:  # second MAX starts with the first step's microbatch count
            tensor.copy_(torch.maximum(tensor, torch.tensor([2, 1, -2, -1, 0, 0, 0, 0, 256, 256, 256])))

    monkeypatch.setattr(dist, "all_reduce", reduce)
    with pytest.raises(ValueError, match="step boundaries"):
        plan_ernie55_mok_slots([1, 2, 3], [[0], [1], [2]], [1, 2], ep_group=ep, cp_size=16)


def _full60_profile(state):
    state.ep.size = 32
    state.pp = SimpleNamespace(size=2)
    state.etp = SimpleNamespace(size=1)
    state.intra_dp = SimpleNamespace(size=2)
    state.indep_dp = SimpleNamespace(size=1)
    model = SimpleNamespace(
        ernie_cp_key_gather_inverse_grad=False,
        variable_seq_lengths=True,
        pipeline_p2p_fixed_shape=False,
        num_layers=86,
        moe_megakernel_backend="mok",
        moe_megakernel_backend_config=dict(macrobatch_size=16384, max_local_tokens=16384),
    )
    args = SimpleNamespace(
        backend=SimpleNamespace(micro_batch_size=1),
        use_dynamic_batch_size=False,
        multi_lora=False,
        global_batch_size=4,
        micro_batch_size=1,
        balance_by_flops=False,
        balance_data=False,
        enable_sample_ownership_checker=False,
        sample_without_loss_has_no_gradient=False,
        zero_advantage_has_no_gradient=False,
        score_untrained_samples=False,
        allow_partial_train_step=False,
        max_tokens_per_gpu=None,
        qkv_format="thd",
        allgather_cp=False,
        multimodal_token_space_processing=False,
        enable_witness=False,
        true_on_policy_mode=False,
        use_dynamic_global_batch_size=False,
        data_pad_size_multiplier=128,
    )
    return model, args


@pytest.mark.parametrize("multiplier", [0, -128, 192, 1024, True, None])
def test_full60_rejects_incompatible_pad_multiplier_before_shard(ep, multiplier):
    state = rollout.get_parallel_state()
    model, args = _full60_profile(state)
    args.data_pad_size_multiplier = multiplier
    with pytest.raises(ValueError, match="data_pad_size_multiplier"):
        use_full60_mok_schedule(model, args, state)


@pytest.mark.parametrize("variable,fixed", [(False, False), (True, True)])
def test_full60_rejects_static_pipeline_shapes(ep, variable, fixed):
    state = rollout.get_parallel_state()
    model, args = _full60_profile(state)
    model.variable_seq_lengths, model.pipeline_p2p_fixed_shape = variable, fixed
    with pytest.raises(ValueError, match="dynamic pipeline P2P"):
        use_full60_mok_schedule(model, args, state)


def _pp_boundary_router(rank, manager):
    from megatron.bridge.models.ernie.modeling_ernie55.moe import Ernie55SplitFeatureRouter

    from miles_plugins.models.ernie55.replay import register_ernie55_router_streams

    # The two physical layers on either side of the 44/42 hybrid split.
    router = Ernie55SplitFeatureRouter.__new__(Ernie55SplitFeatureRouter)
    torch.nn.Module.__init__(router)
    router.config = SimpleNamespace(
        num_moe_experts=64,
        moe_z_loss_coeff=None,
        ernie_norm_topk_prob=True,
        ernie_router_bias_contiguous_cp_counts=False,
        context_parallel_size=16,
    )
    router.layer_number, router.topk = 44 + 2 * rank, 10
    router.force_balance, router.frozen_expert_bias = False, True
    router.expert_bias = torch.zeros(64)
    router.routed_scaling_factor_param = torch.nn.Parameter(torch.ones(64))
    register_ernie55_router_streams(torch.nn.Sequential(router), Ernie55SplitFeatureRouter, manager=manager)
    manager.set_current(router.routing_replay)
    return router


def _packed_pp_inputs(state, args, manager):
    from unittest.mock import patch

    import numpy as np

    from miles.backends.training_utils.replay import data as replay_data

    def routes(n):
        # Immutable [n-1, 86, 10] with distinct position/stream IDs, O(n) storage.
        windows = np.lib.stride_tricks.sliding_window_view
        base = ((np.arange(n + 93) + n) % 51).astype(np.int32)
        return windows(windows(base, 10), 86, axis=0).transpose(0, 2, 1)

    args.use_rollout_routing_replay = True
    args.train_backend = "megatron"
    args.backend.sequence_parallel = False
    args.save_debug_train_data = None
    # Both PP stages receive the same shard. Use the two Gloo peers for the
    # schedule vote before P2P, not as a simulation of the EP32 topology.
    lengths = [71, 67421, 262144]
    data = dict(
        total_lengths=lengths,
        response_lengths=[n - 2 for n in lengths],
        tokens=[list(range(n)) for n in lengths],
        loss_masks=[[1] * (n - 2) for n in lengths],
        rollout_log_probs=[list(range(n - 2)) for n in lengths],
        rollout_routed_experts=[routes(n) for n in lengths],
        micro_batch_indices=[[1], [0], [2]],
        num_microbatches=[3],
    )
    keys = ["tokens", "total_lengths", "response_lengths", "loss_masks", "rollout_log_probs"]
    inputs = []
    with (
        patch.object(replay_data, "get_parallel_state", return_value=state),
        patch.object(rollout, "get_parallel_state", return_value=state),
        patch.object(context_parallel, "get_parallel_state", return_value=state),
    ):
        rollout.prepare_rollout_data(args, data, plan_full60_mok=True)
        (iterator,), counts = rollout.get_data_iterator(args, None, data)
        assert counts == [3]
        manager.register_replay_list_func = replay_data.register_replay_list_sequential
        replay_data.attach_replay_data(
            manager,
            args=args,
            data_iterator=[iterator],
            num_microbatches=counts,
            rollout_data=data,
            blocks=replay_data.stream_blocks(manager.replays),
            sequence_first=True,
        )
        for n, slot in [(67421, 131072), (71, 8192), (262144, 262144)]:
            batch = rollout.get_batch(iterator, keys, pad_multiplier=args.data_pad_size_multiplier)
            assert batch["cu_seqlens_host"] == (0, slot)
            half = slot // 32
            pos = torch.cat((torch.arange(half), torch.arange(slot - half, slot)))
            padding = batch["padding_mask"].flatten()
            supervised = batch["input_loss_masks"].flatten().bool()
            torch.testing.assert_close(padding, pos >= n)
            torch.testing.assert_close(supervised, (pos >= 2) & (pos < n))
            scores = batch["rollout_log_probs"][0]
            torch.testing.assert_close(scores, (pos[(pos >= 1) & (pos < n - 1)] - 1).float())
            tokens = batch["tokens"].flatten()
            torch.testing.assert_close(tokens, pos.masked_fill(padding, 0))
            # Reduced-width FP32 stand-in for mHC, retaining actual packed rows.
            x = torch.stack((tokens, supervised, padding, (pos < n - 1)), dim=-1).float()
            inputs.append((x.unsqueeze(1), supervised[:, None, None], n))
    return inputs


def _pp_gloo_worker(rank, rendezvous):
    from datetime import timedelta
    from unittest.mock import patch

    from megatron.core.pipeline_parallel.p2p_communication import P2PCommunicator
    from megatron.core.pipeline_parallel.schedules import get_tensor_shapes
    from torch.utils.checkpoint import checkpoint

    from miles.utils.replay_base import RoutingReplayManager

    manager = RoutingReplayManager()
    manager.enabled = True
    router = _pp_boundary_router(rank, manager)
    scale = router.routed_scaling_factor_param
    expected_grad = torch.zeros_like(scale)
    events = []

    def routed_stage(x, i):
        # Reentrant checkpoint runs the first call under no_grad, then re-enters
        # under autograd when the matching (possibly much later) gradient arrives.
        recomputing = torch.is_grad_enabled()
        assert manager.stage == ("replay_backward" if recomputing else "replay_forward")
        events.append((i, recomputing))
        n = inputs[i][2]
        tokens, supervised, padding, forwarded = x.detach()[:, 0].T
        scores = torch.arange(64, dtype=torch.float32).expand(len(tokens), -1)
        gates, selected = router.routing(scores, padding_mask=padding.bool())
        ids = (tokens.long()[:, None] + n + (43 + 2 * rank) + torch.arange(10)) % 51
        missing = ~forwarded.bool()
        if not recomputing:
            recorded = router.routing_replay.top_indices_list[i]
            torch.testing.assert_close(recorded.long(), ids.masked_fill(missing[:, None], -1))
        # The final token and the physical pads both fall back to native top-k.
        ids[missing] = torch.arange(54, 64)
        assert selected.gather(1, ids).all() and (selected.sum(1) == 10).all()
        if not recomputing:
            # At unit scale both stages preserve the input. For squared loss,
            # dL/dscale[e] = 2 * normalized score[e] on supervised rows only.
            active = ids[supervised.bool()]
            # Match FP32 parameter accumulation: reduce each microbatch first,
            # then add its gradient to the leaf once, not once per token.
            weights = active.float() / active.sum(dim=1, keepdim=True)
            delta = torch.zeros_like(scale)
            delta.scatter_add_(0, active.flatten(), 2 * weights.flatten())
            expected_grad.add_(delta)
        # Only channel 1 carries the differentiable gate multiplier. Preserve
        # the other channels as exact token/row metadata across the PP boundary.
        return torch.cat((x[..., :1], x[..., 1:2] * gates.sum(1)[:, None, None], x[..., 2:]), dim=-1)

    def forward(x, i):
        manager.stage = "replay_forward"
        try:
            return checkpoint(routed_stage, x, i, use_reentrant=True)
        finally:
            manager.stage = "replay_backward"

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=20))
    try:
        state = SimpleNamespace(
            cp=SimpleNamespace(size=16, rank=0),
            tp=SimpleNamespace(size=1, rank=0),
            ep=SimpleNamespace(group=dist.group.WORLD),
            effective_dp=SimpleNamespace(rank=0),
            vpp_size=1,
        )
        model, args = _full60_profile(state)
        args.data_pad_size_multiplier = 512  # largest supported alignment for the short slot
        assert use_full60_mok_schedule(model, args, state)
        vars(model).update(
            virtual_pipeline_model_parallel_size=None,
            mtp_standalone=False,
            pipeline_dtype=torch.float32,
            timers=None,
            use_ring_exchange_p2p=False,
            batch_p2p_comm=True,
            batch_p2p_sync=False,
        )
        shapes = get_tensor_shapes(seq_length=262144, decoder_seq_length=None, micro_batch_size=1, config=model)
        assert shapes == [()]
        pp = P2PCommunicator(dist.group.WORLD, model)
        # During 1F1B, F(i+1) and B(i) must not share a receive shape.
        with (
            patch.object(torch.cuda, "current_device", return_value=torch.device("cpu")),
            patch.object(rollout.current_platform, "current_device", return_value=torch.device("cpu")),
            patch.object(rollout.current_platform, "dynamic_shapes", False),
        ):
            inputs = _packed_pp_inputs(state, args, manager)
            if rank == 0:
                outputs = [forward(inputs[0][0].requires_grad_(), 0)]
                pp.send_forward(outputs[0], is_last_stage=False)
                for i, (expected, mask, _) in enumerate(inputs):
                    if i + 1 < len(inputs):
                        outputs.append(forward(inputs[i + 1][0].requires_grad_(), i + 1))
                        grad = pp.send_forward_recv_backward(outputs[-1], shapes, is_last_stage=False)
                    else:
                        (grad,) = pp.recv_backward(shapes, is_last_stage=False)
                    torch.testing.assert_close(grad, 2 * expected * mask)
                    outputs[i].backward(grad)
                    torch.testing.assert_close(expected.grad, 2 * expected * mask)
                assert events == [(0, False), (1, False), (0, True), (2, False), (1, True), (2, True)]
            else:
                (x,) = pp.recv_forward(shapes, is_first_stage=False)
                for i, (expected, mask, _) in enumerate(inputs):
                    torch.testing.assert_close(x, expected)
                    (forward(x, i).square() * mask).sum().backward()
                    if i + 1 < len(inputs):
                        x = pp.send_backward_recv_forward(x.grad, shapes, is_first_stage=False)
                    else:
                        pp.send_backward(x.grad, is_first_stage=False)
                assert events == [(i, backward) for i in range(len(inputs)) for backward in (False, True)]
            assert router.routing_replay.top_indices_list == [None] * len(inputs)
            assert expected_grad.count_nonzero() > 0
            torch.testing.assert_close(scale.grad, expected_grad, rtol=1e-6, atol=1e-6)
    finally:
        manager.clear_all()
        if manager._worker is not None:
            manager._worker.shutdown(wait=True)
        dist.destroy_process_group()


def test_full60_variable_pipeline_1f1b(tmp_path):
    torch.multiprocessing.spawn(_pp_gloo_worker, args=((tmp_path / "pp-store").as_uri(),), nprocs=2)


def test_router_padding_rejects_static_te_capture(ep):
    state = rollout.get_parallel_state()
    model, args = _full60_profile(state)
    model.cuda_graph_impl = "transformer_engine"
    with pytest.raises(ValueError, match="padding_mask"):
        use_full60_mok_schedule(model, args, state)


def test_full60_profile_rejects_incompatible_schedules(ep):
    state = rollout.get_parallel_state()
    model, args = _full60_profile(state)
    assert not use_full60_mok_schedule(object(), args, state)
    model.num_layers = 16
    assert not use_full60_mok_schedule(model, args, state)
    model.num_layers = 86
    model.moe_megakernel_backend = None
    assert not use_full60_mok_schedule(model, args, state)
    model.moe_megakernel_backend = "mok"
    for target, key, value in [
        (args, "use_dynamic_batch_size", True),
        (args.backend, "micro_batch_size", 2),
        (args, "multi_lora", True),
        (state.ep, "size", 16),
        (state.tp, "size", 2),
        (model, "moe_megakernel_backend_config", {}),
    ]:
        original = getattr(target, key)
        setattr(target, key, value)
        with pytest.raises(ValueError, match="Full-60"):
            use_full60_mok_schedule(model, args, state)
        setattr(target, key, original)


@pytest.mark.parametrize("multiplier", [1, 128, 256, 512])
def test_full60_rollout_schedule_to_trainer_batches(monkeypatch, ep, multiplier):
    from miles.ray.rollout.train_data_conversion import process_rollout_data_shard, split_train_data_by_dp
    from miles.utils.dp_schedule import TrainParallelConfig

    state = rollout.get_parallel_state()
    model, args = _full60_profile(state)
    args.data_pad_size_multiplier = multiplier
    plan = use_full60_mok_schedule(model, args, state)
    assert plan
    config = TrainParallelConfig(
        dp_size=2,
        cp_size=16,
        vpp_size=1,
        microbatch_group_size_per_vp_stage=None,
        independent_dp=False,
        supports_precomputed_schedule=True,
    )
    lengths = [4097, 67421, 71, 71, 9517, 262144, 71, 4097]
    data = dict(
        tokens=[[1] * n for n in lengths],
        rollout_ids=list(range(8)),
        response_lengths=[3] * 8,
        loss_masks=[[1] * 3 for _ in lengths],
    )
    shards = split_train_data_by_dp(args, data, config)

    def reduce(tensor, group, op):
        assert group is ep and op == dist.ReduceOp.MAX
        if tensor.numel() == 12:
            tensor.copy_(torch.maximum(tensor, torch.tensor([2, 2, -2, -2, 4, 4, -4, -4, 4352, 256, 16384, 512])))

    monkeypatch.setattr(dist, "all_reduce", reduce)
    for rank, shard in enumerate(shards):
        state.effective_dp.rank = rank
        shard = process_rollout_data_shard(args, shard)
        assert shard["total_lengths"] == lengths[rank::2]
        result = ObjectStoreGetResult(shard, lambda _: None)
        monkeypatch.setattr(
            rollout, "process_rollout_data", lambda *a, _shard=shard, _result=result, **kw: (_shard, _result)
        )
        prepared, lease = rollout.get_rollout_data(args, None, train_parallel_config=config, plan_full60_mok=plan)
        with lease:
            (iterator,), counts = rollout.get_data_iterator(args, None, prepared)
            assert counts == [2, 2]
            assert rollout.get_num_rollouts(args, prepared, len(counts)) == [4, 4]
            for slot in [131072, 8192, 262144, 8192]:
                batch = rollout.get_batch(
                    iterator,
                    ["tokens", "total_lengths", "response_lengths", "loss_masks"],
                    pad_multiplier=args.data_pad_size_multiplier,
                )
                assert batch["cu_seqlens_host"] == (0, slot)
                assert batch["tokens"].numel() == slot // 16


def test_dp_shards_pack_every_stream_on_the_slot_the_other_shard_voted(monkeypatch, ep):
    """EP32 spans both DP ranks, so the MAX at a schedule ordinal is taken across shards: the slot
    a shard pads its sample into is decided by the *other* shard's sample at the same ordinal. The
    existing DP test only checks the token count that comes out of that. Here all four streams the
    formal path has to share one CP padding -- tokens, loss mask, rollout log-probs and R3 routes --
    are read out of the real batch on each shard, and every one of them must describe the same
    packed positions under a slot this shard never computed for itself.
    """
    import numpy as np

    from miles.backends.training_utils.replay.data import _local_inline_block
    from miles.ray.rollout.train_data_conversion import process_rollout_data_shard, split_train_data_by_dp
    from miles.utils.dp_schedule import TrainParallelConfig

    plan = _ReferencePackPlan()
    state = rollout.get_parallel_state()
    model, args = _full60_profile(state)
    args.use_rollout_routing_replay = True
    assert use_full60_mok_schedule(model, args, state)
    config = TrainParallelConfig(
        dp_size=2,
        cp_size=16,
        vpp_size=1,
        microbatch_group_size_per_vp_stage=None,
        independent_dp=False,
        supports_precomputed_schedule=True,
    )
    # Shard 0 takes the two short samples, shard 1 the long ones: at both ordinals shard 0's slot
    # comes from shard 1's rows, so neither shard can pad correctly on its own numbers.
    lengths, responses = [71, 4097, 71, 9517], [26, 300, 26, 300]
    shard_rows = [[plan.required_local_rows(n) for n in lengths[rank::2]] for rank in (0, 1)]
    assert shard_rows == [[256, 256], [512, 768]]
    masks = [[1] * n for n in responses]
    masks[0][5:9] = [0] * 4
    masks[3][100:200] = [0] * 100  # spans a chunk edge of the 16K slot
    data = dict(
        tokens=[list(range(n)) for n in lengths],
        rollout_ids=list(range(len(lengths))),
        response_lengths=list(responses),
        loss_masks=[list(mask) for mask in masks],
        rollout_log_probs=[[float(j) for j in range(n)] for n in responses],
        # Row r of every stream carries r, so a misplaced local row shows up as a wrong id.
        rollout_routed_experts=[
            np.ascontiguousarray(np.broadcast_to(np.arange(n - 1, dtype=np.int32)[:, None, None], (n - 1, 86, 10)))
            for n in lengths
        ],
    )
    shards = split_train_data_by_dp(args, data, config)
    keys = ["tokens", "total_lengths", "response_lengths", "loss_masks", "rollout_log_probs"]
    for dp_rank, shard in enumerate(shards):
        peer_rows = shard_rows[1 - dp_rank]
        expected_slots = [
            plan.padded_length(n, ep_max_local_rows=max(own, peer))
            for n, own, peer in zip(lengths[dp_rank::2], shard_rows[dp_rank], peer_rows, strict=True)
        ]
        assert expected_slots == [8192, 16384]
        state.effective_dp.rank = dp_rank
        prepared = process_rollout_data_shard(args, shard)
        assert prepared["total_lengths"] == lengths[dp_rank::2]
        for cp_rank in (0, 7, 15):
            state.cp.rank = cp_rank
            votes = []

            def reduce(tensor, _votes=votes, _peer_rows=peer_rows, **kwargs):
                _votes.append(tensor.numel())
                if len(_votes) % 2 == 0:  # the schedule vote ends with the rows of each ordinal
                    tensor[-len(_peer_rows) :] = torch.maximum(tensor[-len(_peer_rows) :], torch.tensor(_peer_rows))

            monkeypatch.setattr(dist, "all_reduce", reduce)
            # prepare_rollout_data rewrites the score columns in place, so each pass starts fresh.
            batch_data = {
                key: (
                    [list(value) if isinstance(value, list) else value for value in prepared[key]]
                    if isinstance(prepared[key], list)
                    else prepared[key]
                )
                for key in prepared
            }
            rollout.prepare_rollout_data(args, batch_data, plan_full60_mok=True)
            slots = batch_data["thd_padded_lengths"]
            assert slots == expected_slots
            (iterator,), counts = rollout.get_data_iterator(args, None, batch_data)
            for _ordinal, microbatch in enumerate(batch_data["micro_batch_indices"]):
                (index,) = microbatch
                length, response, slot = (
                    lengths[dp_rank::2][index],
                    responses[dp_rank::2][index],
                    slots[index],
                )
                batch = rollout.get_batch(iterator, keys, pad_multiplier=args.data_pad_size_multiplier)
                assert batch["cu_seqlens_host"] == (0, slot)
                half = slot // 32
                pos = torch.cat(
                    (
                        torch.arange(cp_rank * half, (cp_rank + 1) * half),
                        torch.arange((31 - cp_rank) * half, (32 - cp_rank) * half),
                    )
                )
                padding = batch["padding_mask"].flatten()
                torch.testing.assert_close(padding, pos >= length)
                torch.testing.assert_close(batch["tokens"].flatten(), pos.masked_fill(padding, 0))
                prompt = length - response
                mask = masks[dp_rank::2][index]
                torch.testing.assert_close(
                    batch["input_loss_masks"].flatten().bool(),
                    torch.tensor([bool(prompt <= p < length and mask[p - prompt]) for p in pos.tolist()]),
                )
                # The logit predicting token t sits at t - 1, so the response's scores start at prompt - 1.
                scored = (pos >= prompt - 1) & (pos < length - 1)
                torch.testing.assert_close(batch["rollout_log_probs"][0], (pos[scored] - (prompt - 1)).float())
                chunks = ((cp_rank * half, (cp_rank + 1) * half), ((31 - cp_rank) * half, (32 - cp_rank) * half))
                local = _local_inline_block(batch_data["rollout_routed_experts"][index], chunks, (1, 3))
                # Every row this rank replays is its own recorded route; the padded tail reads -1.
                torch.testing.assert_close(
                    local[:, 0, 0],
                    torch.where(pos < length - 1, pos, torch.full_like(pos, -1)).to(torch.int32),
                )
            assert sum(counts) == len(batch_data["micro_batch_indices"])


@pytest.mark.parametrize("bad", [None, "first", "last", "short", "route", "prompt", "fraction", "negative", "nested"])
def test_physical_routing_samples_before_dp_split(ep, bad):
    import numpy as np

    from miles.ray.rollout.train_data_conversion import convert_samples_to_train_data, split_train_data_by_dp
    from miles.utils.dp_schedule import TrainParallelConfig
    from miles.utils.types import Sample

    _, args = _full60_profile(rollout.get_parallel_state())
    vars(args).update(
        ernie55_physical_routing_payload=True,
        use_rollout_routing_replay=True,
        use_output_store=False,
        use_rollout_indexer_replay=False,
        rollout_top_logprobs_num=0,
        reward_key="score",
        length_penalty_coeff=0,
        advantage_estimator="grpo",
        rewards_normalization=False,
    )
    samples = [
        Sample(
            index=i,
            rollout_id=i // 2,
            tokens=[1] * n,
            response_length=4,
            loss_mask=[1, 0, 0, 1],
            reward={"score": float(i % 2)},
            rollout_log_probs=[-1.0] * 4,
            rollout_routed_experts=np.ones((n - 1, 86, 10), dtype=np.int32),
        )
        for i, n in enumerate(range(9, 17))
    ]
    if bad in ("fraction", "negative", "nested"):
        samples[-1].loss_mask = {"fraction": [1, 0.5, 0, 1], "negative": [1, -1, 0, 1], "nested": [[0]] * 4}[bad]
    elif bad in ("first", "last"):
        samples[0 if bad == "first" else -1].rollout_log_probs = None
    elif bad == "short":
        samples[-1].rollout_log_probs.pop()
    elif bad == "route":
        samples[-1].rollout_routed_experts = samples[-1].rollout_routed_experts[:-1]
    elif bad == "prompt":
        samples[-1].tokens = [1] * 4
        samples[-1].rollout_routed_experts = samples[-1].rollout_routed_experts[:3]
    if bad:
        with pytest.raises(ValueError, match="ERNIE55"):
            convert_samples_to_train_data(args, samples, {}, None, None)
        return
    data = convert_samples_to_train_data(args, samples, {}, None, None)
    assert data["rewards"] == [0.0, 1.0] * 4
    assert data["rollout_mask_sums"] == [4] * 8
    samples[0].loss_mask = [False] * 4
    samples[2].loss_mask = None
    samples[3].remove_sample = True
    samples[4].loss_mask = [0.0, 1.0, 0.0, 0.0]
    samples[5].loss_mask = torch.tensor([True, False, True, True])
    mixed = convert_samples_to_train_data(args, samples, {}, None, None)
    assert mixed["loss_masks"][2:4] == [[1] * 4, [0] * 4]
    assert mixed["rollout_mask_sums"] == [2, 2, 4, 4, 4, 4, 4, 4]
    assert all(type(n) is int for n in mixed["rollout_mask_sums"])
    config = TrainParallelConfig(
        dp_size=2,
        cp_size=16,
        vpp_size=1,
        microbatch_group_size_per_vp_stage=None,
        independent_dp=False,
        supports_precomputed_schedule=True,
    )
    for shard in split_train_data_by_dp(args, data, config):
        assert shard["num_microbatches"] == [4]
        assert shard["loss_masks"] == [[1, 0, 0, 1]] * 4
        assert [len(r) for r in shard["rollout_routed_experts"]] == [len(t) - 1 for t in shard["tokens"]]


@pytest.mark.parametrize("routes, rows", [(None, None), ("engine_total", 16), ("short", 14)])
def test_invalid_inline_routing_rows_report_the_counts_that_tell_the_causes_apart(ep, routes, rows):
    """A rollout that drops its routes, keeps the engine's extra tail row, or loses one must say which:
    the error carries the row count it got against len(tokens) - 1, never the sample's tokens."""
    import re

    import numpy as np

    from miles.ray.rollout.train_data_conversion import convert_samples_to_train_data
    from miles.utils.types import Sample

    _, args = _full60_profile(rollout.get_parallel_state())
    vars(args).update(
        ernie55_physical_routing_payload=True,
        use_rollout_routing_replay=True,
        use_output_store=False,
        use_rollout_indexer_replay=False,
        rollout_top_logprobs_num=0,
        reward_key="score",
        length_penalty_coeff=0,
        advantage_estimator="grpo",
        rewards_normalization=False,
    )
    samples = [
        Sample(
            index=i,
            rollout_id=i,
            tokens=[7] * 16,
            response_length=4,
            loss_mask=[1, 0, 0, 1],
            reward={"score": float(i)},
            rollout_log_probs=[-1.0] * 4,
            rollout_routed_experts=np.ones((15, 86, 10), dtype=np.int32),
        )
        for i in range(2)
    ]
    samples[1].rollout_routed_experts = None if routes is None else np.ones((rows, 86, 10), dtype=np.int32)
    expected = (
        f"ERNIE55 invalid inline routing rows at position=1: rows={rows} "
        f"expected=15 (len(tokens) - 1) tokens=16 response=4"
    )
    with pytest.raises(ValueError, match=re.escape(expected) + "$") as raised:
        convert_samples_to_train_data(args, samples, {}, None, None)
    assert "7, 7" not in str(raised.value)


def test_grpo_rewards_and_mask_sums_follow_each_rollout_across_dp_shards(ep):
    """GRPO normalizes one reward per rollout within its prompt group, and the loss divides each
    sample by its whole rollout's mask sum. A multi-turn rollout's siblings can land on different
    DP ranks, so after the split every shard row must still carry its own rollout's normalized
    reward and mask sum -- not a per-shard or per-sample recomputation."""
    import numpy as np

    from miles.ray.rollout.train_data_conversion import convert_samples_to_train_data, split_train_data_by_dp
    from miles.utils.dp_schedule import TrainParallelConfig
    from miles.utils.types import Sample

    _, args = _full60_profile(rollout.get_parallel_state())
    vars(args).update(
        ernie55_physical_routing_payload=True,
        use_rollout_routing_replay=True,
        use_output_store=False,
        use_rollout_indexer_replay=False,
        rollout_top_logprobs_num=0,
        reward_key="score",
        length_penalty_coeff=0,
        advantage_estimator="grpo",
        rewards_normalization=True,
        grpo_std_normalization=True,
        global_batch_size=6,
    )
    # Rollout 0 is a two-turn trajectory; rollouts 0-2 answer prompt 0, rollouts 3-5 prompt 1.
    rollout_ids = [0, 3, 0, 1, 4, 2, 5, 4]
    groups = {0: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1}
    scores = {0: 1.0, 1: 0.0, 2: 0.0, 3: 1.0, 4: 1.0, 5: 0.0}
    masks = [
        [1, 0, 0, 1],
        [1, 1, 1, 1],
        [0, 1, 1, 1],
        [1, 1, 0, 0],
        [1, 0, 1, 0],
        [1, 1, 1, 0],
        [0, 0, 0, 1],
        [1, 1, 1, 1],
    ]
    samples = [
        Sample(
            index=i,
            rollout_id=rid,
            group_index=groups[rid],
            tokens=[1] * (9 + i),
            response_length=4,
            loss_mask=masks[i],
            reward={"score": scores[rid]},
            rollout_log_probs=[-1.0] * 4,
            rollout_routed_experts=np.ones((8 + i, 86, 10), dtype=np.int32),
        )
        for i, rid in enumerate(rollout_ids)
    ]
    data = convert_samples_to_train_data(args, samples, {}, None, None)
    expected_reward = {}
    for group in (0, 1):
        rids = [rid for rid in sorted(groups) if groups[rid] == group]
        values = torch.tensor([scores[rid] for rid in rids])
        normalized = (values - values.mean()) / (values.std() + 1e-6)
        expected_reward.update(zip(rids, normalized.tolist(), strict=True))
    expected_sum = {rid: sum(sum(m) for r, m in zip(rollout_ids, masks, strict=True) if r == rid) for rid in groups}
    # Each rollout's mask sum differs from at least one of its rows' own sums, so a per-row value is caught.
    assert expected_sum[0] != sum(masks[0]) and expected_sum[4] != sum(masks[4])
    assert data["rewards"] == pytest.approx([expected_reward[rid] for rid in rollout_ids], abs=1e-6)
    assert list(data["rollout_mask_sums"]) == [expected_sum[rid] for rid in rollout_ids]
    config = TrainParallelConfig(
        dp_size=2,
        cp_size=16,
        vpp_size=1,
        microbatch_group_size_per_vp_stage=None,
        independent_dp=False,
        supports_precomputed_schedule=True,
    )
    seen = []
    for shard in split_train_data_by_dp(args, data, config):
        for rid, reward, mask_sum, mask in zip(
            shard["rollout_ids"], shard["rewards"], shard["rollout_mask_sums"], shard["loss_masks"], strict=True
        ):
            assert reward == pytest.approx(expected_reward[rid], abs=1e-6)
            assert mask_sum == expected_sum[rid]
            seen.append((rid, list(mask)))
    assert sorted(seen) == sorted(zip(rollout_ids, masks, strict=True))


def test_weight_versions_follow_their_own_sample_and_routes_across_dp_shards(ep):
    """R3 only replays correctly if a sample's recorded routes and the weight version that produced
    them stay together. Both ride the DP split as per-sample lists (train_data_conversion.py:565-572),
    so after the split every shard row's weight version must still belong to the same sample as its
    route block -- a shift between the two lists would leave both lengths right and replay a rollout
    against weights it was never generated under."""
    import numpy as np

    from miles.ray.rollout.train_data_conversion import convert_samples_to_train_data, split_train_data_by_dp
    from miles.utils.dp_schedule import TrainParallelConfig
    from miles.utils.types import Sample

    _, args = _full60_profile(rollout.get_parallel_state())
    vars(args).update(
        ernie55_physical_routing_payload=True,
        use_rollout_routing_replay=True,
        use_output_store=False,
        use_rollout_indexer_replay=False,
        rollout_top_logprobs_num=0,
        reward_key="score",
        length_penalty_coeff=0,
        advantage_estimator="grpo",
        rewards_normalization=False,
        global_batch_size=8,
    )

    class _Call:
        # Stands in for the engine's weight-version record; only to_dict() is read.
        def __init__(self, version):
            self.version = version

        def to_dict(self):
            return {"weight_version": self.version}

    # Distinct per sample, and deliberately not in sample order, so a positional pairing is caught.
    versions = [7, 3, 11, 5, 2, 13, 1, 17]
    samples = [
        Sample(
            index=i,
            rollout_id=i // 2,
            tokens=[1] * (9 + i),
            response_length=4,
            loss_mask=[1, 0, 0, 1],
            reward={"score": float(i % 2)},
            rollout_log_probs=[-1.0] * 4,
            weight_versions=[_Call(version)],
            # Row 0 of every route block carries the sample's own version.
            rollout_routed_experts=np.full((8 + i, 86, 10), version, dtype=np.int32),
        )
        for i, version in enumerate(versions)
    ]
    data = convert_samples_to_train_data(args, samples, {}, None, None)
    assert data["weight_versions"] == [[{"weight_version": v}] for v in versions]
    config = TrainParallelConfig(
        dp_size=2,
        cp_size=16,
        vpp_size=1,
        microbatch_group_size_per_vp_stage=None,
        independent_dp=False,
        supports_precomputed_schedule=True,
    )
    seen = []
    for shard in split_train_data_by_dp(args, data, config):
        for calls, routes, tokens in zip(
            shard["weight_versions"], shard["rollout_routed_experts"], shard["tokens"], strict=True
        ):
            (call,) = calls
            version = call["weight_version"]
            # The routes this row replays were recorded under this row's own weight version.
            assert int(routes[0, 0, 0]) == version
            assert len(routes) == len(tokens) - 1
            seen.append(version)
    assert sorted(seen) == sorted(versions)


def test_rollout_scores_and_masks_stay_with_their_own_sample_through_the_dp_split(ep):
    """Routes and weight versions are pinned to their sample across the split, but every test that
    reaches this path sends the same constant rollout log-probs and the same loss mask for all
    samples, so a shuffle between the per-sample lists would leave both lengths right and go
    unseen. These columns decide which token each TIS ratio and each supervised row belongs to,
    so give every sample its own values and require all five lists -- tokens, response length,
    loss mask, rollout log-probs and route block -- to still describe one sample after the split.
    """
    import numpy as np

    from miles.ray.rollout.train_data_conversion import convert_samples_to_train_data, split_train_data_by_dp
    from miles.utils.dp_schedule import TrainParallelConfig
    from miles.utils.types import Sample

    _, args = _full60_profile(rollout.get_parallel_state())
    vars(args).update(
        ernie55_physical_routing_payload=True,
        use_rollout_routing_replay=True,
        use_output_store=False,
        use_rollout_indexer_replay=False,
        rollout_top_logprobs_num=0,
        reward_key="score",
        length_penalty_coeff=0,
        advantage_estimator="grpo",
        rewards_normalization=False,
        global_batch_size=8,
    )
    # Variable prompt lengths and variable response lengths, with rollout 0 a two-turn trajectory.
    rollout_ids = [0, 1, 0, 2, 3, 4, 5, 6]
    responses = [4, 6, 3, 5, 4, 7, 3, 6]
    # Distinct per sample and per position: sample i's scores are -(100 * (i + 1) + j).
    scores = [[-(100.0 * (i + 1) + j) for j in range(n)] for i, n in enumerate(responses)]
    # Distinct bit pattern per sample, so a mask borrowed from a neighbour changes the row count.
    masks = [[(i + j) % 2 for j in range(n)] for i, n in enumerate(responses)]
    samples = [
        Sample(
            index=i,
            rollout_id=rid,
            tokens=[1] * (9 + 3 * i),
            response_length=responses[i],
            loss_mask=masks[i],
            reward={"score": float(i % 2)},
            rollout_log_probs=scores[i],
            # Row 0 of the block carries the sample's own id, so a swapped block is caught.
            rollout_routed_experts=np.full((8 + 3 * i, 86, 10), i, dtype=np.int32),
        )
        for i, rid in enumerate(rollout_ids)
    ]
    by_sample = {9 + 3 * i: (responses[i], masks[i], scores[i], i) for i in range(len(samples))}
    assert len(by_sample) == len(samples)  # prompt length identifies the sample

    data = convert_samples_to_train_data(args, samples, {}, None, None)
    assert data["rollout_log_probs"] == scores
    assert data["loss_masks"] == masks

    config = TrainParallelConfig(
        dp_size=2,
        cp_size=16,
        vpp_size=1,
        microbatch_group_size_per_vp_stage=None,
        independent_dp=False,
        supports_precomputed_schedule=True,
    )
    seen = []
    for shard in split_train_data_by_dp(args, data, config):
        for tokens, response, mask, log_probs, routes in zip(
            shard["tokens"],
            shard["response_lengths"],
            shard["loss_masks"],
            shard["rollout_log_probs"],
            shard["rollout_routed_experts"],
            strict=True,
        ):
            expected_response, expected_mask, expected_scores, index = by_sample[len(tokens)]
            assert response == expected_response
            assert list(mask) == expected_mask
            assert list(log_probs) == expected_scores
            # R3 records one route row per predicted token of this very sample.
            assert len(routes) == len(tokens) - 1
            assert int(routes[0, 0, 0]) == index
            seen.append(index)
    assert sorted(seen) == list(range(len(samples)))


@pytest.mark.parametrize(
    "key,bad",
    [
        ("tokens", [[1]]),
        ("response_lengths", [3]),
        ("loss_masks", [None]),
        ("tokens", [[1, 2.5, 3]]),
        ("tokens", [[1, -2, 3]]),
        ("tokens", [[1, [2], 3]]),
        ("tokens", [[1, 1 << 64, 3]]),
        ("tokens", [torch.tensor([1.0, 2.0, 3.0])]),
        ("tokens", [torch.empty(3, dtype=torch.long, device="meta")]),
        ("loss_masks", [[0.5]]),
        ("loss_masks", [[2]]),
        ("loss_masks", [[float("nan")]]),
        ("loss_masks", [torch.tensor([-1])]),
        ("loss_masks", [[[1]]]),
        ("loss_masks", [torch.empty(1, device="meta")]),
        ("rollout_mask_sums", [0]),
        ("rollout_mask_sums", [1.5]),
        ("rollout_mask_sums", [1 << 24]),
        ("rollout_mask_sums", [[1]]),
        ("rollout_mask_sums", []),
        ("rollout_mask_sums", torch.empty(1, dtype=torch.long, device="meta")),
        ("rollout_log_probs", []),
        ("teacher_log_probs", [[0.0, 1.0]]),
        ("opd_reverse_kl", [None]),
        ("rollout_log_probs", [torch.empty(1, device="meta")]),
        ("teacher_log_probs", [torch.empty(1, device="meta")]),
    ],
)
def test_bad_shard_votes_before_cp_slicing(monkeypatch, ep, key, bad):
    _, args = _full60_profile(rollout.get_parallel_state())
    data = dict(
        total_lengths=[3],
        response_lengths=[1],
        tokens=[[1, 2, 3]],
        loss_masks=[[1]],
        micro_batch_indices=[[0]],
        num_microbatches=[1],
    )
    data[key] = bad
    calls = []
    monkeypatch.setattr(dist, "all_reduce", lambda tensor, **kw: calls.append(tensor.tolist()))
    with pytest.raises(ValueError, match="aligned rollout rows"):
        rollout.prepare_rollout_data(args, data, plan_full60_mok=True)
    assert len(calls) == 1 and calls[0][:5] == [1, 1, -1, 1, -1]
    assert "thd_padded_lengths" not in data


@pytest.mark.parametrize("response", [0, 2])
def test_full60_all_zero_tool_rows_are_not_padding(monkeypatch, ep, response):
    import numpy as np

    _, args = _full60_profile(rollout.get_parallel_state())
    monkeypatch.setattr(dist, "all_reduce", lambda tensor, **kwargs: None)
    mask = np.zeros(response, dtype=np.int32)
    mask.flags.writeable = False
    data = dict(
        total_lengths=[3],
        response_lengths=[response],
        tokens=[[1, 0, 3]],
        loss_masks=[mask],
        rollout_mask_sums=np.zeros(1, dtype=np.int64),
        micro_batch_indices=[[0]],
        num_microbatches=[1],
    )
    rollout.prepare_rollout_data(args, data, plan_full60_mok=True)
    (iterator,), _ = rollout.get_data_iterator(args, None, data)
    batch = rollout.get_batch(iterator, ["tokens", "total_lengths", "response_lengths", "loss_masks"])
    assert not batch["input_loss_masks"].any()
    assert not batch["padding_mask"][0, :3].any()
    assert batch["padding_mask"][0, 3:].all()


def _stored_routes(n, *, topk=10):
    from miles.utils.output_store.plan import RoutedExpertsSegments, Seg

    parts = tuple(
        SimpleNamespace(name=f"routed_experts.{a}-{b}", dtype="int32", shape=(n, b - a, topk))
        for a, b in [(0, 44), (44, 86)]
    )
    return RoutedExpertsSegments((Seg(SimpleNamespace(key="fixture", fields=parts), 0, n),))


@pytest.mark.parametrize("case", ["missing", "short", "width", "layers", "dtype", "mixed", "store_rows", "store_k"])
def test_r3_shard_rejects_invalid_routes_at_first_vote(monkeypatch, ep, case):
    import numpy as np

    _, args = _full60_profile(rollout.get_parallel_state())
    args.use_rollout_routing_replay = True
    inline = np.ones((2, 86, 10), dtype=np.int32)
    data = dict(
        total_lengths=[3, 3],
        response_lengths=[1, 1],
        tokens=[[1, 2, 3]] * 2,
        loss_masks=[[1], [1]],
        micro_batch_indices=[[0], [1]],
        num_microbatches=[2],
    )
    if case != "missing":
        data["rollout_routed_experts"] = {
            "short": [inline, inline[:1]],
            "width": [inline, inline[:, :, :9]],
            "layers": [inline, inline[:, :43]],
            "dtype": [inline, inline.astype(np.float32)],
            "mixed": [_stored_routes(2), inline],
            "store_rows": [_stored_routes(2), _stored_routes(1)],
            "store_k": [_stored_routes(2), _stored_routes(2, topk=9)],
        }[case]
    votes = []
    monkeypatch.setattr(dist, "all_reduce", lambda tensor, **kw: votes.append(tensor.tolist()))
    with pytest.raises(ValueError, match="aligned rollout rows"):
        rollout.prepare_rollout_data(args, data, plan_full60_mok=True)
    assert votes == [[1, 2, -2, 1, -1, 0, 0]]


def _r3_gloo_worker(rank, rendezvous):
    from datetime import timedelta
    from unittest.mock import patch

    import numpy as np

    from miles.backends.training_utils.replay.data import _local_inline_block
    from miles.ray.rollout.train_data_conversion import convert_samples_to_train_data, split_train_data_by_dp
    from miles.utils import object_store
    from miles.utils.dp_schedule import TrainParallelConfig
    from miles.utils.types import Sample

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=15))
    try:
        state = SimpleNamespace(
            cp=SimpleNamespace(rank=0, size=16),
            effective_dp=SimpleNamespace(rank=rank),
            ep=SimpleNamespace(group=dist.group.WORLD),
        )
        _, args = _full60_profile(state)
        state.vpp_size = 1
        state.tp = SimpleNamespace(rank=0, size=1)
        vars(args).update(
            delay_split_train_data_by_dp=False,
            global_batch_size=2,
            ernie55_physical_routing_payload=True,
            use_rollout_routing_replay=True,
            use_rollout_indexer_replay=False,
            use_output_store=False,
            rollout_top_logprobs_num=0,
            reward_key=None,
            length_penalty_coeff=0,
            advantage_estimator="grpo",
            rewards_normalization=False,
        )
        config = TrainParallelConfig(
            dp_size=2,
            cp_size=16,
            vpp_size=1,
            microbatch_group_size_per_vp_stage=None,
            independent_dp=False,
            supports_precomputed_schedule=True,
        )
        released = []
        n = (71, 9517)[rank]
        inline = np.ones((n - 1, 86, 10), dtype=np.int32)
        store = SimpleNamespace(get=lambda ref: ObjectStoreGetResult(ref, released.append))
        with (
            patch.object(rollout.current_platform, "current_device", return_value=torch.device("cpu")),
            patch.object(rollout, "get_parallel_state", return_value=state),
            patch.object(context_parallel, "get_parallel_state", return_value=state),
            patch.object(object_store, "get_instance", return_value=store),
        ):
            for i, mode in enumerate(["short", "inline", "store_short", "store"]):
                bad = mode.endswith("short")
                rows = n - 1 - int(bad and rank == 1)
                routes = _stored_routes(rows) if mode.startswith("store") else inline[:rows]
                shard = dict(
                    partition=[rank],
                    total_lengths=[71, 9517],
                    tokens=[[1] * n],
                    response_lengths=[2],
                    loss_masks=[[1, 0]],
                    rollout_routed_experts=[routes],
                    micro_batch_indices=[[0]],
                    num_microbatches=[1],
                )
                refs = [None, None]
                refs[rank] = shard
                if bad:
                    with pytest.raises(ValueError, match="aligned rollout rows"):
                        rollout.get_rollout_data(args, refs, train_parallel_config=config, plan_full60_mok=True)
                else:
                    data, lease = rollout.get_rollout_data(
                        args, refs, train_parallel_config=config, plan_full60_mok=True
                    )
                    with lease:
                        assert data["thd_padded_lengths"] == [16384]
                        result = data["rollout_routed_experts"][0]
                        if mode == "store":
                            assert result is routes
                        else:
                            assert result.shape == (n - 1, 86, 10)
                assert len(released) == i + 1 and released[-1] is shard
            # Complete, individually legal columns can still differ between replicas.
            # Exercise both directions and equal column counts with different field names.
            mismatches = [
                ("rollout_log_probs", None),
                (None, "teacher_log_probs"),
                ("opd_reverse_kl", "teacher_log_probs"),
            ]
            for pair in mismatches:
                asymmetric = dict(shard)
                if pair[rank] is not None:
                    asymmetric[pair[rank]] = [[0.0, 0.0]]
                refs[rank] = asymmetric
                with pytest.raises(ValueError, match="disagree on rollout score columns"):
                    rollout.get_rollout_data(args, refs, train_parallel_config=config, plan_full60_mok=True)
                assert released[-1] is asymmetric
            # Rank 1's response is outside CP0's slice. Reject its invalid
            # score on both peers before slicing, then reuse the group below.
            invalid = dict(shard, rollout_log_probs=[[-1.0, float("nan") if rank else -2.0]])
            refs[rank] = invalid
            with pytest.raises(ValueError, match="aligned rollout rows"):
                rollout.get_rollout_data(args, refs, train_parallel_config=config, plan_full60_mok=True)
            assert released[-1] is invalid
            invalid_mask = dict(shard, loss_masks=[[0, 0.5 if rank else 0]])
            refs[rank] = invalid_mask
            with pytest.raises(ValueError, match="aligned rollout rows"):
                rollout.get_rollout_data(args, refs, train_parallel_config=config, plan_full60_mok=True)
            assert released[-1] is invalid_mask
            malformed = dict(shard)
            if rank == 0:
                malformed["micro_batch_indices"] = [None]
            refs[rank] = malformed
            with pytest.raises(ValueError, match="matching EP schedules"):
                rollout.get_rollout_data(args, refs, train_parallel_config=config, plan_full60_mok=True)
            assert released[-1] is malformed
            # Equal microbatch boundaries do not imply equal loss denominators.
            for peer_counts in (None, [1]):
                asymmetric = dict(shard)
                if rank == 0 or peer_counts is not None:
                    asymmetric["num_rollouts"] = [2] if rank == 0 else peer_counts
                refs[rank] = asymmetric
                with pytest.raises(ValueError, match="per-step rollout counts"):
                    rollout.get_rollout_data(args, refs, train_parallel_config=config, plan_full60_mok=True)
                assert released[-1] is asymmetric
            # Drive the default converter and scheduler after the rejections. A 514-token
            # document inherits its peer's 16K slot: logit 511 scores token 512 across CP.
            samples = [
                Sample(
                    index=j,
                    tokens=[1] * length,
                    response_length=2,
                    reward=float(j),
                    loss_mask=[1, 0],
                    rollout_log_probs=[-2.0, -3.0],
                    rollout_routed_experts=np.ones((length - 1, 86, 10), dtype=np.int16),
                )
                for j, length in enumerate([514, 9517])
            ]
            raw = convert_samples_to_train_data(args, samples, {}, None, None)
            refs = split_train_data_by_dp(args, raw, config)
            data, lease = rollout.get_rollout_data(args, refs, train_parallel_config=config, plan_full60_mok=True)
            with lease:
                (iterator,), counts = rollout.get_data_iterator(args, None, data)
                assert counts == [1]
                batch = rollout.get_batch(
                    iterator, ["tokens", "total_lengths", "response_lengths", "loss_masks", "rollout_log_probs"]
                )
                assert batch["cu_seqlens_host"] == (0, 16384)
                assert batch["rollout_log_probs"][0].tolist() == ([-2.0] if rank == 0 else [])
                assert batch["input_loss_masks"].sum().item() == 0
                routes = _local_inline_block(data["rollout_routed_experts"][0], [(0, 512), (15872, 16384)], (3, 4))
                assert (routes[:512] == 1).all() and (routes[512:] == -1).all()
                assert (batch["tokens"].flatten() == (routes[:, 0, 0] != -1)).all()
            assert len(released) == 4 + len(mismatches) + 6 and released[-1] is refs[rank]
            # Interleaved siblings: two global rollouts in each step, but one then
            # two local microbatches. The second step must not use the sample count.
            ids = [0, 2, 1, 3, 2, 3]
            lengths = [71, 514, 9517, 32, 258, 257]
            samples = [
                Sample(
                    index=i,
                    rollout_id=rid,
                    tokens=[i + 1] * length,
                    response_length=2,
                    reward=float(rid),
                    loss_mask=[1, 0],
                    rollout_log_probs=[-1.0, -2.0],
                    rollout_routed_experts=np.full((length - 1, 86, 10), i + 1, dtype=np.int16),
                )
                for i, (rid, length) in enumerate(zip(ids, lengths, strict=True))
            ]
            # First appearance determines step membership: (0,2) would have odd size.
            samples[1], samples[2] = samples[2], samples[1]
            raw = convert_samples_to_train_data(args, samples, {}, None, None)
            refs = split_train_data_by_dp(args, raw, config)
            data, lease = rollout.get_rollout_data(args, refs, train_parallel_config=config, plan_full60_mok=True)
            with lease:
                (iterator,), counts = rollout.get_data_iterator(args, None, data)
                assert counts == [1, 2]
                assert rollout.get_num_rollouts(args, data, len(counts)) == [2, 2]
                expected = ([0, 1, 3], [2, 4, 5])[rank]
                for j, i in enumerate(expected):
                    batch = rollout.get_batch(iterator, ["tokens", "total_lengths", "response_lengths", "loss_masks"])
                    assert batch["cu_seqlens_host"] == (0, (16384, 8192, 8192)[j])
                    assert batch["tokens"].flatten()[0].item() == i + 1
                    assert data["rollout_routed_experts"][j][0, 3, 0].item() == i + 1
            assert released[-1] is refs[rank]
            dist.barrier()
    finally:
        dist.destroy_process_group()


def test_r3_bad_peer_releases_both_shards_and_next_batch_succeeds(tmp_path):
    torch.multiprocessing.spawn(_r3_gloo_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2, join=True)


@pytest.mark.parametrize(
    "lengths,order,steps",
    [
        (None, [[0]], [1]),
        ([71], [None], [1]),
        ([71], None, [1]),
        ([71], [[0]], None),
        ([71], [0], [1]),
        ([71], [[0]], 1),
    ],
)
def test_malformed_schedule_still_votes(monkeypatch, ep, lengths, order, steps):
    votes = []
    monkeypatch.setattr(dist, "all_reduce", lambda tensor, **kw: votes.append(tensor.tolist()))
    with pytest.raises(ValueError, match="matching EP schedules"):
        plan_ernie55_mok_slots(lengths, order, steps, ep_group=ep, cp_size=16)
    assert len(votes) == 1 and votes[0][0] == 1


@pytest.mark.parametrize("flag", ["use_rollout_logprobs", "use_tis", "get_mismatch_metrics"])
def test_required_rollout_scores_missing_before_cp(monkeypatch, ep, flag):
    _, args = _full60_profile(rollout.get_parallel_state())
    setattr(args, flag, True)
    votes = []
    monkeypatch.setattr(dist, "all_reduce", lambda tensor, **kw: votes.append(tensor.tolist()))
    data = dict(
        total_lengths=[3],
        response_lengths=[1],
        tokens=[[1, 2, 3]],
        loss_masks=[[1]],
        micro_batch_indices=[[0]],
        num_microbatches=[1],
    )
    with pytest.raises(ValueError, match="aligned rollout rows"):
        rollout.prepare_rollout_data(args, data, plan_full60_mok=True)
    assert len(votes) == 1 and votes[0][0] == 1


@pytest.mark.parametrize("key", ["rollout_log_probs", "teacher_log_probs", "opd_reverse_kl"])
@pytest.mark.parametrize("bad", ["nan", "inf", "overflow", "nested", "text", "object", "tuple"])
def test_invalid_score_row_votes_before_cp(monkeypatch, ep, key, bad):
    import numpy as np

    _, args = _full60_profile(rollout.get_parallel_state())
    votes = []
    monkeypatch.setattr(dist, "all_reduce", lambda tensor, **kw: votes.append(tensor.tolist()))
    # CP0 only owns the first prediction. The second must be validated too,
    # even if masked, since a later multiplication by zero cannot erase NaN.
    row = {
        "nan": [-2.0, float("nan")],
        "inf": torch.tensor([-2.0, -torch.inf]),
        "overflow": np.array([-2.0, 1e60]),
        "nested": [[-2.0], [-3.0]],
        "text": ["-2", "-3"],
        "object": np.array([-2.0, None], dtype=object),
        "tuple": (-2.0, -3.0),
    }[bad]
    data = dict(
        total_lengths=[258],
        response_lengths=[2],
        tokens=[[1] * 258],
        loss_masks=[[1, 0]],
        micro_batch_indices=[[0]],
        num_microbatches=[1],
    )
    data[key] = [row]
    with pytest.raises(ValueError, match="aligned rollout rows"):
        rollout.prepare_rollout_data(args, data, plan_full60_mok=True)
    assert len(votes) == 1 and votes[0][0] == 1
    assert "thd_padded_lengths" not in data and data[key][0] is row


def test_full60_scores_validate_target_dtype_without_changing_source():
    import numpy as np

    scores = np.array([0.0, -2.0, 3.4e38], dtype=np.float32)
    scores.flags.writeable = False
    assert rollout._valid_full60_scores(scores, 3, torch.float32)
    assert not rollout._valid_full60_scores(scores, 3, torch.bfloat16)
    assert rollout._valid_full60_scores(torch.tensor([-1.0], dtype=torch.bfloat16), 1, torch.float32)
    assert rollout._valid_full60_scores([], 0, torch.float32)
    assert not scores.flags.writeable and np.isfinite(scores).all()


def test_custom_tis_may_omit_rollout_scores(monkeypatch, ep):
    _, args = _full60_profile(rollout.get_parallel_state())
    args.use_tis = True
    args.custom_tis_function_path = "custom.tis"
    monkeypatch.setattr(dist, "all_reduce", lambda tensor, **kw: None)
    data = dict(
        total_lengths=[3],
        response_lengths=[1],
        tokens=[[1, 2, 3]],
        loss_masks=[[1]],
        micro_batch_indices=[[0]],
        num_microbatches=[1],
    )
    rollout.prepare_rollout_data(args, data, plan_full60_mok=True)
    assert data["thd_padded_lengths"] == [8192]


@pytest.mark.parametrize("rank", [0, 1, 15])
def test_numpy_score_columns_share_boundary_rows(monkeypatch, ep, rank):
    import numpy as np

    state = rollout.get_parallel_state()
    _, args = _full60_profile(state)
    state.cp.rank = rank
    args.use_rollout_logprobs = True
    votes = []
    monkeypatch.setattr(dist, "all_reduce", lambda tensor, **kw: votes.append(tensor.tolist()))
    fields = ("rollout_log_probs", "teacher_log_probs", "opd_reverse_kl")
    data = dict(
        total_lengths=[258],
        response_lengths=np.array([2]),
        tokens=[[1] * 258],
        loss_masks=[[1, 0]],
        micro_batch_indices=[[0]],
        num_microbatches=[1],
    )
    for key in fields:
        data[key] = [np.array([-2.0, -3.0], dtype=np.float32)]
    rollout.prepare_rollout_data(args, data, plan_full60_mok=True)
    assert votes == [[0, 1, -1, 1, -1, 7, -7], [1, -1, 0, 0, 256]]
    for key in fields:
        assert data[key][0].tolist() == {0: [-2.0], 1: [-3.0], 15: []}[rank]


@pytest.mark.parametrize("counts", [None, [], [2], [2, 0], [2, True], [2, 3], [2, 2, 2]])
def test_invalid_step_rollout_counts_vote_before_slicing(monkeypatch, ep, counts):
    _, args = _full60_profile(rollout.get_parallel_state())
    votes = []
    monkeypatch.setattr(dist, "all_reduce", lambda tensor, **kw: votes.append(tensor.tolist()))
    data = dict(
        total_lengths=[9, 11],
        response_lengths=[1, 1],
        tokens=[[1] * 9, [2] * 11],
        loss_masks=[[1], [1]],
        micro_batch_indices=[[0], [1]],
        num_microbatches=[1, 1],
        num_rollouts=counts,
    )
    with pytest.raises(ValueError, match="matching EP schedules"):
        rollout.prepare_rollout_data(args, data, plan_full60_mok=True)
    assert len(votes) == 1 and votes[0][0] == 1
    assert "thd_padded_lengths" not in data
