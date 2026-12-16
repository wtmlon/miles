import pytest
import torch
from torch import nn

from miles.backends.megatron_utils.replay_utils import assign_routed_experts_streams
from miles.utils.replay_base import BaseReplayManager
from miles_plugins.models.ernie55.replay import register_ernie55_router_streams, replay_ernie55_gates


@pytest.mark.parametrize("contiguous", [False, True])
@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("frozen", [False, True])
def test_shared_bridge_r3(monkeypatch, contiguous, normalize, frozen):
    from types import SimpleNamespace

    from megatron.bridge.models.ernie.modeling_ernie55.moe import Ernie55SplitFeatureRouter as BridgeRouter
    from miles.utils import replay_base

    monkeypatch.setattr(replay_base.current_platform, "current_device", lambda: torch.device("cpu"))
    manager = replay_base.RoutingReplayManager()
    manager.enabled = True
    router = BridgeRouter.__new__(BridgeRouter)
    nn.Module.__init__(router)
    router.config = SimpleNamespace(
        num_moe_experts=4,
        moe_z_loss_coeff=None,
        ernie_norm_topk_prob=normalize,
        ernie_router_bias_contiguous_cp_counts=contiguous,
        context_parallel_size=2,
    )
    router.layer_number, router.topk = 46, 2
    router.force_balance, router.frozen_expert_bias = False, frozen
    router.enable_expert_bias = True
    router.local_tokens_per_expert = torch.zeros(4)
    router._ernie_cp_bias_histograms = []
    router.cp_group = SimpleNamespace(size=lambda: 2, rank=lambda: 1)
    packed = SimpleNamespace(qkv_format="thd", cp_partition_mode="contiguous")
    router.expert_bias = torch.tensor([9.0, 0.0, 0.0, 0.0])
    router.routed_scaling_factor_param = nn.Parameter(torch.tensor([2.0, 3.0, 5.0, 7.0]))
    scores = torch.tensor([[1.0, 2.0, 4.0, 8.0]] * 3, requires_grad=True)
    padding = torch.tensor([[False, False, True]])
    native = BridgeRouter.routing
    with torch.no_grad():
        expected = native(router, scores, padding_mask=padding, packed_seq_params=packed)
    register_ernie55_router_streams(nn.Sequential(router), BridgeRouter, manager=manager)
    assert BridgeRouter.routing is native
    (replay,) = manager.replays
    manager.set_current(replay)
    with torch.no_grad():
        torch.testing.assert_close(router.routing(scores, padding, None, packed), expected)
    ids = torch.tensor([[1, 2], [-1, -1], [1, 1]])
    replay.top_indices_list = [ids]
    for stage in ("replay_forward", "replay_backward"):
        manager.stage = stage
        with torch.set_grad_enabled(stage == "replay_backward"):
            probs, routes = router.routing(scores, padding, None, packed)
            reference = replay_ernie55_gates(
                scores, router.expert_bias, router.routed_scaling_factor_param, ids, normalize=normalize
            )
            torch.testing.assert_close((probs, routes), reference)
    probs.sum().backward()
    assert (scores.grad[~routes] == 0).all() and torch.isfinite(scores.grad).all()
    assert replay.top_indices_list == [None]
    if frozen:
        # A failed attempt and retry both run grad-enabled recompute. The frozen
        # bias still selects fallback experts, but neither attempt may count rows.
        for _ in range(2):
            manager.clear_all()
            replay.top_indices_list = [ids]
            _, retried = router.routing(scores, padding, None, packed)
            assert retried[1].tolist() == [True, False, False, True]
            assert not router._ernie_cp_bias_histograms
            assert not router.local_tokens_per_expert.count_nonzero()
            torch.testing.assert_close(router.expert_bias, torch.tensor([9.0, 0.0, 0.0, 0.0]))
    elif contiguous:
        (histogram,) = router._ernie_cp_bias_histograms
        assert histogram.tolist() == [[0] * 4, [1] * 4]
    else:
        assert router.local_tokens_per_expert.tolist() == [1] * 4


@pytest.mark.parametrize("pp", [0, 1])
@pytest.mark.parametrize("defect", [None, "missing", "foreign", "empty", "stale"])
def test_full60_prewrap_r3(monkeypatch, pp, defect):
    from types import SimpleNamespace

    from megatron.bridge.models.ernie.modeling_ernie55.model import Ernie55HybridModel
    from megatron.bridge.models.ernie.modeling_ernie55.moe import Ernie55SplitFeatureRouter
    from miles.utils import replay_base
    from miles_plugins.models.ernie55.model import prepare_ernie55_model

    # Keep SDK module calls, pre-hooks, split-feature gating and routing. Skip distributed allocation.
    manager = replay_base.routing_replay_manager
    monkeypatch.setattr(manager, "enabled", True)
    monkeypatch.setattr(manager, "replays", [])
    monkeypatch.setattr(manager, "current", None)
    monkeypatch.setattr(manager, "stage", "replay_forward")
    monkeypatch.setattr(manager, "enable_check_replay_result", False)
    monkeypatch.setattr(replay_base.current_platform, "current_device", lambda: torch.device("cpu"))
    model = Ernie55HybridModel.__new__(Ernie55HybridModel)
    nn.Module.__init__(model)
    model.pg_collection = SimpleNamespace(pp=SimpleNamespace(rank=lambda: pp, size=lambda: 2))
    model.config = SimpleNamespace(
        num_layers=86,
        moe_megakernel_backend="mok",
        dsa_indexer_loss_coeff=0.0,
        context_parallel_size=16,
        num_moe_experts=32,
        moe_z_loss_coeff=None,
        ernie_norm_topk_prob=True,
        moe_input_jitter_eps=None,
        moe_router_force_load_balancing=False,
        moe_router_force_biased=None,
        ernie_router_bias_contiguous_cp_counts=False,
    )
    slots = list(range(3, 45, 2) if pp == 0 else range(45, 86, 2))
    if defect == "missing":
        slots.pop(10)
    elif defect == "foreign":
        slots[-1] = 45 if pp == 0 else 43
    elif defect == "empty":
        slots.clear()
    elif defect == "stale":
        manager.create_replay(stream_idx=slots[0])
    model.decoder = nn.ModuleList()
    for slot in slots:
        router = Ernie55SplitFeatureRouter.__new__(Ernie55SplitFeatureRouter)
        nn.Module.__init__(router)
        router.config = model.config
        router.layer_number, router.topk = slot + 1, 10
        router.force_balance, router.frozen_expert_bias = False, True
        router.expert_bias = torch.zeros(32)
        router.weight = nn.Parameter(torch.arange(32.0).reshape(-1, 1) / 32)
        router.weight_1 = nn.Parameter(torch.zeros(32, 1))
        router.routed_scaling_factor_param = nn.Parameter(torch.ones(32))
        model.decoder.append(router)
    if defect:
        before = list(manager.replays)
        with pytest.raises(ValueError, match="Full-60"):
            prepare_ernie55_model([model])
        assert manager.replays == before
        assert not any(r._forward_pre_hooks for r in model.decoder)
        return

    prepare_ernie55_model([model])
    registered = list(manager.replays)
    methods = [r.routing for r in model.decoder]
    prepare_ernie55_model([model])
    assert manager.replays == registered
    assert [r.routing for r in model.decoder] == methods
    assign_routed_experts_streams(manager.replays, [model])
    assert [r.stream_idx for r in registered] == slots
    for replay in registered:
        replay.top_indices_list = [((torch.arange(10) + replay.stream_idx) % 32).view(1, 10)]
    from torch.utils.checkpoint import checkpoint

    def stage_loss(hidden):
        loss = 0
        for router, replay in zip(model.decoder, registered, strict=True):
            probs, routes = router(hidden, padding_mask=torch.zeros(1, 1, dtype=torch.bool))
            assert manager.get_current() is replay
            expected = ((torch.arange(10) + replay.stream_idx) % 32).sort().values
            torch.testing.assert_close(routes[0].nonzero().flatten(), expected)
            loss = loss + (probs * torch.arange(32)).sum()
        return loss

    hidden = torch.ones(1, 1, 1, requires_grad=True)
    loss = checkpoint(stage_loss, hidden, use_reentrant=True)
    assert all((r.forward_index, r.backward_index) == (1, 0) for r in registered)
    manager.stage = "replay_backward"
    loss.backward()
    assert torch.isfinite(hidden.grad).all()
    assert all(router.weight.grad.count_nonzero() == 10 for router in model.decoder)
    assert all(r.top_indices_list == [None] for r in registered)


class Router(nn.Module):
    def __init__(self, layer_number):
        super().__init__()
        self.layer_number = layer_number

    def forward(self, value):
        return value


@pytest.mark.parametrize("first,last", [(4, 44), (46, 86)])
def test_pp2_router_uses_global_hybrid_slot(first, last):
    manager = BaseReplayManager()
    manager.enabled = True
    decoder = nn.Sequential(*(Router(i) for i in range(first, last + 1, 2)))
    register_ernie55_router_streams(decoder, Router, manager=manager)
    # An explicit layout must not consult the generic Transformer model split.
    assign_routed_experts_streams(manager.replays, None)
    assert [r.stream_idx for r in manager.replays] == list(range(first - 1, last, 2))
    for router, replay in zip(decoder, manager.replays, strict=True):
        router(None)
        assert manager.get_current() is replay


@pytest.mark.parametrize("numbers", [(4, 4), (3, 4)])
def test_bad_hybrid_numbering_fails_before_installing_hooks(numbers):
    manager = BaseReplayManager()
    manager.enabled = True
    decoder = nn.Sequential(*(Router(i) for i in numbers))
    with pytest.raises(ValueError, match="Invalid ERNIE55 hybrid router streams"):
        register_ernie55_router_streams(decoder, Router, manager=manager)
    assert not manager.replays


@pytest.mark.parametrize("normalize", [False, True])
def test_replay_uses_current_unbiased_gates_and_per_expert_scale(normalize):
    scores = torch.tensor([[1.0, 2.0, 4.0, 8.0], [8.0, 4.0, 2.0, 1.0]], requires_grad=True)
    scale = torch.tensor([2.0, 3.0, 5.0, 7.0], requires_grad=True)
    bias = torch.tensor([9.0, 0.0, 0.0, 0.0])
    # Row 0 forces different IDs than the native biased top-k; row 1 has no rollout route.
    ids = torch.tensor([[1, 2], [-1, -1]])
    probs, mask = replay_ernie55_gates(scores, bias, scale, ids, normalize=normalize)
    assert mask.tolist() == [[False, True, True, False], [True, True, False, False]]
    expected = torch.tensor([[0.0, 6.0, 20.0, 0.0], [16.0, 12.0, 0.0, 0.0]])
    if normalize:
        expected = expected / torch.tensor([[6.0], [12.0]])
    torch.testing.assert_close(probs, expected)
    probs.sum().backward()
    assert scores.grad[mask].abs().min() > 0
    assert torch.count_nonzero(scores.grad[~mask]) == 0
    assert scale.grad[3] == 0


@pytest.mark.parametrize("invalid", [[1, 1], [0, 4], [0, -1]])
def test_corrupt_ids_fall_back_to_bias_selected_native_gates(invalid):
    scores = torch.tensor([[1.0, 2.0, 4.0, 8.0]])
    bias = torch.tensor([9.0, 0.0, 0.0, 0.0])
    scale = torch.tensor([2.0, 3.0, 5.0, 7.0])
    reference = replay_ernie55_gates(scores, bias, scale, torch.tensor([[0, 3]]), normalize=True)
    actual = replay_ernie55_gates(scores, bias, scale, torch.tensor([invalid]), normalize=True)
    assert reference[1].tolist() == [[True, False, False, True]]
    torch.testing.assert_close(actual, reference)


def test_reentrant_recompute_consumes_matching_replay_and_keeps_gradients(monkeypatch):
    from torch.utils.checkpoint import checkpoint

    from miles.utils import replay_base

    monkeypatch.setattr(replay_base.current_platform, "current_device", lambda: torch.device("cpu"))
    manager = BaseReplayManager()
    manager.enabled = True
    replay = manager.create_replay(stream_idx=45)
    manager.set_current(replay)
    replay.top_indices_list = [torch.tensor([[1, 2]]), torch.tensor([[0, 3]])]
    scale = torch.tensor([2.0, 3.0, 5.0, 7.0])
    bias = torch.zeros(4)
    scores = [torch.tensor([[1.0, 2.0, 4.0, 8.0]], requires_grad=True) for _ in range(2)]
    seen = []

    def run(x):
        ids = manager.get_replay_indices(1, 2)
        seen.append(ids.tolist())
        return replay_ernie55_gates(x, bias, scale, ids, normalize=False)[0]

    # Mimic a no-grad rollout log-prob pass followed by the trainer rewind.
    manager.stage = "replay_forward"
    with torch.no_grad():
        for x in scores:
            run(x)
    manager.clear_all_forward()
    assert (replay.forward_index, replay.backward_index) == (0, 0)

    # Full-60 binds the D-attention context separately for each in-flight
    # checkpoint. With zero indexer loss the SDK must not cache scores or R3.
    from types import SimpleNamespace

    from megatron.bridge.models.ernie.modeling_ernie55.latent_mqa_core import Ernie55LatentMQACoreAttention
    from megatron.core.packed_seq_params import PackedSeqParams
    from megatron.core.recompute import current_checkpoint_topk_cache, with_checkpoint_topk_cache

    attention = Ernie55LatentMQACoreAttention.__new__(Ernie55LatentMQACoreAttention)
    nn.Module.__init__(attention)
    attention.config = SimpleNamespace(ernie_reuse_checkpoint_topk=True, dsa_indexer_scoring_relu=False)
    attention.loss_coeff, attention.index_topk = 0.0, 2
    cu = torch.tensor([0, 16], dtype=torch.int32)
    packed = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu,
        cu_seqlens_kv=cu,
        cu_seqlens_q_padded=cu,
        cu_seqlens_kv_padded=cu,
        max_seqlen_q=16,
        max_seqlen_kv=16,
    )
    contexts = []

    def cpu_hook(hook, *args, **kwargs):
        assert not kwargs.get("return_selected_scores") and "cached_topk" not in kwargs
        assert kwargs["cp_size"] == 16
        contexts.append(current_checkpoint_topk_cache())
        return torch.tensor([[[0, 1]]]), torch.tensor([2])

    attention._run_topk_hook = cpu_hook

    def group(x):
        assert current_checkpoint_topk_cache() == {}
        attention._fused_topk(
            x, x, x, x, x, cu, cu, False, packed_seq_params=packed, geometry=SimpleNamespace(cp_size=16, cp_rank=0)
        )
        assert current_checkpoint_topk_cache() == {}
        return run(x)

    outputs = [checkpoint(with_checkpoint_topk_cache(group), x, use_reentrant=True) for x in scores]
    manager.stage = "replay_backward"
    for output in outputs:
        output.sum().backward()
        assert current_checkpoint_topk_cache() is None
    assert len(contexts) == 4 and contexts[0] is not contexts[1]
    assert contexts[0] is contexts[2] and contexts[1] is contexts[3]
    assert seen == [[[1, 2]], [[0, 3]]] * 3
    assert (replay.forward_index, replay.backward_index) == (2, 2)
    assert replay.top_indices_list == [None, None]
    torch.testing.assert_close(scores[0].grad, torch.tensor([[0.0, 3.0, 5.0, 0.0]]))
    torch.testing.assert_close(scores[1].grad, torch.tensor([[2.0, 0.0, 0.0, 7.0]]))


def test_native_expert_bias_counts_replayed_nonpadding_rows_only_with_grad():
    from types import SimpleNamespace

    from megatron.core.transformer.moe.router import TopKRouter

    router = SimpleNamespace(enable_expert_bias=True, local_tokens_per_expert=torch.zeros(4))
    scores = torch.tensor([[1.0, 2.0, 4.0, 8.0], [8.0, 4.0, 2.0, 1.0]])
    _, mask = replay_ernie55_gates(
        scores,
        torch.zeros(4),
        torch.ones(4),
        torch.tensor([[0, 1], [-1, -1]]),
        normalize=True,
    )
    padding = torch.tensor([[False, True]])
    with torch.no_grad():
        TopKRouter._apply_expert_bias(router, mask, padding)
    torch.testing.assert_close(router.local_tokens_per_expert, torch.zeros(4))
    TopKRouter._apply_expert_bias(router, mask, padding)
    torch.testing.assert_close(router.local_tokens_per_expert, torch.tensor([1.0, 1.0, 0.0, 0.0]))


@pytest.mark.parametrize("pp", [0, 1])
@pytest.mark.parametrize("rank", [0, 1, 15])
@pytest.mark.parametrize("contiguous", [False, True])
def test_physical_reply_through_scheduled_pp_replay(tmp_path, monkeypatch, pp, rank, contiguous):
    """Map physical routes through a 44/42 split and both zigzag chunks, including terminal pads."""
    import json
    from types import SimpleNamespace

    import numpy as np
    import pybase64

    from miles.backends.training_utils import parallel
    from miles.backends.training_utils.data import rollout
    from miles.backends.training_utils.replay.data import (
        attach_replay_data,
        register_replay_list_sequential,
        stream_blocks,
    )
    from miles.rollout.generate_utils.generate_endpoint_utils import _merge_routed_experts
    from miles.rollout.generate_utils.tool_call_utils import append_observation_tokens
    from miles.utils.replay_base import RoutingReplayManager
    from miles.utils.routed_experts import decode_rollout_routed_experts, num_forwarded_rows
    from miles.utils.types import Sample

    config = dict(model_type="ernie5_5_moe", num_hidden_layers=43, first_k_dense_replace=1, num_experts_per_tok=10)
    (tmp_path / "config.json").write_text(json.dumps(config))
    args = SimpleNamespace(
        ernie55_physical_routing_payload=True,
        hf_checkpoint=str(tmp_path),
        use_output_store=False,
        num_layers=86,
        qkv_format="thd",
        allgather_cp=False,
        train_backend="megatron",
        backend=SimpleNamespace(sequence_parallel=False),
        data_pad_size_multiplier=128,
        save_debug_train_data=None,
        multimodal_token_space_processing=False,
        use_rollout_routing_replay=True,
        enable_witness=False,
        true_on_policy_mode=False,
        use_dynamic_global_batch_size=False,
    )
    state = SimpleNamespace(
        cp=SimpleNamespace(size=16, rank=rank),
        tp=SimpleNamespace(size=1, rank=0),
        ep=SimpleNamespace(group=object()),
        vpp_size=1,
    )
    monkeypatch.setattr(parallel, "_parallel_state", state)
    monkeypatch.setattr(rollout.current_platform, "current_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(rollout.current_platform, "dynamic_shapes", False)

    def reduce(tensor, group, op):
        assert group is state.ep.group and op == torch.distributed.ReduceOp.MAX
        if tensor.numel() == 6:
            # The DP peer needs a 16K slot for the first executed document only.
            tensor[-2] = 768

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)

    def encode(rows):
        return pybase64.b64encode(rows.astype("<i4", copy=False).tobytes()).decode()

    lengths = [8191, 514]
    routes = []
    masks = [[1, 1]]
    log_probs = [[-5.0, -6.0]]
    for n in lengths:
        physical = (
            np.arange(n, dtype=np.int32)[:, None, None]
            + np.arange(43, dtype=np.int32)[None, :, None]
            + np.arange(10, dtype=np.int32)
        ) % 51
        physical[:, 0] = 0
        physical[-1] = 63  # forwarded stop token must never appear in the replay column
        if n == 8191:
            routes.append(decode_rollout_routed_experts(args, encode(physical), n - 1, allow_extra_tail_row=True))
            continue
        # Two generated tokens, three forced tool tokens, then two generated tokens.
        # The retained prefix ends before the CP seam; the new reply crosses it.
        sample = Sample(
            tokens=list(range(1, 510)),
            response_length=2,
            loss_mask=[1, 1],
            rollout_log_probs=[-1.0, -2.0],
            response="",
            rollout_routed_experts=decode_rollout_routed_experts(args, encode(physical[:508]), 508),
        )
        append_observation_tokens(sample, [510, 511, 512], tokenizer=SimpleNamespace(decode=lambda _: ""))
        assert num_forwarded_rows(sample.rollout_routed_experts) == 508
        assert (sample.rollout_routed_experts[508:] == -1).all()
        output = {
            "meta_info": {"prompt_tokens": 512, "completion_tokens": 2, "routed_experts": encode(physical[508:-1])}
        }
        routes.append(_merge_routed_experts(args, sample, {"routed_experts_start_len": 508}, output))
        assert sample.loss_mask == [1, 1, 0, 0, 0]
        masks.append(sample.loss_mask + [1, 1])
        log_probs.append(sample.rollout_log_probs + [-3.0, -4.0])
    data = dict(
        tokens=[list(range(1, n + 1)) for n in lengths],
        total_lengths=lengths,
        response_lengths=[2, 7],
        loss_masks=masks,
        rollout_log_probs=log_probs,
        rollout_routed_experts=routes,
        micro_batch_indices=[[1], [0]],
        num_microbatches=[2],
        num_rollouts=[4],
    )
    rollout.prepare_rollout_data(args, data, plan_full60_mok=True)
    assert data["thd_padded_lengths"] == [8192, 16384]
    (iterator,), counts = rollout.get_data_iterator(args, None, data)
    manager = RoutingReplayManager()
    manager.enabled = True
    manager.register_replay_list_func = register_replay_list_sequential
    layers = range(1, 22) if pp == 0 else range(22, 43)
    from megatron.bridge.models.ernie.modeling_ernie55.model import Ernie55HybridModel
    from megatron.bridge.models.ernie.modeling_ernie55.moe import Ernie55SplitFeatureRouter
    from torch.utils.checkpoint import checkpoint

    from miles.backends.megatron_utils.parallel import get_packed_seq_params
    from miles_plugins.models.ernie55 import model as plugin

    state.cp.group = SimpleNamespace(size=lambda: 16, rank=lambda: rank)
    monkeypatch.setattr(plugin, "routing_replay_manager", manager)
    model = Ernie55HybridModel.__new__(Ernie55HybridModel)
    nn.Module.__init__(model)
    model.pg_collection = SimpleNamespace(pp=SimpleNamespace(rank=lambda: pp, size=lambda: 2))
    model.config = SimpleNamespace(
        num_layers=86,
        moe_megakernel_backend="mok",
        dsa_indexer_loss_coeff=0.0,
        context_parallel_size=16,
        cp_partition_mode="zigzag",
        ernie_cp_key_gather_inverse_grad=True,
        num_moe_experts=64,
        moe_z_loss_coeff=None,
        ernie_norm_topk_prob=True,
        moe_input_jitter_eps=None,
        moe_router_force_load_balancing=False,
        moe_router_force_biased=None,
        ernie_router_bias_contiguous_cp_counts=contiguous,
    )
    model.decoder = nn.ModuleList()
    for i in layers:
        router = Ernie55SplitFeatureRouter.__new__(Ernie55SplitFeatureRouter)
        nn.Module.__init__(router)
        router.config, router.cp_group = model.config, state.cp.group
        router.layer_number, router.topk = 2 * (i + 1), 10
        router.force_balance = router.frozen_expert_bias = False
        router.expert_bias = torch.zeros(64)
        router.enable_expert_bias = True
        router.local_tokens_per_expert = torch.zeros(64)
        router._ernie_cp_bias_histograms = []
        router.weight = nn.Parameter(torch.arange(64.0).reshape(-1, 1) / 64)
        router.weight_1 = nn.Parameter(torch.zeros(64, 1))
        router.routed_scaling_factor_param = nn.Parameter(torch.ones(64))
        model.decoder.append(router)
    plugin.prepare_ernie55_model([model])
    assign_routed_experts_streams(manager.replays, [model])
    blocks = stream_blocks(manager.replays)
    assert blocks == [(2 * i + 1, 2 * i + 2) for i in layers]
    try:
        attach_replay_data(
            manager,
            args=args,
            data_iterator=[iterator],
            num_microbatches=counts,
            rollout_data=data,
            blocks=blocks,
            sequence_first=True,
        )
        for scoring in (True, False):
            manager.clear_all_forward()
            iterator.reset()
            for ordinal, (n, slot) in enumerate([(514, 16384), (8191, 8192)]):
                manager.stage = "replay_forward"
                keys = ["tokens", "total_lengths", "response_lengths", "loss_masks", "rollout_log_probs"]
                batch = rollout.get_batch(iterator, keys)
                half = slot // 32
                pos = torch.cat([torch.arange(half) + c * half for c in (rank, 31 - rank)])
                torch.testing.assert_close(batch["tokens"].flatten(), torch.where(pos < n, pos + 1, 0))
                active = [507, 508, 512, 513] if n == 514 else [8189, 8190]
                assert torch.equal(batch["input_loss_masks"].flatten().bool(), torch.isin(pos, torch.tensor(active)))
                response = log_probs[1 - ordinal]
                start = n - len(response) - 1
                assert batch["rollout_log_probs"][0].tolist() == [
                    v for j, v in enumerate(response) if (pos == start + j).any()
                ]
                manager.wait_filled(ordinal)
                packed = get_packed_seq_params(batch, args, model.config)
                padding = batch["padding_mask"]
                torch.testing.assert_close(padding.flatten(), pos >= n)
                expected_counts = []
                for i, replay in zip(layers, manager.replays, strict=True):
                    recorded = replay.top_indices_list[ordinal]
                    assert (recorded[pos >= n - 1] == -1).all()
                    ids = (pos[:, None] + i + torch.arange(10)) % 51
                    ids[pos >= n - 1] = torch.arange(63, 53, -1)
                    # Independent oracle: last natural row counts even without replay, physical pads never do.
                    bins = ids[pos < n] + (pos[pos < n, None] // len(pos)) * 64
                    counts = torch.bincount(bins.flatten(), minlength=16 * 64).reshape(16, 64)
                    expected_counts.append((ids, counts.int()))

                previous = [r.local_tokens_per_expert.clone() for r in model.decoder]

                def stage_loss(
                    hidden,
                    _expected_counts=expected_counts,
                    _previous=previous,
                    _padding=padding,
                    _packed=packed,
                    _scoring=scoring,
                    _ordinal=ordinal,
                ):
                    loss = 0
                    for router, (ids, counts), prior in zip(model.decoder, _expected_counts, _previous, strict=True):
                        probs, routes = router(hidden, padding_mask=_padding.T, packed_seq_params=_packed)
                        assert manager.get_current() is router.routing_replay
                        assert routes.gather(1, ids).all() and (routes.sum(1) == 10).all()
                        hist = router._ernie_cp_bias_histograms
                        if contiguous:
                            assert len(hist) == (0 if _scoring else _ordinal + int(torch.is_grad_enabled()))
                            if torch.is_grad_enabled():
                                torch.testing.assert_close(hist[-1], counts)
                        else:
                            assert not hist
                            delta = counts.sum(0) if torch.is_grad_enabled() else 0
                            torch.testing.assert_close(router.local_tokens_per_expert, prior + delta)
                        loss = loss + (probs * torch.arange(64) * (~_padding).T).sum()
                    return loss

                hidden = torch.ones(len(pos), 1, 1, requires_grad=True)
                if scoring:
                    with torch.no_grad():
                        stage_loss(hidden)
                else:
                    loss = checkpoint(stage_loss, hidden, use_reentrant=True)
                    manager.stage = "replay_backward"
                    loss.backward()
                    assert torch.isfinite(hidden.grad).all()
                    assert not hidden.grad[pos >= n].count_nonzero()
                    if (pos < n).any():
                        assert hidden.grad.count_nonzero()
                assert all(r.forward_index == ordinal + 1 for r in manager.replays)
                assert all(r.backward_index == (0 if scoring else ordinal + 1) for r in manager.replays)
        assert all(r.top_indices_list == [None, None] for r in manager.replays)
    finally:
        manager.clear_all()
        if manager._worker is not None:
            manager._worker.shutdown(wait=True)
