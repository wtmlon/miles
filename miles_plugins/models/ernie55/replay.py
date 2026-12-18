"""Stage-local routing replay setup for the ERNIE55 Bridge decoder."""

import torch

from miles.utils.replay_base import routing_replay_manager


def replay_ernie55_gates(
    scores: torch.Tensor,
    expert_bias: torch.Tensor,
    expert_scale: torch.Tensor,
    replay_ids: torch.Tensor,
    *,
    normalize: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rollout IDs to the current split-feature gate scores.

    Rows without a valid top-k (including padding and the unforwarded terminal
    token) fall back to native selection. This helper neither counts tokens for
    bias updates nor decides when the replay cursor advances.
    """
    if replay_ids.ndim != 2 or replay_ids.size(0) != scores.size(0):
        raise ValueError("ERNIE55 replay IDs must have one top-k row per gate-score row")
    topk = replay_ids.size(-1)
    if not 0 < topk <= scores.size(-1):
        raise ValueError("ERNIE55 replay IDs must have a valid top-k width")
    biased_scores = scores + expert_bias
    native_ids = torch.topk(biased_scores, k=topk, dim=-1).indices
    ids, _ = _merge_replay_ids(replay_ids, native_ids, scores.size(-1))
    return _selected_gates(scores, expert_scale, ids, normalize)


def _selected_gates(scores, expert_scale, ids, normalize):
    gates = scores.gather(-1, ids)
    if normalize and ids.size(-1) > 1:
        gates = gates / (gates.sum(dim=-1, keepdim=True) + 1e-20)
    gates = gates * expert_scale[ids]
    return (
        torch.zeros_like(scores).scatter(-1, ids, gates),
        torch.zeros_like(scores, dtype=torch.bool).scatter(-1, ids, True),
    )


def _merge_replay_ids(replay_ids, native_ids, num_experts):
    ids = replay_ids.long()
    sorted_ids = ids.sort(dim=-1).values
    valid = (
        (sorted_ids[:, :1] >= 0)
        & (sorted_ids[:, -1:] < num_experts)
        & (sorted_ids[:, 1:] != sorted_ids[:, :-1]).all(dim=-1, keepdim=True)
    )
    return torch.where(valid, ids, native_ids), valid


def make_ernie55_topk_selector(manager):
    """Consume replay at Bridge's native selection point; do not recompute gates."""

    def select(biased_scores, topk):
        ids = manager.get_replay_indices(biased_scores.size(0), topk)
        native = torch.topk(biased_scores, k=topk, dim=-1).indices
        if ids is None:
            manager.record_indices(native)
            return native
        merged, valid = _merge_replay_ids(ids, native, biased_scores.size(-1))
        if manager.enable_check_replay_result and merged.numel():
            manager.check_replay_indices(native, torch.where(valid, merged, -1))
        if manager.replay_in_score_order:
            order = biased_scores.gather(-1, merged).argsort(dim=-1, descending=True, stable=True)
            merged = torch.where(valid, merged.gather(-1, order), native)
        return merged

    return select


def _install_shared_bridge_routing(router, manager, selector):
    """Instance-local compatibility for Bridge versions without the selector hook."""
    native = router.routing

    def routing(logits, padding_mask=None, input_ids=None, packed_seq_params=None):
        if not manager.enabled or manager.stage == "fallthrough" or router.force_balance:
            return native(logits, padding_mask=padding_mask, input_ids=input_ids, packed_seq_params=packed_seq_params)
        config = router.config
        scores = logits.reshape(-1, config.num_moe_experts).float()
        if padding_mask is not None:
            padding_mask = padding_mask.reshape(-1)
        scores = router.apply_z_loss(scores, padding_mask=padding_mask)
        ids = selector(scores + router.expert_bias, router.topk)
        probs, routes = _selected_gates(scores, router.routed_scaling_factor_param, ids, config.ernie_norm_topk_prob)
        if config.ernie_router_bias_contiguous_cp_counts and config.context_parallel_size > 1:
            if router.training and not router.frozen_expert_bias and torch.is_grad_enabled():
                from megatron.bridge.models.ernie.modeling_ernie55.router_bias_counts import contiguous_owner_histogram

                router._ernie_cp_bias_histograms.append(
                    contiguous_owner_histogram(ids, padding_mask, packed_seq_params, router.cp_group, scores.size(1))
                )
        elif not router.frozen_expert_bias:
            router._apply_expert_bias(routes, padding_mask=padding_mask)
        return probs, routes

    router.routing = routing


def register_ernie55_router_streams(
    decoder, router_type, *, manager=routing_replay_manager, expected_streams: range | None = None
) -> None:
    """Register decoder routers by their global hybrid MLP slot, not stage-local order.

    Only the main decoder owns rollout streams. The router's one-based layer
    number already includes HybridStack's PP offset. Call after construction,
    when MoELayer has assigned the number.
    """
    if not manager.enabled:
        return
    routers = [router for router in decoder.modules() if isinstance(router, router_type)]
    streams = [router.layer_number - 1 for router in routers]
    if expected_streams is not None:
        if sorted(streams) != list(expected_streams):
            raise ValueError(f"Full-60 R3 expected {expected_streams}, got hybrid streams {streams}")
        # Full-60 has one decoder per process. A repeated builder hook may reuse its
        # exact bindings, but must never append duplicate cursors or nest routing wrappers.
        bindings = [
            getattr(router, "routing_replay", None) for router in routers
        ]  # config-access-exempt: optional replay and routing hooks vary by plugin version
        if manager.replays or any(binding is not None for binding in bindings):
            if bindings == manager.replays and all(
                binding is not None and binding.stream_idx == stream
                for binding, stream in zip(bindings, streams, strict=True)
            ):
                return
            raise ValueError("Full-60 R3 found stale or partial router registrations before model wrapping")
    if any(idx < 1 or idx % 2 != 1 for idx in streams) or len(set(streams)) != len(streams):
        raise ValueError(f"Invalid ERNIE55 hybrid router streams: {streams}")
    selector = make_ernie55_topk_selector(manager)
    for router, stream in zip(routers, streams, strict=True):
        manager.register_to_module(router, "routing_replay", stream_idx=stream)
        if not hasattr(router_type, "_ernie55_topk_selector") and hasattr(
            router, "routing"
        ):  # config-access-exempt: optional replay and routing hooks vary by plugin version
            _install_shared_bridge_routing(router, manager, selector)
        else:
            router._ernie55_topk_selector = selector
