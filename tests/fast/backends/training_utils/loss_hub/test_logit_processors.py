from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch

from miles.backends.training_utils.data import context_parallel
from miles.backends.training_utils.loss.hub import logit_processors


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "lengths,responses,padding",
    [([17, 13, 9, 12], [16, 6, 0, 11], 7), ([5, 4], [4, 4], 0), ([7], [0], 0)],
)
def test_packed_response_views_preserve_values_and_gradients(monkeypatch, dtype, lengths, responses, padding):
    monkeypatch.setattr(logit_processors, "get_parallel_state", lambda: SimpleNamespace(cp=SimpleNamespace(size=1)))
    monkeypatch.setattr(context_parallel, "get_parallel_state", lambda: SimpleNamespace(cp=SimpleNamespace(size=1)))
    args = Namespace(qkv_format="thd", true_on_policy_mode=False, allgather_cp=False)
    logits = torch.randn(1, sum(lengths) + padding, 16, dtype=dtype, requires_grad=True)
    reference = logits.detach().clone().requires_grad_()
    tokens = [torch.arange(length) for length in lengths]
    chunks = list(
        logit_processors._iter_response_chunks(
            logits,
            args=args,
            unconcat_tokens=tokens,
            total_lengths=lengths,
            response_lengths=responses,
            include_response_indices=True,
        )
    )
    expected = []
    end = 0
    for i, (length, response) in enumerate(zip(lengths, responses, strict=True)):
        end += length
        expected.append(reference[0, end - response - 1 : end - 1])
        torch.testing.assert_close(chunks[i][0], expected[-1], rtol=0, atol=0)
        torch.testing.assert_close(chunks[i][1], tokens[i][-response:] if response else tokens[i][:0])
        assert list(chunks[i][2]) == list(range(response))
    sum((i + 1) * chunk[0].square().sum() for i, chunk in enumerate(chunks)).backward()
    sum((i + 1) * chunk.square().sum() for i, chunk in enumerate(expected)).backward()
    torch.testing.assert_close(logits.grad, reference.grad, rtol=0, atol=0)


def test_packed_response_backward_does_not_allocate_a_full_gradient_per_sample(monkeypatch):
    monkeypatch.setattr(logit_processors, "get_parallel_state", lambda: SimpleNamespace(cp=SimpleNamespace(size=1)))
    monkeypatch.setattr(context_parallel, "get_parallel_state", lambda: SimpleNamespace(cp=SimpleNamespace(size=1)))
    logits = torch.ones(1, 16 * 17 + 7, 256, requires_grad=True)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as profiler:
        chunks = logit_processors._iter_response_chunks(
            logits,
            args=Namespace(qkv_format="thd", true_on_policy_mode=False, allgather_cp=False),
            unconcat_tokens=[torch.arange(17) for _ in range(16)],
            total_lengths=[17] * 16,
            response_lengths=[16] * 16,
            include_response_indices=False,
        )
        sum(chunk.sum() for chunk, _, _ in chunks).backward()
    gradient_allocations = sum(
        event.cpu_memory_usage for event in profiler.events() if event.name == "aten::slice_backward"
    )
    assert gradient_allocations <= 2 * logits.numel() * logits.element_size()


class TestGetLogProbsAndEntropy:
    def test_stored_log_probs_forward_the_debug_grad_switch_from_training_args(
        self,
        monkeypatch: pytest.MonkeyPatch,
        fused_cross_entropy_calls: list[tuple[bool, bool]],
    ) -> None:
        """Stored log probabilities forward the debug grad contract from training arguments."""
        parallel_state = SimpleNamespace(
            tp=SimpleNamespace(rank=0, group=None),
            cp=SimpleNamespace(rank=0, size=1),
        )
        monkeypatch.setattr(logit_processors, "get_parallel_state", lambda: parallel_state)
        monkeypatch.setattr(context_parallel, "get_parallel_state", lambda: parallel_state)
        args = Namespace(
            log_probs_backend="torch",
            loss_type="policy_loss",
            qkv_format="thd",
            rollout_temperature=1.0,
            true_on_policy_mode=False,
            log_probs_chunk_size=-1,
            allgather_cp=False,
            debug_unified_grad_fused_logprob=True,
            train_backend="fsdp",
        )

        with torch.no_grad():
            result = logit_processors.get_log_probs_and_entropy(
                torch.randn(1, 4, 8),
                args=args,
                unconcat_tokens=[torch.tensor([0, 1, 2, 3])],
                total_lengths=[4],
                response_lengths=[3],
            )

        assert fused_cross_entropy_calls == [(True, True)]
        assert not result["log_probs"][0].requires_grad


@pytest.mark.parametrize("true_on_policy", [False, True])
@pytest.mark.parametrize("length,response,slot", [(71, 26, 8192), (4098, 3001, 131072), (9517, 4101, 16384)])
def test_scheduled_cp_scoring_matches_natural_response_and_gradient(
    monkeypatch, true_on_policy, length, response, slot
):
    from miles.backends.training_utils import parallel
    from miles.backends.training_utils.loss.hub.response_layout import PackedSlices

    vocab = 13
    args = Namespace(
        qkv_format="thd",
        train_backend="megatron",
        backend=Namespace(vocab_size=vocab, bf16=False, fp16=False, calculate_per_token_loss=False),
        true_on_policy_mode=true_on_policy,
        log_probs_backend="torch",
        log_probs_chunk_size=128,
        loss_type="policy_loss",
        rollout_temperature=1.0,
        allgather_cp=False,
        use_sampling_support_replay=False,
        debug_unified_grad_fused_logprob=False,
    )
    tokens = torch.arange(length) % vocab
    mask = (torch.arange(response) % 3 != 0).int()
    batch = dict(
        unconcat_tokens=[tokens], total_lengths=[length], response_lengths=[response], thd_padded_lengths=(slot,)
    )
    reference = torch.randn(length, vocab, generator=torch.Generator().manual_seed(9), requires_grad=True)
    start = length - response - 1
    natural = reference[start : length - 1].log_softmax(-1)
    expected = natural.gather(1, tokens[-response:, None]).flatten()
    (-(expected * mask).sum() / mask.sum()).backward()
    seen = []
    # Only tensor-parallel communication is stubbed: TP1 reductions are the identity.
    group = SimpleNamespace(rank=lambda: 0)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor, **kwargs: None)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 1)
    for rank in range(16):
        state = SimpleNamespace(
            cp=SimpleNamespace(size=16, rank=rank), tp=SimpleNamespace(size=1, rank=0, group=group)
        )
        monkeypatch.setattr(parallel, "_parallel_state", state)
        width = slot // 32
        pos = torch.cat([torch.arange(c * width, (c + 1) * width) for c in (rank, 31 - rank)])
        own = (pos >= start) & (pos < length - 1)
        indices = pos[own] - start
        seen.extend(indices.tolist())
        logits = torch.zeros(1, len(pos), vocab)
        logits[0, pos < length] = reference.detach()[pos[pos < length]]
        logits.requires_grad_()
        layout = PackedSlices.build(args, dict(batch, loss_masks=[mask]), logits)
        forward = layout.forward_log_probs(logits, with_entropy=False, use_sampling_mask=False)
        score, _ = layout.score(logits, with_entropy=False, entropy_requires_grad=False)
        values = logit_processors.get_values(logits[:, :, :1], args=args, **batch)["values"][0]
        torch.testing.assert_close(values, reference.detach()[pos[own], 0])
        torch.testing.assert_close(forward["log_probs"][0], expected.detach()[indices])
        torch.testing.assert_close(score, expected.detach()[indices])
        torch.testing.assert_close(layout.loss_masks(), mask[indices])
        torch.testing.assert_close(layout.rows_at_positions(lambda i, positions: positions), indices)
        loss = -layout.sum_of_sample_mean(score)
        (loss + logits.sum() * 0).backward()
        grad = torch.zeros_like(logits)
        grad[0, own] = reference.grad[pos[own]]
        torch.testing.assert_close(logits.grad, grad)
    assert sorted(seen) == list(range(response))
