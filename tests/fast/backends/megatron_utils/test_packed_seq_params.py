from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch

from miles.backends.megatron_utils import parallel

from miles.backends.megatron_utils.parallel import get_packed_seq_params


def test_thd_packed_seq_params_mark_every_packed_sample_for_mamba() -> None:
    # Three samples of 5, 2 and 4 tokens, then 5 tokens of padding appended as its own segment.
    cu_seqlens_host = (0, 5, 7, 11, 16)
    batch = {
        "cu_seqlens": torch.tensor(cu_seqlens_host, dtype=torch.int),
        "cu_seqlens_host": cu_seqlens_host,
        "max_seqlen": 5,
    }

    params = get_packed_seq_params(batch, Namespace(qkv_format="thd"))

    assert params.total_tokens == 16
    expected = torch.tensor([[0] * 5 + [1] * 2 + [2] * 4 + [3] * 5], dtype=torch.int32)
    torch.testing.assert_close(params.seq_idx, expected)


def test_ernie_cp1_keeps_generic_thd_metadata() -> None:
    boundaries = (0, 128)
    batch = {
        "cu_seqlens": torch.tensor(boundaries, dtype=torch.int32),
        "cu_seqlens_host": boundaries,
        "max_seqlen": 128,
    }
    config = SimpleNamespace(context_parallel_size=1, ernie_cp_key_gather_inverse_grad=False)
    params = get_packed_seq_params(batch, Namespace(qkv_format="thd"), config)
    assert params.cu_seqlens_q_padded is None
    assert not hasattr(params, "thd_cp_host_cu_seqlens_q")


def test_ernie_256k_cp16_prebuilds_real_sdk_geometry(monkeypatch) -> None:
    cp = pytest.importorskip("megatron.bridge.models.ernie.modeling_ernie55.context_parallel")
    if cp.load_cp_layout_api() is None:
        pytest.skip("requires the ERNIE zigzag CP Megatron SDK")

    cp_group = SimpleNamespace(size=lambda: 16, rank=lambda: 3)
    monkeypatch.setattr(parallel, "get_parallel_state", lambda: SimpleNamespace(cp=SimpleNamespace(group=cp_group)))
    boundaries = (0, 262144)
    batch = {
        "cu_seqlens": torch.tensor(boundaries, dtype=torch.int32),
        "cu_seqlens_host": boundaries,
        "max_seqlen": 262144,
        "tokens": torch.empty(1, 16384, dtype=torch.long),
    }
    config = SimpleNamespace(
        context_parallel_size=16, cp_partition_mode="zigzag", ernie_cp_key_gather_inverse_grad=True
    )
    params = get_packed_seq_params(batch, Namespace(qkv_format="thd", allgather_cp=False), config)
    assert batch["packed_seq_params"] is params
    assert params.cu_seqlens_q_padded is params.cu_seqlens_kv_padded is batch["cu_seqlens"]
    assert params.cp_partition_route is not None
    assert tuple(params.thd_cp_host_cu_seqlens_q) == tuple(params.thd_cp_host_cu_seqlens_kv) == boundaries

    # Force a failure if the layer tries to build, rather than reuse, the geometry.
    def fail_to_rebuild(*args, **kwargs):
        pytest.fail("D attention should reuse the prebuilt zigzag geometry")

    monkeypatch.setattr(
        cp.dsa_layout, "build_packed_allgather_cp_query_positions_and_key_reorder_from_host", fail_to_rebuild
    )
    geometry = cp.zigzag_cp_geometry(
        params, cp_group=cp_group, local_rows=16384, device=torch.device("cpu"), what="D attention", with_inverse=True
    )
    expected = torch.cat((torch.arange(3 * 8192, 4 * 8192), torch.arange(28 * 8192, 29 * 8192)))
    torch.testing.assert_close(geometry.query_positions, expected)
    torch.testing.assert_close(geometry.key_reorder_inverse[geometry.key_reorder], torch.arange(262144))
