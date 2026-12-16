import json
from types import SimpleNamespace

import numpy as np
import pybase64
import pytest

from miles.rollout.generate_utils.generate_endpoint_utils import (
    _merge_routed_experts,
    get_routed_experts_from_response,
)
from miles.utils.routed_experts import decode_ernie55_routed_experts, num_forwarded_rows
from miles.utils.types import Sample


def _encode(physical):
    return pybase64.b64encode(physical.astype("<i4").tobytes()).decode()


def _decode(physical, num_rows):
    payload = _encode(physical)
    return decode_ernie55_routed_experts(payload, num_rows, num_hidden_layers=43, first_k_dense_replace=1, topk=10)


def test_open_source_payload_maps_physical_layers_before_prefix_merge():
    physical = (np.arange(5 * 43 * 10).reshape(5, 43, 10) % 511) + 1
    physical[:, 0] = 0  # SGLang reserves a capture slot for the leading dense layer.
    prefix = _decode(physical[:3], 3)
    patch = _decode(physical[3:], 2)
    hybrid = np.concatenate([prefix, patch])

    assert hybrid.shape == (5, 86, 10)
    assert hybrid.dtype == np.int32
    np.testing.assert_array_equal(hybrid[:, 3::2], physical[:, 1:])
    assert (hybrid[:, 0::2] == -1).all()
    assert (hybrid[:, 1] == -1).all()
    assert num_forwarded_rows(np.pad(hybrid, ((0, 1), (0, 0), (0, 0)), constant_values=-1)) == 5


def test_response_integration_decodes_before_incremental_merge(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            dict(
                model_type="ernie5_5_moe",
                num_hidden_layers=43,
                first_k_dense_replace=1,
                num_experts_per_tok=10,
            )
        )
    )
    args = SimpleNamespace(
        ernie55_physical_routing_payload=True,
        hf_checkpoint=str(tmp_path),
        use_output_store=False,
        num_layers=86,
    )
    physical = (np.arange(5 * 43 * 10).reshape(5, 43, 10) % 511) + 1
    prefix = get_routed_experts_from_response(args, {"meta_info": {"routed_experts": _encode(physical[:3])}}, 3)
    sample = Sample(rollout_routed_experts=prefix)
    output = {"meta_info": {"prompt_tokens": 4, "completion_tokens": 2, "routed_experts": _encode(physical[3:])}}
    merged = _merge_routed_experts(args, sample, {"routed_experts_start_len": 3}, output)
    np.testing.assert_array_equal(merged, _decode(physical, 5))


@pytest.mark.parametrize("shape", [(5, 86, 10), (5, 43, 9), (6, 43, 10)])
def test_rejects_wrong_axis_topk_and_extra_terminal_row(shape):
    with pytest.raises(ValueError, match="expected"):
        _decode(np.ones(shape), 5)


def test_dense_slot_cannot_hide_missing_capture():
    physical = np.zeros((1, 43, 10), dtype=np.int32)
    physical[:, 0] = 1
    with pytest.raises(ValueError, match="no captured"):
        _decode(physical, 1)


def test_empty_increment_keeps_axis_and_topk():
    assert _decode(np.empty((0, 43, 10)), 0).shape == (0, 86, 10)


@pytest.mark.parametrize("num_rows", [0, 1, 257])
def test_physical_stop_tail_is_opt_in_and_exact(tmp_path, num_rows):
    from miles.utils.routed_experts import decode_rollout_routed_experts

    (tmp_path / "config.json").write_text(
        json.dumps(
            dict(
                model_type="ernie5_5_moe",
                num_hidden_layers=43,
                first_k_dense_replace=1,
                num_experts_per_tok=10,
            )
        )
    )
    args = SimpleNamespace(
        ernie55_physical_routing_payload=True,
        hf_checkpoint=str(tmp_path),
        use_output_store=False,
        num_layers=86,
    )
    raw = np.arange((num_rows + 2) * 43 * 10).reshape(-1, 43, 10) % 512
    payload = _encode(raw[:-1])
    with pytest.raises(ValueError, match="expected"):
        decode_rollout_routed_experts(args, payload, num_rows)
    with pytest.raises(ValueError, match="expected"):
        decode_rollout_routed_experts(args, _encode(raw), num_rows, allow_extra_tail_row=True)
    actual = decode_rollout_routed_experts(args, payload, num_rows, allow_extra_tail_row=True)
    np.testing.assert_array_equal(actual, _decode(raw[:num_rows], num_rows))
    # The dropped stop token cannot make an otherwise empty capture look valid.
    if num_rows:
        raw[:num_rows] = 0
        with pytest.raises(ValueError, match="no captured"):
            decode_rollout_routed_experts(args, _encode(raw[:-1]), num_rows, allow_extra_tail_row=True)
