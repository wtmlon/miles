"""Decode SGLang's routed-experts payloads for rollout routing replay (R3).

SGLang returns raw int32 rows by default and, with ``--sglang-routed-experts-encoding zstd``,
its compressed payload (``sglang.srt.state_capturer.routed_experts_codec``), whose rows
arrive in the capturer's narrow host dtype; rollout keeps them that narrow and the
trainer widens them before padding. The codec is imported only for a zstd payload, so
Miles also runs on SGLang builds without it.
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pybase64

# Every dtype rollout routed-experts rows may hold: the zstd payload's host dtypes
# (``routed_experts_codec.ROUTED_EXPERTS_DTYPES``), which include the default int32.
ROUTED_EXPERTS_DTYPES = (np.dtype("|u1"), np.dtype("<i2"), np.dtype("<i4"))
# The zstd payload's magic; a base64 int32 payload cannot start with it.
_ZSTD_MAGIC = b"SGRE"


def num_forwarded_rows(rows: np.ndarray | None) -> int:
    """Rows a forward produced, leaving out the trailing -1 rows of tokens no forward ran yet.

    ``append_observation_tokens`` pads a tool observation with -1 rows; an incremental fetch starts
    at the first of them, so the next forward's rows replace them.
    """
    if rows is None or len(rows) == 0:
        return 0
    forwarded = np.flatnonzero(~(rows.reshape(len(rows), -1) == -1).all(axis=1))
    return int(forwarded[-1]) + 1 if forwarded.size else 0


def decode_routed_experts(
    payload: str, num_tokens: int, num_layers: int, *, allow_extra_tail_row: bool = False
) -> np.ndarray:
    """``[num_tokens, num_layers, topk]`` rows of a response's ``meta_info["routed_experts"]``.

    ``allow_extra_tail_row``: SGLang may also forward the final token at a stop edge;
    that row feeds no training position and is dropped.
    """
    if pybase64.b64decode(payload[:8])[:4] == _ZSTD_MAGIC:
        from sglang.srt.state_capturer.routed_experts_codec import decode_routed_experts as decode_zstd

        rows = decode_zstd(payload)
    else:
        rows = _decode_int32(payload, num_tokens, num_layers)
    if allow_extra_tail_row and rows.shape[0] == num_tokens + 1:
        rows = rows[:num_tokens]
    if rows.shape[:2] != (num_tokens, num_layers):
        raise ValueError(f"routed_experts rows {rows.shape} do not match ({num_tokens}, {num_layers}, topk)")
    assert rows.size == 0 or rows.any(), (
        "routed_experts payload is all zeros: the sglang engine did not capture routed experts "
        "(topk-bypassing --moe-runner-backend such as flashinfer_trtllm?)."
    )
    return rows


@lru_cache(maxsize=8)
def _ernie55_routing_shape(checkpoint: str) -> tuple[int, int, int]:
    config = json.loads((Path(checkpoint) / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "ernie5_5_moe":
        raise ValueError("ERNIE55 physical routing requires an ernie5_5_moe HF checkpoint")
    return config["num_hidden_layers"], config["first_k_dense_replace"], config["num_experts_per_tok"]


def decode_rollout_routed_experts(args, payload: str, num_rows: int, *, allow_extra_tail_row=False) -> np.ndarray:
    if getattr(
        args, "ernie55_physical_routing_payload", False
    ):  # config-access-exempt: optional ERNIE routing CLI flag varies by experiment
        if args.use_output_store:
            raise ValueError("ERNIE55 physical routing requires inline payloads, not --use-output-store")
        layers, dense, topk = _ernie55_routing_shape(args.hf_checkpoint)
        if args.num_layers != 2 * layers:
            raise ValueError(f"ERNIE55 physical routing requires {2 * layers} training hybrid slots")
        return decode_ernie55_routed_experts(
            payload,
            num_rows,
            num_hidden_layers=layers,
            first_k_dense_replace=dense,
            topk=topk,
            allow_extra_tail_row=allow_extra_tail_row,
        )
    return decode_routed_experts(payload, num_rows, args.num_layers, allow_extra_tail_row=allow_extra_tail_row)


def decode_ernie55_routed_experts(
    payload: str,
    num_rows: int,
    *,
    num_hidden_layers: int,
    first_k_dense_replace: int,
    topk: int,
    allow_extra_tail_row: bool = False,
) -> np.ndarray:
    """Map open-source SGLang's raw int32 physical layer axis to Bridge hybrid slots.

    ``num_rows`` is the number of forwarded rows in this reply, excluding the
    terminal token and any already-retained prefix. Bridge uses one attention
    and one MLP slot per physical layer; only routed MLP slots own replay data.
    """
    if num_rows < 0 or topk <= 0 or not 0 <= first_k_dense_replace < num_hidden_layers:
        raise ValueError("Invalid ERNIE55 routed-experts dimensions")
    flat = np.frombuffer(pybase64.b64decode(payload, validate=True), dtype="<i4")
    expected_shape = (num_rows, num_hidden_layers, topk)
    row_width = num_hidden_layers * topk
    # Only the caller that permits a forwarded stop token may discard one complete
    # physical row. Do so before checking capture validity or allocating hybrid slots.
    if allow_extra_tail_row and flat.size == (num_rows + 1) * row_width:
        flat = flat[: num_rows * row_width]
    if flat.size != num_rows * row_width:
        raise ValueError(f"ERNIE55 routed-experts payload has {flat.size} entries, expected {expected_shape}")
    physical = flat.reshape(expected_shape)
    routed = physical[:, first_k_dense_replace:]
    if routed.size and not routed.any():
        raise ValueError("ERNIE55 routed-experts payload contains no captured nonzero expert IDs")
    hybrid = np.full((num_rows, 2 * num_hidden_layers, topk), -1, dtype=np.int32)
    hybrid[:, 2 * first_k_dense_replace + 1 :: 2] = routed
    return hybrid


def _decode_int32(payload: str, num_tokens: int, num_layers: int) -> np.ndarray:
    """Raw int32 rows, whose topk is recovered from the payload length."""
    flat = np.frombuffer(pybase64.b64decode(payload, validate=True), dtype=np.int32)
    if flat.size == 0:  # no rows, so no topk to recover
        return flat.reshape(0, num_layers, 0)
    return flat.reshape(-1, num_layers, flat.size // (num_tokens * num_layers))
