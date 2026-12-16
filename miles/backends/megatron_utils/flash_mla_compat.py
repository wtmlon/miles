"""Adapt the installed FlashMLA build to the signature Megatron-LM's DSA path calls.

Megatron-LM's fused DSA sparse attention calls
``flash_mla.flash_mla_sparse_fwd(..., indexer_topk=...)``. That keyword only exists in the
nv_dev FlashMLA build; the public ``sgl-flash-mla`` wheel (the only build with a wheel for
the Miles venv's PyTorch) lacks it, and ``indexer_topk == 0`` -- the only value Miles uses
when ``MCORE_DSA_STABLE_INDEXER_TOPK`` is off -- is exactly its plain sparse-prefill call,
so the keyword can simply be dropped.

The wheel also carries two kernel sets behind ``use_legacy``. Its current sparse prefill
kernel only accepts ``d_qk == 512``; DSA/MLA feeds 576 (512 NoPE + 64 RoPE), which only the
legacy kernel set handles. Force ``use_legacy=True``; with ``return_log2_lse`` left at its
default the legacy kernel reports LSE in natural-log units, matching the nv_dev build.
"""

import functools
import inspect


def register_flash_mla_indexer_topk_shim() -> None:
    import flash_mla

    fwd = getattr(
        flash_mla, "flash_mla_sparse_fwd", None
    )  # config-access-exempt: flash_mla kernel availability varies by release
    if fwd is None or "indexer_topk" in inspect.signature(fwd).parameters:
        return

    force_legacy = "use_legacy" in inspect.signature(fwd).parameters

    @functools.wraps(fwd)
    def flash_mla_sparse_fwd(*args, indexer_topk: int = 0, **kwargs):
        if indexer_topk:
            raise NotImplementedError(
                "the installed flash_mla has no indexer LSE support "
                f"(requested indexer_topk={indexer_topk}); keep MCORE_DSA_STABLE_INDEXER_TOPK=0"
            )
        if force_legacy:
            kwargs.setdefault("use_legacy", True)
        return fwd(*args, **kwargs)

    flash_mla.flash_mla_sparse_fwd = flash_mla_sparse_fwd
