"""CUDA IPC can only export a handle for cudaMalloc'd memory.

Under --offload-train the torch_memory_saver hook backs new allocations with cuMemCreate, and
cuIpcGetMemHandle rejects those with "allocation not created from malloc API function". The
flattened staging tensor the sender serializes is allocated at send time, so it must be built
outside the saver region or every colocated weight sync dies on the first bucket.
"""

import sys
import types

import pytest
import torch

from miles.backends.training_utils.weight_update.protocols import cuda_ipc


class _FakeSaver:
    """Stands in for torch_memory_saver; records whether the bypass is currently entered."""

    def __init__(self):
        self.active = False
        self.enters = 0

    def disable(self):
        saver = self

        class _Bypass:
            def __enter__(self):
                saver.active = True
                saver.enters += 1
                return self

            def __exit__(self, *exc):
                saver.active = False
                return False

        return _Bypass()


@pytest.fixture
def saver(monkeypatch):
    saver = _FakeSaver()
    module = types.ModuleType("torch_memory_saver")
    module.torch_memory_saver = saver
    monkeypatch.setitem(sys.modules, "torch_memory_saver", module)
    return saver


def _install_fake_transport(monkeypatch, saver, record):
    """Replace the bucket, the serializer and the collectives; record the saver state at the
    exact points that allocate and export the staging memory."""

    class _FakeBucket:
        def __init__(self, named_tensors):
            self._named_tensors = named_tensors

        def get_flattened_tensor(self):
            # The allocation whose backing memory decides whether IPC export can work.
            record.append(("allocate", saver.active))
            return torch.cat([t.flatten() for _, t in self._named_tensors])

        def get_metadata(self):
            return [name for name, _ in self._named_tensors]

    class _FakeSerializer:
        @staticmethod
        def serialize(obj, output_str=False):
            record.append(("export", saver.active))
            return "handle"

    monkeypatch.setattr(cuda_ipc, "FlattenedTensorBucket", _FakeBucket)
    monkeypatch.setattr(cuda_ipc, "MultiprocessingSerializer", _FakeSerializer)
    monkeypatch.setattr(cuda_ipc, "dist", _FakeDist(saver=saver, record=record))


class _FakeDist:
    # Rank 0 is not the gather source, so the send stops after gather_object and never
    # reaches the engine RPC -- the staging path is all this test is about.
    def __init__(self, saver=None, record=None):
        self._saver = saver
        self._record = record

    def get_rank(self):
        return 0

    def get_world_size(self, group=None):
        return 2

    def gather_object(self, obj, object_gather_list=None, dst=None, group=None):
        if self._record is not None:
            self._record.append(("gather", self._saver.active))
        return None


@pytest.mark.parametrize("offload_train", [True, False])
def test_ipc_staging_tensor_is_allocated_outside_the_memory_saver_region(monkeypatch, saver, offload_train):
    record: list[tuple[str, bool]] = []
    _install_fake_transport(monkeypatch, saver, record)

    futures, long_lived = cuda_ipc._send_to_colocated_engine(
        hf_named_tensors=[("a.weight", torch.zeros(4)), ("b.weight", torch.zeros(6))],
        ipc_engine=object(),
        ipc_gather_src=1,
        ipc_gather_group=object(),
        offload_train=offload_train,
    )

    assert futures == []
    # Both the allocation and the handle export must see the same region state, and that state
    # must be "bypassed" exactly when the saver owns the trainer's memory. The bypass must also
    # stop there: gather_object is a collective, and holding the saver disabled across it would
    # put every allocation it makes outside the saver's reach too.
    assert [step for step, _ in record] == ["allocate", "export", "gather"]
    assert record[:2] == [("allocate", offload_train), ("export", offload_train)]
    assert record[2] == ("gather", False)
    assert saver.enters == (1 if offload_train else 0)
    # The bypass is a scope, not a mode: it must be closed again before the send returns.
    assert saver.active is False
    assert len(long_lived) == 1


def test_ipc_staging_bypass_is_a_noop_without_offload(saver):
    with cuda_ipc._ipc_staging_bypass(False):
        assert saver.active is False
    assert saver.enters == 0


def test_ipc_staging_bypass_is_a_noop_when_saver_is_already_disabled(monkeypatch):
    """_update_receiver_weights holds torch_memory_saver.disable() around the whole update, so the
    staging bypass must not enter disable() a second time: the saver's active-region assert fires on
    a nested disable() and every colocated weight sync would die on the first bucket."""
    entered = []

    class _Impl:
        class _BinaryWrapper:
            class _Cdll:
                @staticmethod
                def tms_get_interesting_region():
                    return False

            cdll = _Cdll()

        _binary_wrapper = _BinaryWrapper()

    class _NestedDisableSaver:
        _impl = _Impl()

        def disable(self):
            entered.append(True)
            raise AssertionError("disable() should be called only when tms is active")

    module = types.ModuleType("torch_memory_saver")
    module.torch_memory_saver = _NestedDisableSaver()
    monkeypatch.setitem(sys.modules, "torch_memory_saver", module)

    with cuda_ipc._ipc_staging_bypass(True):
        pass
    assert entered == []


def _protocol_sending_staging(monkeypatch, staging, *, raises: Exception | None):
    """A sender whose transport is already done; only the release ordering is under test."""
    from argparse import Namespace
    from unittest.mock import MagicMock

    protocol = cuda_ipc.UpdateWeightFromTensor.__new__(cuda_ipc.UpdateWeightFromTensor)
    protocol.args = Namespace(offload_train=True)
    protocol.use_distribute = False
    protocol._ipc_engine = MagicMock()
    protocol._ipc_gather_src = 0
    protocol._ipc_gather_group = MagicMock(name="ipc_group")
    protocol._selector = "all"

    monkeypatch.setattr(cuda_ipc, "_send_to_colocated_engine", lambda **kwargs: ([object()], staging))
    monkeypatch.setattr(cuda_ipc.async_utils, "wait_futures", lambda futures: futures)

    def _check(results, is_lora=False):
        if raises is not None:
            raise raises

    monkeypatch.setattr(cuda_ipc, "check_weight_sync_results", _check)
    return protocol


def test_failed_import_still_holds_staging_storage_until_the_peer_barrier(monkeypatch):
    """A rank frees its staging storage once past the barrier, but the engines of *peer* ranks may
    still be importing from the IPC handles it exported. On the failure path the release used to
    run without the barrier, so one engine reporting a bad import could pull memory out from under
    a peer's in-flight import -- which surfaces as an illegal memory access, not as the original
    error. The barrier has to happen even when the import check raises."""
    staging = [{"flattened_tensor": torch.zeros(4)}]
    observed: list[str] = []
    monkeypatch.setattr(
        cuda_ipc,
        "dist",
        type("_D", (), {"barrier": staticmethod(lambda group=None: observed.append("barrier"))})(),
    )
    boom = RuntimeError("engine reported a failed import")
    protocol = _protocol_sending_staging(monkeypatch, staging, raises=boom)

    with pytest.raises(RuntimeError, match="failed import"):
        protocol.send_bucket([("weight", torch.zeros(1))])

    # The original failure must still reach the caller, but only after peers were released.
    assert observed == ["barrier"]


def test_successful_send_releases_staging_storage_after_the_barrier(monkeypatch):
    staging = [{"flattened_tensor": torch.zeros(4)}]
    observed: list[str] = []
    monkeypatch.setattr(
        cuda_ipc,
        "dist",
        type("_D", (), {"barrier": staticmethod(lambda group=None: observed.append("barrier"))})(),
    )
    protocol = _protocol_sending_staging(monkeypatch, staging, raises=None)

    protocol.send_bucket([("weight", torch.zeros(1))])

    assert observed == ["barrier"]


def test_every_dtype_group_of_a_bucket_is_staged_inside_one_bypass(monkeypatch, saver):
    """A real weight bucket is not one dtype. When the bucket implementation cannot take mixed
    dtypes the sender splits it by dtype and builds one staging tensor per group, exporting an IPC
    handle for each. So every group -- not just the first or the last -- has to be allocated inside
    the bypass and kept alive for the peer barrier, and the engine indexes the gathered payload by
    group position, so the handles must arrive one per group in that same order.
    """
    record: list[tuple[str, bool]] = []
    gathered: list = []

    class _FakeBucket:
        def __init__(self, named_tensors):
            self._named_tensors = named_tensors

        def get_flattened_tensor(self):
            record.append(("allocate", saver.active))
            return torch.cat([t.flatten().float() for _, t in self._named_tensors])

        def get_metadata(self):
            return [name for name, _ in self._named_tensors]

    class _FakeSerializer:
        @staticmethod
        def serialize(obj, output_str=False):
            record.append(("export", saver.active))
            # The handle has to name the payload it was taken from, or a mismatch is invisible.
            return tuple(obj["metadata"])

    class _FakeDist:
        def get_rank(self):
            return 0

        def get_world_size(self, group=None):
            return 2

        def gather_object(self, obj, object_gather_list=None, dst=None, group=None):
            record.append(("gather", saver.active))
            gathered.append(obj)
            return None

    monkeypatch.setattr(cuda_ipc, "FlattenedTensorBucket", _FakeBucket)
    monkeypatch.setattr(cuda_ipc, "MultiprocessingSerializer", _FakeSerializer)
    monkeypatch.setattr(cuda_ipc, "dist", _FakeDist())
    assert not getattr(_FakeBucket, "supports_multi_dtypes", False)  # otherwise there is one group

    # Interleaved dtypes, so grouping cannot be mistaken for the order they were handed in.
    named = [
        ("a.weight", torch.zeros(4, dtype=torch.bfloat16)),
        ("b.weight", torch.zeros(6, dtype=torch.float32)),
        ("c.weight", torch.zeros(2, dtype=torch.bfloat16)),
        ("d.weight", torch.zeros(3, dtype=torch.float16)),
        ("e.weight", torch.zeros(5, dtype=torch.float32)),
    ]
    futures, long_lived = cuda_ipc._send_to_colocated_engine(
        hf_named_tensors=named,
        ipc_engine=object(),
        ipc_gather_src=1,
        ipc_gather_group=object(),
        offload_train=True,
    )

    assert futures == []
    # Three groups: every allocation and every export inside the region, the collective outside.
    assert [step for step, _ in record] == ["allocate", "export"] * 3 + ["gather"]
    assert all(active for _, active in record[:-1])
    assert record[-1] == ("gather", False)
    # One scope for the whole bucket, reopened per bucket rather than left disabled.
    assert saver.enters == 1
    assert saver.active is False
    # Each group's storage is retained, and the handles arrive one per group, in group order.
    groups = [["a.weight", "c.weight"], ["b.weight", "e.weight"], ["d.weight"]]
    assert [data["metadata"] for data in long_lived] == groups
    assert gathered == [[tuple(names) for names in groups]]
