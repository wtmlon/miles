import os

import pytest
import torch.distributed as dist

from miles.utils.reloadable_process_group import ReloadableProcessGroup


@pytest.fixture
def gloo_group(tmp_path, monkeypatch):
    if dist.is_initialized():
        pytest.skip("needs to own the default process group")
    monkeypatch.setattr(ReloadableProcessGroup, "GROUPS", {})
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1)
    try:
        yield dist.new_group([0], backend="gloo")
    finally:
        dist.destroy_process_group()


def test_symmetric_memory_resolves_an_offload_wrapped_group_by_its_inner_name(gloo_group):
    """MoK's planner rendezvous reads group.group_name, a C++ property that __getattr__ never reaches;
    under --offload-train every Megatron group is this wrapper, and run 11 died there."""
    from torch.distributed._symmetric_memory import _resolve_group_name

    wrapped = ReloadableProcessGroup(gloo_group, (), {})
    assert gloo_group.group_name
    assert wrapped.group_name == gloo_group.group_name
    assert wrapped.group_desc == gloo_group.group_desc
    assert _resolve_group_name(wrapped) == gloo_group.group_name
    assert os.getpid() in ReloadableProcessGroup.GROUPS
