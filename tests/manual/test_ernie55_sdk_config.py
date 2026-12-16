"""Opt-in CPU configuration check against an installed external ERNIE SDK.

Set MILES_ERNIE55_CONFIG_CHECKPOINT to a local HF directory and hide all GPUs.
This reads config.json only; it neither reads weights nor constructs a model.
"""

import argparse
import ast
import copy
import os
from pathlib import Path

import pytest


@pytest.mark.skipif(
    not os.environ.get("MILES_ERNIE55_CONFIG_CHECKPOINT"), reason="requires an explicitly supplied local HF config"
)
def test_real_sdk_no_mtp_runtime_mapping_stops_at_cuda_guard(monkeypatch):
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "", "This check must run with all GPUs hidden"
    import torch
    from megatron.bridge import AutoBridge
    from tests.fast.fixtures.bridge_precision_fixtures import BRIDGE_PRECISION_ARG_DEFAULTS
    from tests.fast.plugins.test_ernie55_builder import _args
    from transformers import AutoConfig

    from miles.backends.megatron_utils.bridge_builder import BridgeStageBuilder
    from miles_plugins.models.ernie55.config import configure_ernie55_model_config

    def reject_cuda_initialization():
        raise AssertionError("GPU initialization is forbidden in this CPU configuration check")

    monkeypatch.setattr(torch.cuda, "_lazy_init", reject_cuda_initialization)
    checkpoint = os.environ["MILES_ERNIE55_CONFIG_CHECKPOINT"]
    source = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
    if not source.num_nextn_predict_layers and source.mtp_shared_last_layer:
        with pytest.raises(ValueError, match="mtp_shared_last_layer"):
            AutoBridge.from_hf_config(source).get_model_config()
    # This is a mapping fixture, NOT a rewritten input checkpoint or migrated weights.
    hf_config = copy.deepcopy(source)
    hf_config.num_nextn_predict_layers = 0
    hf_config.mtp_shared_last_layer = False
    bridge = AutoBridge.from_hf_config(hf_config)
    repo = Path(__file__).resolve().parents[2]

    def extract(path, name, namespace):
        tree = ast.parse(path.read_text())
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
        function.decorator_list = []
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
        return namespace[name]

    runtime_args = extract(
        repo / "tests/fast/backends/megatron_utils/conftest.py",
        "runtime_args",
        dict(argparse=argparse, BRIDGE_PRECISION_ARG_DEFAULTS=BRIDGE_PRECISION_ARG_DEFAULTS),
    )()
    runtime_args.backend.mtp_num_layers = None
    runtime_args.backend.seq_length = 128
    apply_runtime = extract(
        repo / "miles/backends/megatron_utils/model_provider.py",
        "_apply_bridge_runtime_config",
        dict(TrainerConfig=object),
    )
    hook_args = _args(**vars(runtime_args.backend))
    config = bridge.get_model_config()

    # Verify the real CPU boundary, not a successful GPU-dependent finalize.
    # Do not mock the dependency validator to pretend this config is GPU-verified.
    class ConfigOnlyBridge:
        def get_model_config(self):
            return config

    with pytest.raises(ValueError, match="dsa_kernel_backend=cudnn requires a CUDA device"):
        BridgeStageBuilder(
            bridge=ConfigOnlyBridge(),
            args=runtime_args,
            apply_runtime_config=apply_runtime,
            model_config_hook=lambda config: configure_ernie55_model_config(config, args=hook_args),
        )
    assert config.transformer.num_layers == 2 * hf_config.num_hidden_layers
    assert config.seq_length == 128
    assert config.transformer.params_dtype == torch.bfloat16
    assert config.transformer.mtp_num_layers is None
    assert config.transformer.context_parallel_size == 1
    assert config.transformer.moe_token_dispatcher_type == "alltoall"
    assert not torch.cuda.is_initialized()
