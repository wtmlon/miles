import ast
from dataclasses import dataclass, field
from functools import wraps
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

import pytest
import torch

from miles.backends.megatron_utils.bridge_builder import (
    BridgeStageBuilder,
    validate_bridge_builder_model_shape,
    validate_bridge_builder_options,
)
from miles.utils.args.configs.train import TrainConfig


@dataclass
class _Transformer:
    hidden_size: int = 8
    num_layers: int = 86
    num_attention_heads: int = 2
    ffn_hidden_size: int = 16
    tensor_model_parallel_size: int = 1
    context_parallel_size: int = 1
    fp8_param: bool = False
    fp4_param: bool = False


@dataclass
class _ModelConfig:
    transformer: _Transformer = field(default_factory=_Transformer)
    vocab_size: int = 17
    share_embeddings_and_output_weights: bool = False
    seq_length: int = 128
    pre_wrap_hooks: list = field(default_factory=list)
    post_wrap_hooks: list = field(default_factory=list)
    events: list = field(default_factory=list)

    def finalize(self):
        self.events.append("finalize")

    def get_builder_cls(self):
        return _Builder


class _Builder:
    def __init__(self, config):
        self.config = config

    def build_model(self, **kwargs):
        self.config.events.append(("build", kwargs))
        return torch.nn.Linear(8, 17)


def _stage_builder(config=None, runtime=None, hook=None):
    config = config or _ModelConfig()
    bridge = SimpleNamespace(get_model_config=lambda: config)
    return BridgeStageBuilder(
        bridge=bridge,
        args=SimpleNamespace(backend=SimpleNamespace(seq_length=128)),
        apply_runtime_config=runtime or (lambda view, args: None),
        model_config_hook=hook,
    )


def _options(**overrides):
    values = dict(
        train_backend="megatron",
        megatron_to_hf_mode="bridge",
        megatron_bridge_model_api="builder",
        custom_megatron_model_config_path=None,
        custom_model_provider_path=None,
        lora_rank=0,
        lora_adapter_path=None,
        multi_lora=False,
        enable_witness=False,
        backend=SimpleNamespace(seq_length=128),
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_provider_is_default_and_builder_is_opt_in():
    assert TrainConfig.model_fields["megatron_bridge_model_api"].default == "provider"
    validate_bridge_builder_options(_options(megatron_bridge_model_api="provider", megatron_to_hf_mode="raw"))
    validate_bridge_builder_options(_options())


@pytest.mark.parametrize(
    "overrides",
    [
        {"train_backend": "fsdp"},
        {"megatron_to_hf_mode": "raw"},
        {"custom_model_provider_path": "custom.provider"},
        {"lora_rank": 8},
        {"lora_adapter_path": "adapter"},
        {"multi_lora": True},
        {"enable_witness": True},
        {"megatron_bridge_model_api": "provider", "custom_megatron_model_config_path": "custom.config"},
    ],
)
def test_invalid_options_fail_before_build(overrides):
    with pytest.raises(ValueError):
        validate_bridge_builder_options(_options(**overrides))


def test_runtime_uses_declared_owner_and_preserves_hf_shape():
    config = _ModelConfig()

    def runtime(view, args):
        view.tensor_model_parallel_size = 2
        view.context_parallel_size = 4
        view.seq_length = 256
        view.unavailable_optional_feature = None
        assert view.hidden_size == 8
        assert not hasattr(view, "unavailable_optional_feature")
        config.events.append("runtime")

    def hook(model_config):
        assert model_config is config
        assert model_config.transformer.context_parallel_size == 4
        model_config.events.append("hook")

    _stage_builder(config=config, runtime=runtime, hook=hook)
    assert config.events == ["runtime", "hook", "finalize"]
    assert config.transformer.tensor_model_parallel_size == 2
    assert config.seq_length == 256
    assert config.transformer.hidden_size == 8
    assert config.vocab_size == 17
    assert "context_parallel_size" not in vars(config)
    assert "unavailable_optional_feature" not in vars(config)


def test_unknown_active_runtime_field_is_rejected():
    def runtime(view, args):
        view.unknown_feature = True

    with pytest.raises(ValueError, match="unknown_feature"):
        _stage_builder(runtime=runtime)


def test_single_stage_pg_flags_and_state_dict_names_are_preserved():
    config = _ModelConfig()
    builder = _stage_builder(config=config)
    group = object()
    model = builder.build(pg_collection=group, pre_process=False, post_process=True, vp_stage=3)
    assert isinstance(model, torch.nn.Linear)
    assert model.model_config is config
    assert set(model.state_dict()) == {"weight", "bias"}
    assert config.events[-1] == (
        "build",
        dict(pg_collection=group, pre_process=False, post_process=True, vp_stage=3),
    )


def test_missing_pg_is_rejected_without_calling_sdk():
    config = _ModelConfig()
    builder = _stage_builder(config=config)
    with pytest.raises(ValueError, match="ProcessGroupCollection"):
        builder.build(pg_collection=None, pre_process=True, post_process=True, vp_stage=None)
    assert config.events == ["finalize"]


def test_stage_local_pre_wrap_hook_runs_on_bare_model():
    def hook(models):
        assert len(models) == 1
        models[0].hook_ran = True
        return models

    config = _ModelConfig(pre_wrap_hooks=[hook])
    model = _stage_builder(config=config).build(
        pg_collection=object(), pre_process=True, post_process=True, vp_stage=None
    )
    assert model.hook_ran


@pytest.mark.parametrize("result", [None, [], [object()], [torch.nn.Identity(), torch.nn.Identity()]])
def test_bad_pre_wrap_hook_result_is_rejected(result):
    config = _ModelConfig(pre_wrap_hooks=[lambda models: result])
    with pytest.raises(TypeError, match="one-module list"):
        _stage_builder(config=config).build(pg_collection=object(), pre_process=True, post_process=True, vp_stage=None)


def test_distributed_stage_list_api_is_not_accepted(monkeypatch):
    monkeypatch.setattr(_Builder, "build_model", lambda self, **kwargs: [torch.nn.Identity()])
    with pytest.raises(TypeError, match="bare torch.nn.Module"):
        _stage_builder().build(pg_collection=object(), pre_process=True, post_process=True, vp_stage=None)


@pytest.mark.parametrize("feature", ["fp8_param", "fp4_param"])
def test_quantized_parameter_initialization_is_not_silently_skipped(feature):
    config = _ModelConfig(transformer=_Transformer(**{feature: True}))
    with pytest.raises(ValueError, match="low-precision parameter initialization"):
        _stage_builder(config=config)


def test_post_wrap_hook_is_rejected():
    with pytest.raises(ValueError, match="post_wrap_hooks"):
        _stage_builder(config=_ModelConfig(post_wrap_hooks=[lambda models: models]))


def test_config_hook_cannot_replace_authoritative_config():
    with pytest.raises(TypeError, match="return None"):
        _stage_builder(hook=lambda config: _ModelConfig())


def test_builder_shape_validation_uses_hybrid_positions():
    args = SimpleNamespace(
        num_layers=86,
        hidden_size=8,
        num_attention_heads=2,
        ffn_hidden_size=16,
        untie_embeddings_and_output_weights=True,
    )
    validate_bridge_builder_model_shape(args, _ModelConfig())
    args.num_layers = 43
    with pytest.raises(ValueError, match="num_layers=43.*86"):
        validate_bridge_builder_model_shape(args, _ModelConfig())


@pytest.fixture
def provider_dispatch():
    # Same isolation pattern as this directory's runtime-config fixture: execute
    # production orchestration without importing CUDA-only Megatron SDK modules.
    path = Path(__file__).resolve().parents[4] / "miles/backends/megatron_utils/model_provider.py"
    tree = ast.parse(path.read_text())
    function = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "get_model_provider_func"
    )
    installed = []
    namespace = dict(
        TrainerConfig=object,
        Literal=Literal,
        TransformerConfig=object,
        GPTModel=torch.nn.Module,
        BridgeStageBuilder=BridgeStageBuilder,
        validate_bridge_builder_options=validate_bridge_builder_options,
        wraps=wraps,
        _apply_bridge_runtime_config=lambda view, args: None,
        ModelCompanionInstallationUtils=SimpleNamespace(install=lambda **kwargs: installed.append(kwargs)),
    )
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    return namespace, installed


def test_dispatch_selects_builder_and_passes_pg_and_config_hook(provider_dispatch):
    namespace, installed = provider_dispatch
    config = _ModelConfig()
    namespace["load_auto_bridge"] = lambda path: SimpleNamespace(get_model_config=lambda: config)
    flat_args = object()
    namespace["compute_custom_function_config"] = lambda args, path: flat_args

    def hook(model_config, *, args):
        assert args is flat_args
        model_config.events.append("hook")

    namespace["load_function"] = lambda path: hook
    args = _options(custom_megatron_model_config_path="custom.config")
    args.hf_checkpoint = "local-checkpoint"
    provider = namespace["get_model_provider_func"](args)
    group = object()
    model = provider(pre_process=False, post_process=True, vp_stage=2, pg_collection=group, config=object())
    assert config.events[0:2] == ["hook", "finalize"]
    assert config.events[-1][1]["pg_collection"] is group
    assert installed == [dict(model=model, chunk_index=2)]


def test_dispatch_rejects_critic_before_hf_load(provider_dispatch):
    namespace, _ = provider_dispatch
    with pytest.raises(ValueError, match="critic"):
        namespace["get_model_provider_func"](_options(), role="critic")


def test_existing_provider_api_stays_selected_by_default(provider_dispatch):
    namespace, installed = provider_dispatch
    calls = []
    model = torch.nn.Identity()
    legacy = SimpleNamespace(
        finalize=lambda: calls.append("finalize"),
        provide=lambda **kwargs: (calls.append(kwargs) or model),
    )
    namespace["load_auto_bridge"] = lambda path: SimpleNamespace(
        to_megatron_provider=lambda **kwargs: (calls.append(kwargs) or legacy)
    )
    args = _options(megatron_bridge_model_api="provider")
    args.hf_checkpoint = "local-checkpoint"
    group = object()
    provider = namespace["get_model_provider_func"](args)
    assert provider(pg_collection=group) is model
    assert calls == [dict(load_weights=False), "finalize", dict(pre_process=True, post_process=True, vp_stage=None)]
    assert legacy._pg_collection is group
    assert len(installed) == 1
