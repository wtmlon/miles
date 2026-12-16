import ast
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[4]
_CP_HELPERS = {
    "all_gather_with_cp",
    "slice_log_prob_with_cp",
    "slice_with_cp",
    "get_logits_and_tokens_offset_with_cp",
    "get_sum_of_sample_mean",
}
_SLOT_KEYWORDS = {"thd_padded_length", "thd_padded_lengths", None}  # None is a **kwargs forward

# Paths Full-60 MoK never takes: GAE (critic PPO), all-gather CP, multimodal, tinker, FSDP.
_NOT_ON_A_SLOTTED_PATH = {
    ("miles/backends/training_utils/loss/hub/math_utils.py", "get_advantages_and_returns"),
    ("miles/backends/training_utils/data/context_parallel.py", "allgather_cp_redistribute"),
    ("miles/backends/training_utils/data/multimodal.py", "expand_multimodal_rollout_data_in_place"),
    ("miles/backends/training_utils/loss/hub/tinker_losses.py", "_local_response_values"),
    ("miles/backends/training_utils/data/rollout.py", "_compute_transform_like_token_ids"),
}


def _unslotted_calls(path: Path):
    def visit(node, function):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            function = node.name
        if isinstance(node, ast.Call):
            name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
            if name in _CP_HELPERS and not {k.arg for k in node.keywords} & _SLOT_KEYWORDS:
                yield function, name, node.lineno
        for child in ast.iter_child_nodes(node):
            yield from visit(child, function)

    yield from visit(ast.parse(path.read_text()), None)


def test_every_cp_gather_and_slice_on_the_training_path_carries_the_slot_length():
    """A CP helper called without thd_padded_length uses bare-length zigzag offsets, which disagree with
    the slot layout once samples are packed into Full-60 MoK slots; run 12 died at one such call in MIS."""
    files = sorted((_ROOT / "miles").rglob("*.py"))
    files.append(_ROOT / "examples/infra_features/train_infer_mismatch_helper/mis.py")
    offenders = [
        f"{rel}:{line} {function} -> {helper}"
        for path in files
        for rel in [path.relative_to(_ROOT).as_posix()]
        for function, helper, line in _unslotted_calls(path)
        if (rel, function) not in _NOT_ON_A_SLOTTED_PATH
    ]
    assert offenders == []
