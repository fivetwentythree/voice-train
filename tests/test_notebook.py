"""Tests for the generated Colab notebook and :mod:`voice_train.build_notebook`."""

from __future__ import annotations

import ast
from pathlib import Path

import nbformat

from voice_train.build_notebook import DEFAULT_NOTEBOOK_PATH, build_colab_notebook

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = REPO_ROOT / DEFAULT_NOTEBOOK_PATH

# Required elements, asserted in the exact stage order requested by the pipeline.
REQUIRED_IN_ORDER: tuple[str, ...] = (
    "A100",
    "drive.mount",
    "transformers==5.27.0",
    "-DTRANSCRIBE_BUILD_TOOLS=ON",
    "#@param",
    "voice_train.audio_qc",
    "voice_train.baseline",
    "GO_FINETUNE",
    "TRY_HEX_REPLACEMENTS_FIRST",
    "Silero",
    "review_transcripts.csv",
    "SplitLeakageError",
    "voice_train.replay",
    "smoke-test",
    "voice_train.train_lora",
    "RESUME_FROM_DRIVE",
    "F16 Q8_0 Q5_K_M",
    '"voice_train.export_gguf", "export"',
    '"voice_train.verify", "gate"',
    "hex model import",
    "hex transcribe",
)


def _strip_magics(source: str) -> str:
    lines: list[str] = []
    for line in source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("!", "%")):
            indent = line[: len(line) - len(stripped)]
            lines.append(f"{indent}pass")
        else:
            lines.append(line)
    return "\n".join(lines)


def test_committed_notebook_matches_generator() -> None:
    assert NOTEBOOK_PATH.exists(), f"missing generated notebook: {NOTEBOOK_PATH}"
    committed = nbformat.read(NOTEBOOK_PATH, as_version=4)
    generated = build_colab_notebook()
    assert committed == generated


def test_notebook_passes_nbformat_validation() -> None:
    notebook = nbformat.read(NOTEBOOK_PATH, as_version=4)
    nbformat.validate(notebook)


def test_every_code_cell_parses_and_has_param_controls() -> None:
    notebook = nbformat.read(NOTEBOOK_PATH, as_version=4)
    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    assert len(code_cells) == 8
    for index, cell in enumerate(code_cells):
        ast.parse(_strip_magics(cell.source), filename=f"cell-{index}.py")
        assert "#@param" in cell.source, f"code cell {index} has no #@param control"


def test_required_stages_appear_in_exact_order() -> None:
    notebook = nbformat.read(NOTEBOOK_PATH, as_version=4)
    full_text = "\n".join(cell.source for cell in notebook.cells)
    cursor = -1
    for token in REQUIRED_IN_ORDER:
        position = full_text.find(token, cursor + 1)
        assert position > cursor, f"expected {token!r} after index {cursor} (found {position})"
        cursor = position


def test_notebook_cross_stage_contracts_and_guards() -> None:
    notebook = nbformat.read(NOTEBOOK_PATH, as_version=4)
    code_cells = [cell.source for cell in notebook.cells if cell.cell_type == "code"]
    full_code = "\n".join(code_cells)

    # Exact cross-worker filenames (no drift!)
    assert "manifest_raw.jsonl" in code_cells[3]
    assert "raw_manifest.jsonl" not in full_code
    assert "replay_train.jsonl" in code_cells[5]
    assert "deployment_gate_report.json" in code_cells[7]

    # Human review pauses block accidental 'Run all' before review
    assert "BASELINE_REVIEW_COMPLETE" in code_cells[1]
    assert "ingest_reviewed_csv" in code_cells[1]
    assert "REVIEW_COMPLETE" in code_cells[3]
    assert "if not REVIEW_COMPLETE:" in code_cells[3]

    # Mandatory smoke gate exercises full round-trip
    assert "--require-round-trip" in code_cells[4]
    assert "--download-stock" in code_cells[4]

    # Training forwards chosen language and transcript mode
    assert '"--language", LANGUAGE' in code_cells[5]
    assert '"--transcript-mode", TRANSCRIPT_MODE' in code_cells[5]

    # Stage 5 generates eval_results.json via PyTorch + transcribe-cli and packages hex_package/
    assert "benchmark_transcribe_cli" in code_cells[7]
    assert "transcribe_pytorch" in code_cells[7]
    assert 'base_dir="hex_package"' in code_cells[7]
    assert "test_clips" in code_cells[7]
    assert "custom-<16hex>.gguf" not in code_cells[7]
    assert "voice-train-verify hex-bench" in code_cells[7]
    # Non-English safety: general_records evaluated with their own language
    assert "rec.language or LANGUAGE" in code_cells[7]
    assert "language=general_lang" in code_cells[7]
    # Cell 2 guards existing human-reviewed CSV against overwrite
    assert "OVERWRITE_EXISTING_PREPARE" in code_cells[2]
    assert "if REVIEW_CSV.exists() and not OVERWRITE_EXISTING_PREPARE:" in code_cells[2]
    # Cell 3 calls dataset_pipeline.main in-process so SplitLeakageError is actually caught
    assert "dataset_pipeline.main(" in code_cells[3]


def test_every_cell_after_cell0_is_self_contained_for_resume() -> None:
    """Running Cell 0 followed by ANY Cell 1..7 must never hit an undefined NameError."""
    import builtins

    def _defined_names(tree: ast.AST) -> set[str]:
        defined: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                defined.add(node.name)
            elif isinstance(node, ast.arg):
                defined.add(node.arg)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    defined.add(alias.asname or alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    defined.add(alias.asname or alias.name)
            elif isinstance(node, ast.ExceptHandler) and node.name:
                defined.add(node.name)
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                defined.add(node.id)
        return defined

    def _loaded_names(tree: ast.AST) -> set[str]:
        return {
            node.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
        }

    notebook = nbformat.read(NOTEBOOK_PATH, as_version=4)
    code_cells = [cell.source for cell in notebook.cells if cell.cell_type == "code"]
    builtin_names = set(dir(builtins))
    cell0_tree = ast.parse(_strip_magics(code_cells[0]), filename="cell-0.py")
    cell0_defined = _defined_names(cell0_tree)

    for idx in range(1, len(code_cells)):
        tree = ast.parse(_strip_magics(code_cells[idx]), filename=f"cell-{idx}.py")
        local_defined = _defined_names(tree)
        loaded = _loaded_names(tree)
        undefined = loaded - local_defined - cell0_defined - builtin_names
        assert not undefined, f"Cell {idx} references undefined names on resume: {sorted(undefined)}"
