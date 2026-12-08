"""Adapter merge, normalized BF16 export, GGUF conversion/quantization and Hex packaging.

Every invariant encoded here comes from ``docs/phase0_gguf_feasibility_report.md``
(§2 & §4) and the locked contracts in :mod:`voice_train.contracts`.  Colab-only
ML dependencies (``torch``, ``transformers``, ``peft``, ``gguf``) are imported
lazily inside the functions that need them so this module imports cleanly in
the local ``[dev]`` environment.
"""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
import unicodedata
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from voice_train.contracts import (
    BASE_PROMPT_SLOTS,
    BASE_PROMPT_TEMPLATE,
    CONVERTER_SKIP_EXACT,
    CONVERTER_SKIP_SUFFIXES,
    EXPECTED_CONVERTER_FLOAT_TENSORS,
    LABS_REQUIRED_QUANT_PRESETS,
    PINNED_BASE_MODEL_ID,
    PINNED_BASE_MODEL_REV,
    PINNED_TRANSCRIBE_CPP_COMMIT,
    PINNED_TRANSCRIBE_CPP_REPO,
    SUPPORTED_QUANT_PRESETS,
    ExportManifest,
    compute_file_sha256,
    hex_custom_model_id,
    save_json,
)

__all__ = [
    "build_transcribe_quantize",
    "convert_to_bf16_gguf",
    "derive_converter_expected_keys",
    "ensure_transcribe_cpp_checkout",
    "install_transformers_527_converter_shim",
    "main",
    "merge_and_export_normalized_checkpoint",
    "normalize_checkpoint_safetensors_file",
    "normalize_ctc_piece",
    "normalize_safetensors_keys_for_converter",
    "quantize_gguf_variants",
    "restore_processor_prompt_config",
    "run_export_smoke_test",
    "validate_quant_presets",
    "write_hex_packaging_bundle",
]

Runner = Callable[[list[str]], Any]

# The four presets Hex can import: F16/Q8_0 always, K-quants behind the Labs flag.
HEX_IMPORTABLE_QUANT_PRESETS: tuple[str, ...] = ("F16", "Q8_0", "Q5_K_M", "Q4_K_M", "Q6_K")

_LORA_LEFTOVER_MARKERS: tuple[str, ...] = (
    "lora_A",
    "lora_B",
    "lora_embedding",
    "base_layer",
    "modules_to_save",
)

_TIED_EMBEDDING_KEYS: frozenset[str] = frozenset(
    {
        "transf_decoder._decoder.embedding.token_embedding.weight",
        "model.transf_decoder._decoder.embedding.token_embedding.weight",
    }
)

_PROJ_OUT_KEYS: frozenset[str] = frozenset({"proj_out.weight", "model.proj_out.weight"})

# Bootstrap executed with ``python -c`` before running the upstream converter.
# It injects the four attributes removed from transformers==5.27.0 and then
# runs ``scripts/convert-cohere_v2.py`` exactly as if it had been invoked
# directly (never through ``scripts/envs/cohere_v2``).
_CONVERTER_BOOTSTRAP = (
    "import runpy, sys\n"
    "from voice_train.export_gguf import install_transformers_527_converter_shim\n"
    "install_transformers_527_converter_shim()\n"
    "script = sys.argv[1]\n"
    "sys.argv = sys.argv[1:]\n"
    "runpy.run_path(script, run_name='__main__')"
)


# ---------------------------------------------------------------------------
# CTC vocabulary normalization (bit-exact with the published GGUF)
# ---------------------------------------------------------------------------


def normalize_ctc_piece(piece: str) -> str:
    """Normalize one CTC vocabulary piece exactly like the upstream converter.

    This reproduces the removed ``processing_cohere_asr_v2._normalize_ctc_piece``
    (verified bit-exact for 14,964/14,964 vocabulary pieces against the
    published ``handy-computer/cohere-transcribe-2.0-nano-gguf`` header).
    """
    if len(piece) == 6 and piece.startswith("<0x") and piece.endswith(">"):
        return piece

    has_word_start = piece.startswith("\u2581")
    body = piece[1:] if has_word_start else piece
    body = unicodedata.normalize("NFKC", body).casefold()
    filtered = "".join(
        ch for ch in body if ch == "." or unicodedata.category(ch)[0] not in ("C", "P", "S")
    )
    if not filtered:
        return ""
    return f"\u2581{filtered}" if has_word_start else filtered


# ---------------------------------------------------------------------------
# transformers==5.27.0 converter compatibility shim
# ---------------------------------------------------------------------------

_SHIM_ATTRIBUTES: dict[str, Any] = {
    "SPM_WORD_START": "\u2581",
    "TRANSCRIPT_MODES": ("verbatim", "clean"),
    "CTC_UNKNOWN_PIECE": "<unk>",
    "_normalize_ctc_piece": normalize_ctc_piece,
}


def install_transformers_527_converter_shim(module: Any = None) -> Any:
    """Inject the 4 attributes ``convert-cohere_v2.py`` expects but 5.27.0 removed.

    Returns the patched module so callers can inspect it (and so unit tests can
    pass a dummy module object).  Idempotent.
    """
    if module is None:
        from transformers.models.cohere_asr_v2 import processing_cohere_asr_v2 as module

    for name, value in _SHIM_ATTRIBUTES.items():
        if getattr(module, name, None) is not value:
            setattr(module, name, value)
    return module


# ---------------------------------------------------------------------------
# Safetensors key normalization
# ---------------------------------------------------------------------------


def _is_skipped_key(key: str) -> bool:
    return key.endswith(CONVERTER_SKIP_SUFFIXES) or key in CONVERTER_SKIP_EXACT


def _normalize_state_dict(
    state_dict: dict[str, Any],
    *,
    expected_keys: set[str] | None,
    require_bf16: bool,
    check_finite: bool,
    cast_to_bf16: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    import torch

    tied_embedding_present = any(key in state_dict for key in _TIED_EMBEDDING_KEYS)
    normalized: dict[str, Any] = {}
    stripped_prefix_count = 0

    for raw_key, tensor in state_dict.items():
        for marker in _LORA_LEFTOVER_MARKERS:
            if marker in raw_key:
                raise ValueError(
                    f"LoRA leftover {marker!r} found in key {raw_key!r}; "
                    "call merge_and_unload() and avoid modules_to_save/DoRA/lora_bias."
                )

        if raw_key in _PROJ_OUT_KEYS:
            if not tied_embedding_present:
                raise ValueError(
                    f"{raw_key!r} is present but the tied token embedding "
                    f"({min(_TIED_EMBEDDING_KEYS)!r}) is missing; refusing to drop "
                    "an untied output projection."
                )
            # Tied embedding: proj_out is a duplicate the converter rejects.
            continue

        key = raw_key
        if key.startswith("model."):
            key = key[len("model.") :]
            stripped_prefix_count += 1

        if key in normalized:
            raise ValueError(f"Duplicate normalized safetensors key {key!r} (from {raw_key!r}).")

        if _is_skipped_key(key):
            normalized[key] = tensor
            continue

        if not getattr(tensor, "is_floating_point", lambda: True)():
            raise ValueError(
                f"Tensor {key!r} has non-float dtype {tensor.dtype}; only the converter "
                "skip list may contain integer tensors."
            )

        if tensor.dtype != torch.bfloat16:
            if cast_to_bf16:
                tensor = tensor.to(torch.bfloat16)
            elif require_bf16:
                raise ValueError(
                    f"Tensor {key!r} has dtype {tensor.dtype}, expected torch.bfloat16. "
                    "Call merged.to(torch.bfloat16) before export (casts "
                    "_keep_in_fp32_modules_strict alignment_head), or pass cast_to_bf16=True."
                )

        if check_finite and not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"Tensor {key!r} contains NaN or Inf; refusing to export.")

        normalized[key] = tensor

    required_keys = {key for key in normalized if not _is_skipped_key(key)}
    if expected_keys is not None:
        missing = sorted(set(expected_keys) - required_keys)
        unexpected = sorted(required_keys - set(expected_keys))
        if missing or unexpected:
            raise ValueError(
                "Normalized checkpoint does not match the converter's expected key set: "
                f"{len(missing)} missing={missing[:8]}{'...' if len(missing) > 8 else ''}, "
                f"{len(unexpected)} unexpected={unexpected[:8]}"
                f"{'...' if len(unexpected) > 8 else ''}"
            )

    stats = {
        "total_tensors": len(state_dict),
        "float_tensors": len(required_keys),
        "skipped_tensors": sum(1 for key in normalized if _is_skipped_key(key)),
        "all_bf16": all(normalized[key].dtype == torch.bfloat16 for key in required_keys),
        "stripped_model_prefix_count": stripped_prefix_count,
    }
    return normalized, stats


def normalize_safetensors_keys_for_converter(
    state_dict: dict[str, Any],
    *,
    expected_keys: set[str] | None = None,
    require_bf16: bool = True,
    check_finite: bool = True,
    cast_to_bf16: bool = False,
) -> dict[str, Any]:
    """Fix the leaked ``model.`` prefix and validate a merged state dict.

    Works around ``core_model_loading.py:1709/2024`` (load prepends ``model.``
    but the reverse save path never strips it), drops the tied duplicate
    ``proj_out.weight``, keeps ``aux_ctc.*`` untouched, rejects LoRA leftovers
    and validates dtypes/finiteness/exact key coverage.
    """
    normalized, _ = _normalize_state_dict(
        state_dict,
        expected_keys=expected_keys,
        require_bf16=require_bf16,
        check_finite=check_finite,
        cast_to_bf16=cast_to_bf16,
    )
    return normalized


def normalize_checkpoint_safetensors_file(
    checkpoint_dir: Path,
    *,
    expected_keys: set[str] | None = None,
    cast_to_bf16: bool = False,
) -> dict[str, Any]:
    """Normalize ``checkpoint_dir/model.safetensors`` in place (atomic replace)."""
    from safetensors.torch import load_file, save_file

    checkpoint_dir = Path(checkpoint_dir)
    single_file = checkpoint_dir / "model.safetensors"
    index_file = checkpoint_dir / "model.safetensors.index.json"
    if index_file.exists() and not single_file.exists():
        raise ValueError(
            f"Sharded checkpoint detected ({index_file}); the converter only reads a "
            "single model.safetensors. Re-save with max_shard_size='50GB'."
        )
    if not single_file.exists():
        raise FileNotFoundError(f"No model.safetensors found in {checkpoint_dir}")

    state_dict = load_file(str(single_file))
    normalized, stats = _normalize_state_dict(
        state_dict,
        expected_keys=expected_keys,
        require_bf16=True,
        check_finite=True,
        cast_to_bf16=cast_to_bf16,
    )
    tmp_path = checkpoint_dir / "model.safetensors.tmp"
    save_file(normalized, str(tmp_path))
    tmp_path.replace(single_file)
    return stats


# ---------------------------------------------------------------------------
# Processor prompt restoration
# ---------------------------------------------------------------------------


def restore_processor_prompt_config(
    export_dir: Path,
    *,
    base_processor_config: dict[str, Any] | None = None,
) -> Path:
    """Restore ``prompt_template``/``prompt_slots`` dropped by ProcessorMixin.save_pretrained."""
    export_dir = Path(export_dir)
    config_path = export_dir / "processor_config.json"
    config: dict[str, Any] = {}
    if config_path.exists():
        loaded = json.loads(config_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"{config_path} must contain a JSON object")
        config = loaded

    source = base_processor_config or {}
    config["prompt_template"] = copy.deepcopy(
        source.get("prompt_template", BASE_PROMPT_TEMPLATE)
    )
    config["prompt_slots"] = copy.deepcopy(source.get("prompt_slots", BASE_PROMPT_SLOTS))

    for key in ("prompt_template", "prompt_slots"):
        if not config.get(key):
            raise ValueError(f"Missing or empty {key!r} after restoring {config_path}")

    config_path.write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return config_path


# ---------------------------------------------------------------------------
# Merge + normalized export
# ---------------------------------------------------------------------------


def _build_expected_keys_from_dims(
    *,
    enc_layers: int = 24,
    dec_layers: int = 4,
    ts_layer: int = 8,
    num_wb_blocks: int = 4,
) -> set[str]:
    """Build the exact converter source tensor key set for CohereAsrV2."""
    keys: set[str] = set()
    for i in (0, 2, 3, 5, 6):
        keys.add(f"encoder.pre_encode.conv.{i}.weight")
        keys.add(f"encoder.pre_encode.conv.{i}.bias")
    keys.add("encoder.pre_encode.out.weight")
    keys.add("encoder.pre_encode.out.bias")

    for i in range(enc_layers):
        s = f"encoder.layers.{i}."
        for ffn in ("1", "2"):
            keys.add(f"{s}norm_feed_forward{ffn}.weight")
            for proj in ("gate_proj", "up_proj", "down_proj"):
                keys.add(f"{s}feed_forward{ffn}.{proj}.weight")
                keys.add(f"{s}feed_forward{ffn}.{proj}.bias")
        keys.add(f"{s}norm_self_att.weight")
        for p in ("q", "k", "v"):
            keys.add(f"{s}self_attn.linear_{p}.weight")
        keys.add(f"{s}self_attn.linear_out.weight")
        keys.add(f"{s}self_attn.linear_out.bias")
        keys.add(f"{s}self_attn.q_norm.weight")
        keys.add(f"{s}self_attn.k_norm.weight")
        keys.add(f"{s}norm_conv.weight")
        keys.add(f"{s}conv.pointwise_conv1.weight")
        keys.add(f"{s}conv.pointwise_conv1.bias")
        keys.add(f"{s}conv.depthwise_conv.weight")
        keys.add(f"{s}conv.depthwise_conv.bias")
        for p in ("weight", "bias", "running_mean", "running_var"):
            keys.add(f"{s}conv.batch_norm.{p}")
        keys.add(f"{s}conv.pointwise_conv2.weight")
        keys.add(f"{s}conv.pointwise_conv2.bias")
    keys.add("encoder.final_norm.weight")

    keys.add("transf_decoder._decoder.encoder_bridge.weight")
    keys.add("transf_decoder._decoder.embedding.token_embedding.weight")
    for i in range(dec_layers):
        s = f"transf_decoder._decoder.layers.{i}."
        keys.add(f"{s}self_norm.weight")
        for p in ("q", "k", "v", "o"):
            keys.add(f"{s}self_attention.{p}_proj.weight")
        keys.add(f"{s}self_attention.q_norm.weight")
        keys.add(f"{s}self_attention.k_norm.weight")
        keys.add(f"{s}cross_norm.weight")
        for p in ("q", "k", "v", "o"):
            keys.add(f"{s}cross_attention.{p}_proj.weight")
        keys.add(f"{s}cross_attention.q_norm.weight")
        keys.add(f"{s}cross_attention.k_norm.weight")
        keys.add(f"{s}ffn_norm.weight")
        for proj in ("gate_proj", "up_proj", "down_proj"):
            keys.add(f"{s}ffn.{proj}.weight")
    keys.add("transf_decoder._decoder.final_norm.weight")

    keys.add(f"aux_ctc.heads.{ts_layer}.net.1.weight")
    keys.add(f"aux_ctc.heads.{ts_layer}.net.1.bias")
    b = "aux_ctc.boundary_head."
    keys.add(f"{b}enc_proj.weight")
    keys.add(f"{b}enc_proj.bias")
    keys.add(f"{b}sub")
    keys.add(f"{b}mel_proj.weight")
    keys.add(f"{b}mel_proj.bias")
    for j in range(num_wb_blocks):
        keys.add(f"{b}blocks.{j}.norm.weight")
        keys.add(f"{b}blocks.{j}.norm.bias")
        keys.add(f"{b}blocks.{j}.conv.weight")
        keys.add(f"{b}blocks.{j}.conv.bias")
        keys.add(f"{b}blocks.{j}.pw.weight")
        keys.add(f"{b}blocks.{j}.pw.bias")
    keys.add(f"{b}out.weight")
    keys.add(f"{b}out.bias")
    return keys


def derive_converter_expected_keys(
    *,
    transcribe_cpp_dir: Path | None = None,
    checkpoint_dir: Path | None = None,
    config: dict[str, Any] | None = None,
) -> set[str]:
    """Derive the authoritative required tensor key set for ``convert-cohere_v2.py``.

    When ``transcribe_cpp_dir/scripts/convert-cohere_v2.py`` and ``config.json`` are present,
    executes the converter's own ``tensor_map()`` AST directly (without importing optional
    ``gguf``/``transformers`` dependencies). Otherwise derives the exact set from ``config.json``
    dimensions (defaulting to the audited 913-key ``cohere-transcribe-2.0-nano`` layout).
    """
    cfg = config
    if cfg is None and checkpoint_dir is not None:
        cfg_path = Path(checkpoint_dir) / "config.json"
        if cfg_path.exists():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    if transcribe_cpp_dir is not None and cfg is not None:
        script_path = Path(transcribe_cpp_dir) / "scripts" / "convert-cohere_v2.py"
        if script_path.exists():
            import ast

            source = script_path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(script_path))
            keep_funcs = {"alignment_hparams", "tensor_map"}
            nodes: list[ast.stmt] = [
                n
                for n in tree.body
                if (isinstance(n, ast.FunctionDef) and n.name in keep_funcs)
                or (
                    isinstance(n, ast.Assign)
                    and any(
                        isinstance(t, ast.Name) and t.id == "BOUNDARY_MEL_PROJ_KERNEL"
                        for t in n.targets
                    )
                )
            ]
            if len([n for n in nodes if isinstance(n, ast.FunctionDef)]) == 2:
                ns: dict[str, Any] = {"squeeze_k1": lambda x: x, "BOUNDARY_MEL_PROJ_KERNEL": 5}
                mod = ast.Module(body=nodes, type_ignores=[])
                exec(compile(mod, str(script_path), "exec"), ns)  # noqa: S102
                enc = cfg["encoder_config"]
                dec = cfg["decoder_config"]
                enc_d = int(enc["hidden_size"])
                enc_heads = int(enc["num_attention_heads"])
                hp = {
                    "enc": enc,
                    "dec": dec,
                    "enc_d": enc_d,
                    "enc_heads": enc_heads,
                    "enc_head_dim": enc_d // enc_heads,
                    "enc_layers": int(enc["num_hidden_layers"]),
                    "enc_ff": int(enc["intermediate_size"]),
                    "dec_d": int(dec["hidden_size"]),
                    "dec_layers": int(dec["num_hidden_layers"]),
                    "dec_heads": int(dec["num_attention_heads"]),
                    "dec_kv_heads": int(dec["num_key_value_heads"]),
                    "dec_head_dim": int(dec["head_dim"]),
                    "dec_ff": int(dec["intermediate_size"]),
                    "vocab_size": int(cfg["vocab_size"]),
                    "n_mels": int(enc["num_mel_bins"]),
                    "sub_factor": int(enc["subsampling_factor"]),
                    "sub_channels": int(enc["subsampling_conv_channels"]),
                    **ns["alignment_hparams"](cfg),
                }
                return {entry[0] for entry in ns["tensor_map"](hp)}

    if cfg is not None:
        enc_layers = int(cfg.get("encoder_config", {}).get("num_hidden_layers", 24))
        dec_layers = int(cfg.get("decoder_config", {}).get("num_hidden_layers", 4))
        ah = cfg.get("alignment_head_config") or cfg
        ts_layer = int(ah.get("word_timestamp_layer", 8))
        wb_dilations = ah.get("word_boundary_dilations", [1, 2, 4, 8])
        return _build_expected_keys_from_dims(
            enc_layers=enc_layers,
            dec_layers=dec_layers,
            ts_layer=ts_layer,
            num_wb_blocks=len(wb_dilations),
        )

    expected = _build_expected_keys_from_dims()
    assert len(expected) == EXPECTED_CONVERTER_FLOAT_TENSORS
    return expected


def merge_and_export_normalized_checkpoint(
    base_model_id: str,
    adapter_dir: Path,
    export_dir: Path,
    *,
    base_model_revision: str = PINNED_BASE_MODEL_REV,
    transcribe_cpp_dir: Path | None = None,
    expected_keys: set[str] | None = None,
) -> dict[str, Any]:
    """Merge a LoRA adapter, cast to BF16, save one safetensors file and normalize it."""
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, CohereAsrV2ForConditionalGeneration

    export_dir = Path(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)

    base_model = CohereAsrV2ForConditionalGeneration.from_pretrained(
        base_model_id,
        revision=base_model_revision,
        dtype=torch.bfloat16,
    )
    processor = AutoProcessor.from_pretrained(base_model_id, revision=base_model_revision)

    peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    merged = peft_model.merge_and_unload()
    # Explicitly cast: _keep_in_fp32_modules_strict=["alignment_head"] otherwise
    # leaves the alignment head in fp32 and the converter rejects it.
    merged = merged.to(torch.bfloat16)
    merged.save_pretrained(export_dir, max_shard_size="50GB", save_original_format=True)

    processor.save_pretrained(export_dir)
    restore_processor_prompt_config(export_dir)

    resolved_expected = (
        expected_keys
        if expected_keys is not None
        else derive_converter_expected_keys(
            transcribe_cpp_dir=transcribe_cpp_dir, checkpoint_dir=export_dir
        )
    )
    return normalize_checkpoint_safetensors_file(export_dir, expected_keys=resolved_expected)


# ---------------------------------------------------------------------------
# transcribe.cpp checkout & build
# ---------------------------------------------------------------------------


def _git_head(repo_dir: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else ""


def ensure_transcribe_cpp_checkout(
    transcribe_cpp_dir: Path,
    *,
    repo_url: str = PINNED_TRANSCRIBE_CPP_REPO,
    commit: str = PINNED_TRANSCRIBE_CPP_COMMIT,
) -> Path:
    """Clone (if needed) and check out the pinned transcribe.cpp commit."""
    transcribe_cpp_dir = Path(transcribe_cpp_dir)
    if not (transcribe_cpp_dir / ".git").exists():
        if transcribe_cpp_dir.exists() and any(transcribe_cpp_dir.iterdir()):
            raise ValueError(
                f"{transcribe_cpp_dir} exists, is not a git checkout and is not empty."
            )
        transcribe_cpp_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", repo_url, str(transcribe_cpp_dir)], check=True)

    head = _git_head(transcribe_cpp_dir)
    if not head.startswith(commit):
        subprocess.run(
            ["git", "-C", str(transcribe_cpp_dir), "fetch", "--all", "--tags"], check=True
        )
        subprocess.run(
            ["git", "-C", str(transcribe_cpp_dir), "checkout", commit], check=True
        )
    return transcribe_cpp_dir


def _find_built_binary(build_dir: Path, name: str) -> Path:
    candidates = (
        build_dir / "bin" / name,
        build_dir / "tools" / name / name,
        build_dir / name,
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    for match in sorted(build_dir.rglob(name)):
        if match.is_file():
            return match
    raise FileNotFoundError(f"Built binary {name!r} not found under {build_dir}")


def build_transcribe_quantize(
    transcribe_cpp_dir: Path, *, build_cli: bool = True
) -> dict[str, Path]:
    """Configure and build ``transcribe-quantize`` (and optionally ``transcribe-cli``)."""
    transcribe_cpp_dir = Path(transcribe_cpp_dir)
    build_dir = transcribe_cpp_dir / "build"
    subprocess.run(
        [
            "cmake",
            "-S",
            str(transcribe_cpp_dir),
            "-B",
            str(build_dir),
            "-DTRANSCRIBE_BUILD_TOOLS=ON",
            "-DTRANSCRIBE_BUILD_EXAMPLES=ON",
            "-DCMAKE_BUILD_TYPE=Release",
        ],
        check=True,
    )
    targets = ["transcribe-quantize"] + (["transcribe-cli"] if build_cli else [])
    subprocess.run(
        ["cmake", "--build", str(build_dir), "--target", *targets, "-j"], check=True
    )

    built = {"transcribe-quantize": _find_built_binary(build_dir, "transcribe-quantize")}
    if build_cli:
        built["transcribe-cli"] = _find_built_binary(build_dir, "transcribe-cli")
    return built


# ---------------------------------------------------------------------------
# GGUF conversion & quantization
# ---------------------------------------------------------------------------


def _run_command(cmd: list[str], *, runner: Runner | None = None) -> Any:
    if runner is not None:
        return runner(cmd)
    return subprocess.run(cmd, check=True)


def convert_to_bf16_gguf(
    checkpoint_dir: Path,
    transcribe_cpp_dir: Path,
    output_gguf: Path,
    *,
    repo_id: str = PINNED_BASE_MODEL_ID,
    variant: str = "cohere-transcribe-2.0-nano",
    runner: Runner | None = None,
) -> Path:
    """Convert a normalized checkpoint to BF16 GGUF via the 5.27.0 shim bootstrap."""
    script_path = Path(transcribe_cpp_dir) / "scripts" / "convert-cohere_v2.py"
    if runner is None and not script_path.exists():
        raise FileNotFoundError(f"Converter script not found: {script_path}")

    output_gguf = Path(output_gguf)
    output_gguf.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-c",
        _CONVERTER_BOOTSTRAP,
        str(script_path),
        str(checkpoint_dir),
        str(output_gguf),
        "--repo-id",
        repo_id,
        "--variant",
        variant,
    ]
    _run_command(cmd, runner=runner)
    if runner is None and not output_gguf.exists():
        raise RuntimeError(f"Converter finished but {output_gguf} was not created")
    return output_gguf


def validate_quant_presets(presets: Iterable[str]) -> tuple[str, ...]:
    """Validate presets against transcribe-quantize AND Hex import support."""
    valid: list[str] = []
    for raw in presets:
        preset = str(raw).strip().upper()
        if preset == "BF16":
            raise ValueError(
                "BF16 GGUFs are rejected by Hex; use F16, Q8_0 or Q5_K_M instead."
            )
        if preset == "Q5_K_S":
            raise ValueError(
                "Q5_K_S does not exist in transcribe.cpp; use Q5_K_M instead."
            )
        if preset not in HEX_IMPORTABLE_QUANT_PRESETS:
            raise ValueError(
                f"Unsupported quant preset {raw!r}; choose from "
                f"{HEX_IMPORTABLE_QUANT_PRESETS} (Hex cannot import other types)."
            )
        if preset not in valid:
            valid.append(preset)
    if not valid:
        raise ValueError("At least one quantization preset is required.")
    return tuple(valid)


def quantize_gguf_variants(
    bf16_gguf: Path,
    quantize_bin: Path,
    out_dir: Path,
    *,
    presets: tuple[str, ...] = SUPPORTED_QUANT_PRESETS,
    stem: str = "cohere-transcribe-2.0-nano-personal",
    runner: Runner | None = None,
) -> dict[str, Path]:
    """Quantize the BF16 GGUF to every validated preset."""
    selected = validate_quant_presets(presets)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Path] = {}
    for preset in selected:
        out_path = out_dir / f"{stem}-{preset}.gguf"
        _run_command(
            [str(quantize_bin), str(bf16_gguf), str(out_path), "--quant", preset],
            runner=runner,
        )
        results[preset] = out_path
    return results


# ---------------------------------------------------------------------------
# Pre-training smoke gate
# ---------------------------------------------------------------------------

_SHIM_SELF_TESTS: tuple[tuple[str, str], ...] = (
    ("<0x00>", "<0x00>"),
    ("\u2581The", "\u2581the"),
    ('\u2581"', ""),
    ("<pad>", "pad"),
    ("2020.", "2020."),
    ("..", ".."),
    ("\u00df", "ss"),
)


def run_export_smoke_test(
    transcribe_cpp_dir: Path,
    work_dir: Path,
    *,
    checkpoint_dir: Path | None = None,
    download_stock: bool = False,
    require_round_trip: bool = False,
    runner: Runner | None = None,
) -> dict[str, Any]:
    """Mandatory pre-training gate: verify tools, shim and save->normalize->convert->quantize."""
    transcribe_cpp_dir = Path(transcribe_cpp_dir)
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    build_dir = transcribe_cpp_dir / "build"
    try:
        quantize_bin = _find_built_binary(build_dir, "transcribe-quantize")
        cli_bin = _find_built_binary(build_dir, "transcribe-cli")
    except FileNotFoundError:
        built = build_transcribe_quantize(transcribe_cpp_dir, build_cli=True)
        quantize_bin = built["transcribe-quantize"]
        cli_bin = built["transcribe-cli"]

    for binary in (quantize_bin, cli_bin):
        _run_command([str(binary), "--help"], runner=runner)

    for piece, expected in _SHIM_SELF_TESTS:
        actual = normalize_ctc_piece(piece)
        if actual != expected:
            raise AssertionError(
                f"normalize_ctc_piece({piece!r}) == {actual!r}, expected {expected!r}"
            )

    result: dict[str, Any] = {
        "quantize_bin": str(quantize_bin),
        "cli_bin": str(cli_bin),
        "shim_self_tests": len(_SHIM_SELF_TESTS),
        "shim_ok": True,
        "save_exercised": False,
        "checkpoint_round_trip": False,
    }

    if checkpoint_dir is None and download_stock:
        try:
            import torch
            from transformers import AutoProcessor, CohereAsrV2ForConditionalGeneration
        except ImportError as exc:  # pragma: no cover - Colab-only dependency
            raise ImportError(
                "download_stock=True needs transformers==5.27.0 and torch (installed with .[colab])."
            ) from exc
        smoke_ckpt = work_dir / "smoke_saved_checkpoint"
        smoke_ckpt.mkdir(parents=True, exist_ok=True)
        model = CohereAsrV2ForConditionalGeneration.from_pretrained(
            PINNED_BASE_MODEL_ID,
            revision=PINNED_BASE_MODEL_REV,
            dtype=torch.bfloat16,
        )
        processor = AutoProcessor.from_pretrained(
            PINNED_BASE_MODEL_ID,
            revision=PINNED_BASE_MODEL_REV,
        )
        model = model.to(torch.bfloat16)
        model.save_pretrained(smoke_ckpt, max_shard_size="50GB", save_original_format=True)
        processor.save_pretrained(smoke_ckpt)
        restore_processor_prompt_config(smoke_ckpt)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        checkpoint_dir = smoke_ckpt
        result["save_exercised"] = True

    if checkpoint_dir is None and require_round_trip:
        raise ValueError(
            "Smoke gate requires a checkpoint round-trip; pass --download-stock or --checkpoint-dir."
        )

    if checkpoint_dir is not None:
        checkpoint_dir = Path(checkpoint_dir)
        expected_keys = derive_converter_expected_keys(
            transcribe_cpp_dir=transcribe_cpp_dir,
            checkpoint_dir=checkpoint_dir,
        )
        stats = normalize_checkpoint_safetensors_file(
            checkpoint_dir, expected_keys=expected_keys
        )
        bf16_gguf = convert_to_bf16_gguf(
            checkpoint_dir, transcribe_cpp_dir, work_dir / "smoke-bf16.gguf", runner=runner
        )
        quantized = quantize_gguf_variants(
            bf16_gguf,
            quantize_bin,
            work_dir / "smoke-quant",
            presets=("Q8_0",),
            runner=runner,
        )
        result["checkpoint_round_trip"] = True
        result["normalized_float_tensors"] = int(stats["float_tensors"])
        result["quantized"] = {key: str(value) for key, value in quantized.items()}

    return result


# ---------------------------------------------------------------------------
# Hex packaging bundle
# ---------------------------------------------------------------------------


def write_hex_packaging_bundle(manifest: ExportManifest, output_dir: Path) -> Path:
    """Write export_manifest.json plus a non-technical HEX_INSTALL_INSTRUCTIONS.md."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(manifest, output_dir / "export_manifest.json")

    lines: list[str] = [
        "# Install your personal voice model in Hex",
        "",
        "Everything below was generated from your own recordings. No programming",
        "knowledge is needed: copy one command at a time into Terminal.",
        "",
        "## 1. What you have",
        "",
        "| Quality preset | File | SHA-256 | Hex model ID | Extra setting needed? |",
        "| --- | --- | --- | --- | --- |",
    ]
    for quant, gguf_path in manifest.quantized_ggufs.items():
        sha = manifest.sha256_by_quant.get(quant, "")
        hex_id = manifest.expected_hex_model_ids.get(quant, "")
        labs = manifest.labs_required_by_quant.get(quant, False)
        lines.append(
            f"| `{quant}` | `{Path(gguf_path).name}` | `{sha}` | `{hex_id}` | "
            f"{'Yes (see step 3)' if labs else 'No'} |"
        )

    preferred = (
        "Q8_0"
        if "Q8_0" in manifest.quantized_ggufs
        else ("F16" if "F16" in manifest.quantized_ggufs else next(iter(manifest.quantized_ggufs), ""))
    )
    preferred_file = (
        Path(manifest.quantized_ggufs[preferred]).name
        if preferred and preferred in manifest.quantized_ggufs
        else "cohere-transcribe-2.0-nano-personal.gguf"
    )
    preferred_id = manifest.expected_hex_model_ids.get(preferred, "custom-<16hex>")
    preferred_label = f"my-voice-{preferred.lower()}" if preferred else "my-voice"
    lines += [
        "",
        "`F16` and `Q8_0` work out of the box. `Q5_K_M` is smaller but needs one",
        "setting turned on first.",
        "",
        "## 2. Import and select your model",
        "",
        "Replace `/path/to/...` with the folder where you downloaded the files.",
        "",
        "```bash",
        f'hex model import /path/to/{preferred_file} --name "{preferred_label}"',
        f"hex model use {preferred_id} --language en",
        "```",
        "",
        "Use the exact model ID printed in the table above (format `custom-<16hex>`);",
        "Hex derives it from the file's SHA-256 digest.",
        "",
        "## 3. Only for Q5_K_M (or Q4_K_M / Q6_K)",
        "",
        "Open **Hex → Settings → Labs → Smaller model files** and turn it on.",
        "On macOS this uses the Metal kernels, so it stays fast. Without this",
        "setting Hex refuses to import K-quantized files. Skip this step if you",
        "chose `F16` or `Q8_0`.",
        "",
        "## 4. Measure real speed on your Mac (RTF)",
        "",
        "Keep the Hex app running with your model selected so the daemon stays warm",
        "(`embedded.rs:138` tears the service down when Hex is stopped, which would",
        "make every run cold). Then run:",
        "",
        "```bash",
        f"hex model use {preferred_id} --language en",
        f"hex transcribe clip.wav --model {preferred_id} --language en   # warm-up",
        (
            f"voice-train-verify hex-bench --manifest test.jsonl --model-id {preferred_id} "
            "--stock-model-id cohere_transcribe_2_nano --language en --output hex_bench.json"
        ),
        "```",
        "",
        "Lower RTF is better: `0.5` means one minute of audio takes 30 seconds.",
        "",
        "## 5. Going back to the stock model",
        "",
        "```bash",
        "hex model use cohere_transcribe_2_nano --language en",
        "```",
        "",
        f"Manifest: `{output_dir / 'export_manifest.json'}`",
        f"transcribe.cpp commit: `{manifest.transcribe_cpp_commit}`",
        f"transformers version: `{manifest.transformers_version}`",
        "",
    ]

    instructions_path = output_dir / "HEX_INSTALL_INSTRUCTIONS.md"
    instructions_path.write_text("\n".join(lines), encoding="utf-8")
    return instructions_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voice_train.export_gguf",
        description="Merge a LoRA adapter, export normalized BF16 safetensors and "
        "convert/quantize to Hex-compatible GGUF.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    export_parser = subparsers.add_parser("export", help="Merge, export, convert and quantize")
    export_parser.add_argument("--base-model-id", default=PINNED_BASE_MODEL_ID)
    export_parser.add_argument("--base-model-rev", default=PINNED_BASE_MODEL_REV)
    export_parser.add_argument("--adapter-dir", required=True, type=Path)
    export_parser.add_argument("--output-dir", required=True, type=Path)
    export_parser.add_argument("--transcribe-cpp-dir", required=True, type=Path)
    export_parser.add_argument(
        "--quants", nargs="+", default=list(SUPPORTED_QUANT_PRESETS), metavar="PRESET"
    )
    export_parser.add_argument("--variant", default="cohere-transcribe-2.0-nano")
    export_parser.set_defaults(func=_cmd_export)

    smoke_parser = subparsers.add_parser(
        "smoke-test", help="Pre-training tool/shim/round-trip smoke gate"
    )
    smoke_parser.add_argument("--transcribe-cpp-dir", required=True, type=Path)
    smoke_parser.add_argument("--work-dir", required=True, type=Path)
    smoke_parser.add_argument("--checkpoint-dir", type=Path, default=None)
    smoke_parser.add_argument("--download-stock", action="store_true")
    smoke_parser.add_argument("--require-round-trip", action="store_true")
    smoke_parser.set_defaults(func=_cmd_smoke_test)
    return parser


def _cmd_export(args: argparse.Namespace) -> int:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    transcribe_cpp_dir = ensure_transcribe_cpp_checkout(Path(args.transcribe_cpp_dir))
    stats = merge_and_export_normalized_checkpoint(
        args.base_model_id,
        Path(args.adapter_dir),
        output_dir / "merged",
        base_model_revision=args.base_model_rev,
        transcribe_cpp_dir=transcribe_cpp_dir,
    )

    built = build_transcribe_quantize(transcribe_cpp_dir, build_cli=False)

    stem = "cohere-transcribe-2.0-nano-personal"
    bf16_gguf = convert_to_bf16_gguf(
        output_dir / "merged",
        transcribe_cpp_dir,
        output_dir / f"{stem}-bf16.gguf",
        repo_id=args.base_model_id,
        variant=args.variant,
    )
    quantized = quantize_gguf_variants(
        bf16_gguf,
        built["transcribe-quantize"],
        output_dir / "gguf",
        presets=tuple(args.quants),
        stem=stem,
    )

    sha_by_quant = {quant: compute_file_sha256(path) for quant, path in quantized.items()}
    hex_ids = {quant: hex_custom_model_id(sha) for quant, sha in sha_by_quant.items()}
    manifest = ExportManifest(
        merged_checkpoint_dir=str(output_dir / "merged"),
        normalized_tensor_count=int(stats["float_tensors"]),
        all_tensors_bf16=bool(stats["all_bf16"]),
        bf16_gguf_path=str(bf16_gguf),
        quantized_ggufs={quant: str(path) for quant, path in quantized.items()},
        sha256_by_quant=sha_by_quant,
        expected_hex_model_ids=hex_ids,
        labs_required_by_quant={
            quant: quant in LABS_REQUIRED_QUANT_PRESETS for quant in quantized
        },
        hex_instructions_path=str(output_dir / "HEX_INSTALL_INSTRUCTIONS.md"),
    )
    instructions = write_hex_packaging_bundle(manifest, output_dir)
    print(json.dumps({"manifest": str(output_dir / "export_manifest.json"),
                      "instructions": str(instructions),
                      "hex_model_ids": hex_ids}, indent=2))
    return 0


def _cmd_smoke_test(args: argparse.Namespace) -> int:
    result = run_export_smoke_test(
        Path(args.transcribe_cpp_dir),
        Path(args.work_dir),
        checkpoint_dir=Path(args.checkpoint_dir) if args.checkpoint_dir else None,
        download_stock=bool(args.download_stock),
        require_round_trip=bool(args.require_round_trip),
    )
    print(json.dumps(result, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
