"""Tests for :mod:`voice_train.export_gguf` (real BF16 tensors, mocked runners)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from voice_train.contracts import ExportManifest, hex_custom_model_id
from voice_train.export_gguf import (
    convert_to_bf16_gguf,
    install_transformers_527_converter_shim,
    normalize_checkpoint_safetensors_file,
    normalize_ctc_piece,
    normalize_safetensors_keys_for_converter,
    quantize_gguf_variants,
    restore_processor_prompt_config,
    validate_quant_presets,
    write_hex_packaging_bundle,
)

# ---------------------------------------------------------------------------
# normalize_ctc_piece
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("piece", "expected"),
    [
        ("<0x00>", "<0x00>"),
        ("<0xff>", "<0xff>"),
        ("\u2581The", "\u2581the"),
        ('\u2581"', ""),
        ("<pad>", "pad"),
        ("2020.", "2020."),
        ("..", ".."),
        ("\u00df", "ss"),
        ("\u03a9", "\u03c9"),  # Greek Omega -> lowercase omega (NFKC + casefold)
        ("\u65e5\u672c\u8a9e", "\u65e5\u672c\u8a9e"),  # CJK preserved
        ("\u2581Hello!", "\u2581hello"),
    ],
)
def test_normalize_ctc_piece(piece: str, expected: str) -> None:
    assert normalize_ctc_piece(piece) == expected


# ---------------------------------------------------------------------------
# transformers==5.27.0 shim
# ---------------------------------------------------------------------------


def test_install_shim_injects_all_four_attributes() -> None:
    dummy = SimpleNamespace()
    returned = install_transformers_527_converter_shim(dummy)

    assert returned is dummy
    assert dummy.SPM_WORD_START == "\u2581"
    assert dummy.TRANSCRIPT_MODES == ("verbatim", "clean")
    assert dummy.CTC_UNKNOWN_PIECE == "<unk>"
    assert dummy._normalize_ctc_piece("\u2581The") == "\u2581the"

    # Idempotent: running twice keeps identical values.
    install_transformers_527_converter_shim(dummy)
    assert dummy._normalize_ctc_piece is normalize_ctc_piece


# ---------------------------------------------------------------------------
# Safetensors normalization
# ---------------------------------------------------------------------------


def _bf16(*shape: int) -> torch.Tensor:
    return torch.randn(*shape, dtype=torch.bfloat16)


def _valid_state_dict() -> dict[str, torch.Tensor]:
    return {
        "model.encoder.pre_encode.conv.0.weight": _bf16(4, 4),
        "model.transf_decoder._decoder.embedding.token_embedding.weight": _bf16(8, 4),
        "proj_out.weight": _bf16(8, 4),
        "aux_ctc.heads.8.weight": _bf16(3, 3),
        "encoder.layers.0.conv.batch_norm.num_batches_tracked": torch.tensor(7, dtype=torch.int64),
    }


def test_normalize_strips_model_prefix_keeps_aux_and_skips_int() -> None:
    normalized = normalize_safetensors_keys_for_converter(_valid_state_dict())

    assert "encoder.pre_encode.conv.0.weight" in normalized
    assert "transf_decoder._decoder.embedding.token_embedding.weight" in normalized
    assert "aux_ctc.heads.8.weight" in normalized
    assert "proj_out.weight" not in normalized
    assert normalized["encoder.layers.0.conv.batch_norm.num_batches_tracked"].dtype == torch.int64
    assert not any(key.startswith("model.") for key in normalized)


def test_normalize_rejects_fp32_when_bf16_required() -> None:
    state = {"encoder.weight": torch.randn(2, 2, dtype=torch.float32)}
    with pytest.raises(ValueError, match="bfloat16"):
        normalize_safetensors_keys_for_converter(state)


def test_normalize_can_cast_to_bf16_explicitly() -> None:
    state = {"encoder.weight": torch.randn(2, 2, dtype=torch.float32)}
    normalized = normalize_safetensors_keys_for_converter(state, cast_to_bf16=True)
    assert normalized["encoder.weight"].dtype == torch.bfloat16


def test_normalize_rejects_nan_and_inf() -> None:
    for bad in (float("nan"), float("inf")):
        state = {"encoder.weight": torch.tensor([bad], dtype=torch.bfloat16)}
        with pytest.raises(ValueError, match="NaN or Inf"):
            normalize_safetensors_keys_for_converter(state)


def test_normalize_rejects_lora_leftovers() -> None:
    state = {"base_model.model.encoder.lora_A.weight": _bf16(2, 2)}
    with pytest.raises(ValueError, match="LoRA leftover"):
        normalize_safetensors_keys_for_converter(state)


def test_normalize_rejects_duplicate_normalized_keys() -> None:
    state = {
        "encoder.weight": _bf16(2, 2),
        "model.encoder.weight": _bf16(2, 2),
    }
    with pytest.raises(ValueError, match="Duplicate normalized"):
        normalize_safetensors_keys_for_converter(state)


def test_normalize_reports_missing_and_unexpected_expected_keys() -> None:
    state = {"encoder.a.weight": _bf16(2, 2)}
    with pytest.raises(ValueError) as excinfo:
        normalize_safetensors_keys_for_converter(
            state, expected_keys={"encoder.a.weight", "encoder.b.weight"}
        )
    message = str(excinfo.value)
    assert "missing" in message
    assert "encoder.b.weight" in message


def test_normalize_proj_out_without_tied_embedding_is_rejected() -> None:
    state = {"proj_out.weight": _bf16(4, 4)}
    with pytest.raises(ValueError, match="tied token embedding"):
        normalize_safetensors_keys_for_converter(state)


def test_normalize_checkpoint_file_roundtrip(tmp_path: Path) -> None:
    checkpoint = tmp_path / "merged"
    checkpoint.mkdir()
    save_file(_valid_state_dict(), str(checkpoint / "model.safetensors"))

    expected = {
        "encoder.pre_encode.conv.0.weight",
        "transf_decoder._decoder.embedding.token_embedding.weight",
        "aux_ctc.heads.8.weight",
    }
    stats = normalize_checkpoint_safetensors_file(checkpoint, expected_keys=expected)

    assert stats == {
        "total_tensors": 5,
        "float_tensors": 3,
        "skipped_tensors": 1,
        "all_bf16": True,
        "stripped_model_prefix_count": 2,
    }
    reloaded = load_file(str(checkpoint / "model.safetensors"))
    assert "proj_out.weight" not in reloaded
    assert "encoder.pre_encode.conv.0.weight" in reloaded
    assert not (checkpoint / "model.safetensors.tmp").exists()


def test_normalize_checkpoint_rejects_sharded(tmp_path: Path) -> None:
    checkpoint = tmp_path / "sharded"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors.index.json").write_text("{}")
    with pytest.raises(ValueError, match="Sharded"):
        normalize_checkpoint_safetensors_file(checkpoint)


# ---------------------------------------------------------------------------
# Processor prompt restoration
# ---------------------------------------------------------------------------


def test_restore_processor_prompt_config_preserves_other_fields(tmp_path: Path) -> None:
    export_dir = tmp_path / "export"
    export_dir.mkdir()
    (export_dir / "processor_config.json").write_text(
        json.dumps(
            {
                "processor_class": "CohereAsrV2Processor",
                "feature_extractor": {"n_fft": 512, "hop_length": 160},
            }
        )
    )
    base = {"prompt_template": ["a", "b"], "prompt_slots": {"language": {"default": None}}}

    path = restore_processor_prompt_config(export_dir, base_processor_config=base)

    config = json.loads(path.read_text())
    assert config["feature_extractor"] == {"n_fft": 512, "hop_length": 160}
    assert config["prompt_template"] == ["a", "b"]
    assert config["prompt_slots"] == {"language": {"default": None}}


def test_restore_processor_prompt_config_uses_contract_defaults(tmp_path: Path) -> None:
    export_dir = tmp_path / "export"
    export_dir.mkdir()
    path = restore_processor_prompt_config(export_dir)
    config = json.loads(path.read_text())
    assert config["prompt_template"]
    assert config["prompt_slots"]


# ---------------------------------------------------------------------------
# Quant presets
# ---------------------------------------------------------------------------


def test_validate_quant_presets_accepts_supported() -> None:
    assert validate_quant_presets(("F16", "Q8_0", "Q5_K_M")) == ("F16", "Q8_0", "Q5_K_M")


@pytest.mark.parametrize("bad", ["BF16", "Q5_K_S"])
def test_validate_quant_presets_rejects_bad(bad: str) -> None:
    with pytest.raises(ValueError):
        validate_quant_presets((bad,))


def test_quantize_gguf_variants_invokes_exact_args(tmp_path: Path) -> None:
    commands: list[list[str]] = []
    quantize_bin = tmp_path / "transcribe-quantize"
    bf16 = tmp_path / "model-bf16.gguf"

    result = quantize_gguf_variants(
        bf16,
        quantize_bin,
        tmp_path / "out",
        presets=("F16", "Q8_0"),
        stem="personal",
        runner=commands.append,
    )

    assert set(result) == {"F16", "Q8_0"}
    assert commands[0] == [
        str(quantize_bin),
        str(bf16),
        str(tmp_path / "out" / "personal-F16.gguf"),
        "--quant",
        "F16",
    ]
    assert commands[1][-1] == "Q8_0"


# ---------------------------------------------------------------------------
# Converter invocation
# ---------------------------------------------------------------------------


def test_convert_to_bf16_gguf_uses_shim_bootstrap(tmp_path: Path) -> None:
    commands: list[list[str]] = []
    checkpoint = tmp_path / "merged"
    checkpoint.mkdir()
    output = tmp_path / "out" / "model-bf16.gguf"
    transcribe_cpp = tmp_path / "transcribe.cpp"

    result = convert_to_bf16_gguf(
        checkpoint,
        transcribe_cpp,
        output,
        repo_id="CohereLabs/cohere-transcribe-2.0-nano",
        variant="custom-variant",
        runner=commands.append,
    )

    assert result == output
    cmd = commands[0]
    assert cmd[0] == sys.executable
    assert cmd[1] == "-c"
    bootstrap = cmd[2]
    assert "install_transformers_527_converter_shim" in bootstrap
    assert "runpy.run_path" in bootstrap
    assert cmd[3] == str(transcribe_cpp / "scripts" / "convert-cohere_v2.py")
    assert cmd[4] == str(checkpoint)
    assert cmd[5] == str(output)
    assert cmd[6:] == [
        "--repo-id",
        "CohereLabs/cohere-transcribe-2.0-nano",
        "--variant",
        "custom-variant",
    ]
    assert "scripts/envs/cohere_v2" not in " ".join(cmd)


# ---------------------------------------------------------------------------
# Hex packaging bundle
# ---------------------------------------------------------------------------


def test_write_hex_packaging_bundle(tmp_path: Path) -> None:
    sha = "abcdef0123456789" + "0" * 48
    hex_id = hex_custom_model_id(sha)
    manifest = ExportManifest(
        merged_checkpoint_dir=str(tmp_path / "merged"),
        normalized_tensor_count=913,
        all_tensors_bf16=True,
        bf16_gguf_path=str(tmp_path / "model-bf16.gguf"),
        quantized_ggufs={
            "Q8_0": str(tmp_path / "personal-Q8_0.gguf"),
            "Q5_K_M": str(tmp_path / "personal-Q5_K_M.gguf"),
        },
        sha256_by_quant={
            "Q8_0": sha,
            "Q5_K_M": "fedcba9876543210" + "0" * 48,
        },
        expected_hex_model_ids={
            "Q8_0": hex_id,
            "Q5_K_M": hex_custom_model_id("fedcba9876543210" + "0" * 48),
        },
        labs_required_by_quant={"Q8_0": False, "Q5_K_M": True},
        hex_instructions_path=str(tmp_path / "HEX_INSTALL_INSTRUCTIONS.md"),
    )

    instructions_path = write_hex_packaging_bundle(manifest, tmp_path)

    assert instructions_path == tmp_path / "HEX_INSTALL_INSTRUCTIONS.md"
    assert (tmp_path / "export_manifest.json").exists()
    text = instructions_path.read_text()
    assert hex_id in text
    assert "hex model import" in text
    assert "hex model use" in text
    assert "embedded.rs:138" in text
    assert "Settings → Labs → Smaller model files" in text
    assert "cohere_transcribe_2_nano" in text
    assert "Q5_K_M" in text


# ---------------------------------------------------------------------------
# Regression tests for Phase 1 supervisor audit findings
# ---------------------------------------------------------------------------


def test_derive_converter_expected_keys_returns_exact_913_keys() -> None:
    from voice_train.contracts import EXPECTED_CONVERTER_FLOAT_TENSORS
    from voice_train.export_gguf import derive_converter_expected_keys

    keys = derive_converter_expected_keys()
    assert len(keys) == EXPECTED_CONVERTER_FLOAT_TENSORS == 913
    assert "encoder.pre_encode.conv.0.weight" in keys
    assert "transf_decoder._decoder.embedding.token_embedding.weight" in keys
    assert "aux_ctc.heads.8.net.1.weight" in keys
    assert "aux_ctc.boundary_head.out.bias" in keys
    assert "proj_out.weight" not in keys

    # Production key set must reject empty or arbitrary state dicts
    with pytest.raises(ValueError, match="missing"):
        normalize_safetensors_keys_for_converter({}, expected_keys=keys)
    with pytest.raises(ValueError, match="unexpected"):
        normalize_safetensors_keys_for_converter(
            {"arbitrary.weight": _bf16(2, 2)}, expected_keys=keys
        )


def test_write_hex_packaging_bundle_f16_only_uses_f16_filename_and_id(tmp_path: Path) -> None:
    sha_f16 = "1122334455667788" + "0" * 48
    id_f16 = hex_custom_model_id(sha_f16)
    manifest = ExportManifest(
        merged_checkpoint_dir=str(tmp_path / "merged"),
        normalized_tensor_count=913,
        all_tensors_bf16=True,
        bf16_gguf_path=str(tmp_path / "model-bf16.gguf"),
        quantized_ggufs={"F16": str(tmp_path / "personal-F16.gguf")},
        sha256_by_quant={"F16": sha_f16},
        expected_hex_model_ids={"F16": id_f16},
        labs_required_by_quant={"F16": False},
        hex_instructions_path=str(tmp_path / "HEX_INSTALL_INSTRUCTIONS.md"),
    )
    instructions = write_hex_packaging_bundle(manifest, tmp_path).read_text()
    assert "personal-F16.gguf" in instructions
    assert "personal-Q8_0.gguf" not in instructions
    assert f"hex model use {id_f16}" in instructions


def test_run_export_smoke_test_requires_round_trip_when_requested(tmp_path: Path) -> None:
    from voice_train.export_gguf import run_export_smoke_test

    tcpp = tmp_path / "transcribe.cpp"
    bin_dir = tcpp / "build" / "bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "transcribe-quantize").write_text("#!/bin/sh\n")
    (bin_dir / "transcribe-cli").write_text("#!/bin/sh\n")

    with pytest.raises(ValueError, match="requires a checkpoint round-trip"):
        run_export_smoke_test(
            tcpp,
            tmp_path / "work",
            require_round_trip=True,
            runner=lambda cmd: None,
        )
