"""Tests for the blocking deployment gate and Hex / transcribe-cli benchmarkers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from voice_train.contracts import DeploymentGateConfig, UtteranceRecord
from voice_train.verify import (
    benchmark_hex_cli,
    benchmark_transcribe_cli,
    evaluate_deployment_gate,
    format_deployment_gate_markdown,
    main,
)

_REF = "a b c d e f g h i j"  # 10 reference words


def _refs(utterances: int = 100) -> list[str]:
    return [_REF] * utterances


def _hyps_with_errors(refs: list[str], total_errors: int) -> list[str]:
    """Deterministically distribute exactly ``total_errors`` word substitutions."""
    hyps: list[str] = []
    remaining = total_errors
    for ref in refs:
        tokens = ref.split()
        k = min(remaining, len(tokens))
        hyp = ["zzz" if i < k else tok for i, tok in enumerate(tokens)]
        remaining -= k
        hyps.append(" ".join(hyp))
    if remaining > 0:
        hyps[-1] += " " + " ".join(["zzz"] * remaining)
    return hyps


def _quant(quant: str, personal_hyps: list[str], **kwargs) -> dict:
    data = {
        "quant": quant,
        "gguf_path": f"/models/cohere-{quant}.gguf",
        "personal_hyps": personal_hyps,
        "general_hyps": None,
        "end_to_end_cli_rtf": 0.2,
    }
    data.update(kwargs)
    return data


def _passing_bundle() -> dict:
    refs = _refs()
    stock = _hyps_with_errors(refs, 500)
    ft = _hyps_with_errors(refs, 100)
    general_refs = ["hello world"] * 10
    general = ["hello world"] * 10
    return {
        "stock_personal_refs": refs,
        "stock_personal_hyps": stock,
        "ft_pytorch_personal_hyps": ft,
        "stock_general_refs": general_refs,
        "stock_general_hyps": general,
        "ft_pytorch_general_hyps": general,
        "quant_evals": [
            _quant("F16", _hyps_with_errors(refs, 104), end_to_end_cli_rtf=0.25),
            _quant("Q8_0", _hyps_with_errors(refs, 100), end_to_end_cli_rtf=0.2),
        ],
    }


def _run_gate(bundle: dict, config: DeploymentGateConfig | None = None):
    return evaluate_deployment_gate(
        stock_personal_refs=bundle["stock_personal_refs"],
        stock_personal_hyps=bundle["stock_personal_hyps"],
        ft_pytorch_personal_hyps=bundle["ft_pytorch_personal_hyps"],
        stock_general_refs=bundle["stock_general_refs"],
        stock_general_hyps=bundle["stock_general_hyps"],
        ft_pytorch_general_hyps=bundle["ft_pytorch_general_hyps"],
        quant_evals=bundle["quant_evals"],
        config=config,
    )


# ---------------------------------------------------------------------------
# evaluate_deployment_gate
# ---------------------------------------------------------------------------


def test_all_passing_recommends_q8_0():
    report = _run_gate(_passing_bundle())
    assert report.overall_passed is True
    assert report.wer_improved is True
    assert report.cer_improved is True
    assert report.general_regression_ok is True
    assert report.recommended_quant == "Q8_0"
    assert report.blocking_reasons == []
    by_quant = {q.quant: q for q in report.quant_results}
    assert by_quant["Q8_0"].parity_passed is True
    assert by_quant["Q8_0"].wer_drift_vs_pytorch == pytest.approx(0.0)
    assert by_quant["Q8_0"].rtf_passed is True
    assert by_quant["F16"].labs_required is False


def test_labs_required_for_q5_k_m():
    bundle = _passing_bundle()
    refs = bundle["stock_personal_refs"]
    bundle["quant_evals"] = [_quant("Q5_K_M", _hyps_with_errors(refs, 100), end_to_end_cli_rtf=0.2)]
    report = _run_gate(bundle)
    assert report.quant_results[0].labs_required is True
    assert report.recommended_quant == "Q5_K_M"


def test_blocks_when_wer_does_not_improve():
    bundle = _passing_bundle()
    bundle["ft_pytorch_personal_hyps"] = bundle["stock_personal_hyps"]
    report = _run_gate(bundle)
    assert report.wer_improved is False
    assert report.overall_passed is False
    assert any("WER" in reason for reason in report.blocking_reasons)


def test_blocks_when_cer_does_not_improve():
    refs = ["cat dog"] * 10
    stock = ["bat fog"] * 10
    ft = ["cat elephant"] * 10
    general = ["hello world"] * 10
    report = evaluate_deployment_gate(
        stock_personal_refs=refs,
        stock_personal_hyps=stock,
        ft_pytorch_personal_hyps=ft,
        stock_general_refs=general,
        stock_general_hyps=general,
        ft_pytorch_general_hyps=general,
        quant_evals=[],
    )
    assert report.wer_improved is True
    assert report.cer_improved is False
    assert report.overall_passed is False
    assert any("CER" in reason for reason in report.blocking_reasons)


def test_blocks_on_general_speech_regression():
    bundle = _passing_bundle()
    bundle["ft_pytorch_general_hyps"] = ["hello there"] * 10
    report = _run_gate(bundle)
    assert report.general_regression_ok is False
    assert report.overall_passed is False
    assert any("General-speech" in reason for reason in report.blocking_reasons)


def test_quant_drift_threshold_is_strict():
    refs = _refs()
    stock = _hyps_with_errors(refs, 500)
    ft = _hyps_with_errors(refs, 100)
    general = ["hello world"] * 10

    def gate(quant_hyps: list[str]):
        return evaluate_deployment_gate(
            stock_personal_refs=refs,
            stock_personal_hyps=stock,
            ft_pytorch_personal_hyps=ft,
            stock_general_refs=general,
            stock_general_hyps=general,
            ft_pytorch_general_hyps=general,
            quant_evals=[_quant("Q8_0", quant_hyps, end_to_end_cli_rtf=0.2)],
        )

    failing = gate(_hyps_with_errors(refs, 106))  # drift 0.006 >= 0.005
    assert failing.quant_results[0].wer_drift_vs_pytorch == pytest.approx(0.006)
    assert failing.quant_results[0].parity_passed is False
    assert failing.overall_passed is False

    passing = gate(_hyps_with_errors(refs, 104))  # drift 0.004 < 0.005
    assert passing.quant_results[0].wer_drift_vs_pytorch == pytest.approx(0.004)
    assert passing.quant_results[0].parity_passed is True
    assert passing.overall_passed is True


def test_blocks_when_rtf_exceeds_limit():
    refs = _refs()
    stock = _hyps_with_errors(refs, 500)
    ft = _hyps_with_errors(refs, 100)
    general = ["hello world"] * 10
    report = evaluate_deployment_gate(
        stock_personal_refs=refs,
        stock_personal_hyps=stock,
        ft_pytorch_personal_hyps=ft,
        stock_general_refs=general,
        stock_general_hyps=general,
        ft_pytorch_general_hyps=general,
        quant_evals=[_quant("Q8_0", ft, end_to_end_cli_rtf=0.75)],
    )
    assert report.quant_results[0].rtf_passed is False
    assert report.quant_results[0].passed is False
    assert report.recommended_quant is None
    assert report.overall_passed is False
    assert any("RTF" in reason for reason in report.blocking_reasons)


def test_hex_model_id_computed_from_sha256():
    refs = _refs()
    stock = _hyps_with_errors(refs, 500)
    ft = _hyps_with_errors(refs, 100)
    general = ["hello world"] * 10
    sha = "0123456789abcdef" + "0" * 48
    report = evaluate_deployment_gate(
        stock_personal_refs=refs,
        stock_personal_hyps=stock,
        ft_pytorch_personal_hyps=ft,
        stock_general_refs=general,
        stock_general_hyps=general,
        ft_pytorch_general_hyps=general,
        quant_evals=[_quant("F16", ft, sha256=sha)],
    )
    assert report.quant_results[0].hex_model_id == "custom-0123456789abcdef"


def test_gate_markdown_contains_status_and_reasons():
    report = _run_gate(_passing_bundle())
    md = format_deployment_gate_markdown(report)
    assert "Deployment Gate: PASSED" in md
    assert "Q8_0" in md


# ---------------------------------------------------------------------------
# CLI gate exit codes
# ---------------------------------------------------------------------------


def test_cli_gate_exit_codes(tmp_path: Path):
    bundle = _passing_bundle()
    bundle_path = tmp_path / "eval_results.json"
    bundle_path.write_text(json.dumps(bundle))

    out_dir = tmp_path / "gate_pass"
    assert main(["gate", "--eval-bundle", str(bundle_path), "--output-dir", str(out_dir)]) == 0
    assert (out_dir / "deployment_gate_report.json").exists()
    assert (out_dir / "deployment_gate_report.md").exists()

    failing = dict(bundle)
    failing["ft_pytorch_personal_hyps"] = bundle["stock_personal_hyps"]
    fail_path = tmp_path / "eval_fail.json"
    fail_path.write_text(json.dumps(failing))
    assert main(["gate", "--eval-bundle", str(fail_path), "--output-dir", str(tmp_path / "fail")]) == 1


# ---------------------------------------------------------------------------
# Benchmarkers
# ---------------------------------------------------------------------------


def _bench_records(factory, count: int = 3, duration_s: float = 1.0) -> list[UtteranceRecord]:
    records = []
    for i in range(count):
        wav = factory(f"bench_{i}.wav", total_duration_s=duration_s, segments=[(0.2, 0.8)])
        records.append(
            UtteranceRecord(
                utterance_id=f"u{i}",
                session_id="sess",
                source_audio=str(wav),
                wav_path=str(wav),
                start_s=0.0,
                end_s=duration_s,
                duration_s=duration_s,
                reference_text="hello world",
            )
        )
    return records


def test_benchmark_hex_cli_flags_warmup_and_rtf(synthetic_wav_factory):
    records = _bench_records(synthetic_wav_factory, count=3, duration_s=1.0)
    commands: list[list[str]] = []

    def runner(cmd: list[str]):
        commands.append(cmd)
        return 0, "hello world", "", 0.5

    result = benchmark_hex_cli(records, "custom-abc", warmup=True, runner=runner)

    assert len(commands) == 4  # one warm-up + three timed calls
    assert commands[0] == [
        "hex",
        "transcribe",
        records[0].wav_path,
        "--model",
        "custom-abc",
        "--language",
        "en",
    ]
    assert result["warmup_performed"] is True
    assert result["hex_running_warning"] is None
    assert result["total_audio_s"] == pytest.approx(3.0)
    assert result["total_wall_s"] == pytest.approx(1.5)
    assert result["end_to_end_cli_rtf"] == pytest.approx(0.5)
    assert result["metrics"]["wer"] == pytest.approx(0.0)
    assert result["hypotheses"] == ["hello world", "hello world", "hello world"]

    no_warmup_commands: list[list[str]] = []

    def runner2(cmd: list[str]):
        no_warmup_commands.append(cmd)
        return 0, "hello world", "", 0.25

    result2 = benchmark_hex_cli(records, "custom-abc", warmup=False, runner=runner2)
    assert len(no_warmup_commands) == 3
    assert result2["warmup_performed"] is False
    assert result2["end_to_end_cli_rtf"] == pytest.approx(0.25)


def test_benchmark_hex_cli_warns_when_hex_missing(monkeypatch):
    # Force the probe to see no Hex process and no binary.
    import voice_train.verify as verify_mod

    def _fake_run(cmd, *a, **k):
        if cmd[0].endswith("pgrep"):
            return type("R", (), {"returncode": 1, "stdout": "", "stderr": ""})()
        return type("R", (), {"returncode": 0, "stdout": "hi", "stderr": ""})()

    monkeypatch.setattr(verify_mod.shutil, "which", lambda name: "/usr/bin/pgrep" if name == "pgrep" else None)
    monkeypatch.setattr(verify_mod.subprocess, "run", _fake_run)
    records = [
        UtteranceRecord(
            utterance_id="u0",
            session_id="s",
            source_audio="a.wav",
            wav_path="a.wav",
            start_s=0.0,
            end_s=1.0,
            duration_s=1.0,
            reference_text="hi",
        )
    ]
    result = benchmark_hex_cli(
        records, "custom-abc", warmup=False, runner=lambda cmd: (0, "hi", "", 0.1)
    )
    # Injected runner skips the probe by contract.
    assert result["hex_running_warning"] is None

    result_real = benchmark_hex_cli(records, "custom-abc", warmup=False)
    assert result_real["hex_running_warning"]
    assert "embedded.rs:138" in result_real["hex_running_warning"]


def test_benchmark_transcribe_cli_flags_and_rtf(synthetic_wav_factory, tmp_path: Path):
    records = _bench_records(synthetic_wav_factory, count=2, duration_s=1.0)
    commands: list[list[str]] = []

    def runner(cmd: list[str]):
        commands.append(cmd)
        out_path = Path(cmd[cmd.index("-o") + 1])
        out_path.write_text("hello world\n")
        return 0, "", "", 0.25

    result = benchmark_transcribe_cli(
        records,
        gguf_path=tmp_path / "model.gguf",
        transcribe_cli_bin=tmp_path / "transcribe-cli",
        runner=runner,
    )

    assert len(commands) == 2
    cmd = commands[0]
    assert cmd[:7] == [
        str(tmp_path / "transcribe-cli"),
        "-m",
        str(tmp_path / "model.gguf"),
        "-l",
        "en",
        "--style",
        "verbatim",
    ]
    assert cmd[7] == "-o"
    assert cmd[9] == records[0].wav_path
    assert result["total_audio_s"] == pytest.approx(2.0)
    assert result["total_wall_s"] == pytest.approx(0.5)
    assert result["end_to_end_cli_rtf"] == pytest.approx(0.25)
    assert result["hypotheses"] == ["hello world", "hello world"]
    assert result["metrics"]["wer"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Regression tests for Phase 1 supervisor audit findings
# ---------------------------------------------------------------------------


def test_gate_rejects_empty_eval_lists():
    bundle = _passing_bundle()
    bad = dict(bundle, ft_pytorch_personal_hyps=[])
    with pytest.raises(ValueError, match="non-empty"):
        _run_gate(bad)

    bad_gen = dict(bundle, stock_general_refs=[], stock_general_hyps=[], ft_pytorch_general_hyps=[])
    with pytest.raises(ValueError, match="non-empty"):
        _run_gate(bad_gen)


def test_gate_blocks_missing_rtf_and_unsupported_quants():
    bundle = _passing_bundle()
    refs = bundle["stock_personal_refs"]
    bundle["quant_evals"] = [_quant("Q8_0", _hyps_with_errors(refs, 100), end_to_end_cli_rtf=None)]
    report = _run_gate(bundle)
    assert report.overall_passed is False
    assert report.quant_results[0].rtf_passed is False
    assert any("RTF measurement missing" in r for r in report.blocking_reasons)

    bundle2 = _passing_bundle()
    bundle2["quant_evals"] = [_quant("BF16", _hyps_with_errors(refs, 100), end_to_end_cli_rtf=0.2)]
    report2 = _run_gate(bundle2)
    assert report2.overall_passed is False
    assert report2.recommended_quant is None
    assert any("unsupported Hex quantization" in r for r in report2.blocking_reasons)


def test_gate_floating_point_boundaries():
    refs = _refs(100)  # 1000 words
    stock = _hyps_with_errors(refs, 500)
    ft = _hyps_with_errors(refs, 100)  # WER = 0.100
    # 0.105 vs 0.100 has exact drift 0.005 -> MUST fail strict < 0.005!
    quant_0105 = _hyps_with_errors(refs, 105)
    # General speech 0.405 vs 0.400 -> exact regression 0.005 -> MUST pass <= 0.005!
    gen_refs = _refs(100)
    gen_stock = _hyps_with_errors(gen_refs, 400)  # 0.400
    gen_ft = _hyps_with_errors(gen_refs, 405)  # 0.405

    report = evaluate_deployment_gate(
        stock_personal_refs=refs,
        stock_personal_hyps=stock,
        ft_pytorch_personal_hyps=ft,
        stock_general_refs=gen_refs,
        stock_general_hyps=gen_stock,
        ft_pytorch_general_hyps=gen_ft,
        quant_evals=[_quant("Q8_0", quant_0105, end_to_end_cli_rtf=0.2)],
    )
    assert report.general_regression_ok is True
    assert report.quant_results[0].parity_passed is False
    assert report.overall_passed is False


def test_benchmarkers_raise_on_nonzero_exit(synthetic_wav_factory, tmp_path: Path):
    records = _bench_records(synthetic_wav_factory, count=2, duration_s=1.0)
    with pytest.raises(RuntimeError, match="warm-up failed"):
        benchmark_hex_cli(records, "custom-abc", warmup=True, runner=lambda cmd: (1, "", "boom", 0.01))
    with pytest.raises(RuntimeError, match="hex transcribe failed"):
        benchmark_hex_cli(records, "custom-abc", warmup=False, runner=lambda cmd: (1, "", "boom", 0.01))
    with pytest.raises(RuntimeError, match="transcribe-cli failed"):
        benchmark_transcribe_cli(
            records,
            gguf_path=tmp_path / "m.gguf",
            transcribe_cli_bin=tmp_path / "cli",
            runner=lambda cmd: (1, "", "boom", 0.01),
        )
