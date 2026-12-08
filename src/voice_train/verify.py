"""Post-training verification: blocking deployment gate plus Hex / transcribe-cli benchmarkers."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from voice_train.contracts import (
    LABS_REQUIRED_QUANT_PRESETS,
    SUPPORTED_QUANT_PRESETS,
    DeploymentGateConfig,
    DeploymentGateReport,
    QuantBenchmarkResult,
    UtteranceRecord,
    hex_custom_model_id,
    load_json,
    read_utterances_jsonl,
    save_json,
)
from voice_train.metrics import compute_asr_metrics

__all__ = [
    "benchmark_hex_cli",
    "benchmark_transcribe_cli",
    "evaluate_deployment_gate",
    "format_deployment_gate_markdown",
    "main",
]

Runner = Callable[[list[str]], tuple[int, str, str, float]]


# ---------------------------------------------------------------------------
# Blocking deployment gate
# ---------------------------------------------------------------------------


_HEX_ALLOWED_QUANTS: frozenset[str] = frozenset(SUPPORTED_QUANT_PRESETS) | set(
    LABS_REQUIRED_QUANT_PRESETS
)
_BOUNDARY_EPS = 1e-12


def _wer_cer(references: list[str], hypotheses: list[str], *, label: str) -> tuple[float, float]:
    if not references or not hypotheses:
        raise ValueError(f"{label}: references and hypotheses must both be non-empty")
    if len(references) != len(hypotheses):
        raise ValueError(
            f"{label}: length mismatch ({len(references)} references vs {len(hypotheses)} hypotheses)"
        )
    metrics = compute_asr_metrics(references, hypotheses)
    return float(metrics["normalized_wer"]), float(metrics["normalized_cer"])


def _general_wer(references: list[str], hypotheses: list[str], *, label: str) -> float:
    return _wer_cer(references, hypotheses, label=label)[0]


def evaluate_deployment_gate(
    stock_personal_refs: list[str],
    stock_personal_hyps: list[str],
    ft_pytorch_personal_hyps: list[str],
    stock_general_refs: list[str],
    stock_general_hyps: list[str],
    ft_pytorch_general_hyps: list[str],
    quant_evals: list[dict[str, Any]],
    config: DeploymentGateConfig | None = None,
    *,
    require_rtf: bool = True,
) -> DeploymentGateReport:
    """Enforce every blocking check and select a recommended Hex-importable quantization.

    Personal WER/CER must strictly improve over stock, general-speech WER must not regress beyond
    tolerance, and at least one supported Hex-importable GGUF quantization must pass parity
    (drift strictly under ``max_quant_wer_drift``) and RTF checks.
    """
    cfg = config or DeploymentGateConfig()

    stock_personal_wer, stock_personal_cer = _wer_cer(
        stock_personal_refs, stock_personal_hyps, label="stock_personal"
    )
    ft_personal_wer, ft_personal_cer = _wer_cer(
        stock_personal_refs, ft_pytorch_personal_hyps, label="ft_pytorch_personal"
    )
    stock_general_wer = _general_wer(
        stock_general_refs, stock_general_hyps, label="stock_general"
    )
    ft_general_wer = _general_wer(
        stock_general_refs, ft_pytorch_general_hyps, label="ft_pytorch_general"
    )

    wer_improved = (
        (stock_personal_wer - ft_personal_wer) >= (cfg.min_wer_improvement - _BOUNDARY_EPS)
        and ft_personal_wer < (stock_personal_wer - _BOUNDARY_EPS)
    )
    cer_improved = (
        (stock_personal_cer - ft_personal_cer) >= (cfg.min_cer_improvement - _BOUNDARY_EPS)
        and ft_personal_cer < (stock_personal_cer - _BOUNDARY_EPS)
    )
    general_regression_ok = (
        (ft_general_wer - stock_general_wer) <= (cfg.max_general_wer_regression + _BOUNDARY_EPS)
    )

    quant_results: list[QuantBenchmarkResult] = []
    unsupported_quants: set[str] = set()
    for quant_eval in quant_evals:
        quant = str(quant_eval.get("quant", "")).strip()
        quant_upper = quant.upper()
        gguf_path = str(quant_eval.get("gguf_path", ""))
        personal_hyps = list(quant_eval.get("personal_hyps") or [])
        general_hyps = quant_eval.get("general_hyps")
        rtf = quant_eval.get("end_to_end_cli_rtf")

        personal_wer, personal_cer = _wer_cer(
            stock_personal_refs, personal_hyps, label=f"quant[{quant}].personal"
        )
        quant_general_wer: float | None = None
        if general_hyps is not None:
            quant_general_wer = _general_wer(
                stock_general_refs, list(general_hyps), label=f"quant[{quant}].general"
            )

        hex_model_id = str(quant_eval.get("hex_model_id") or "")
        if not hex_model_id:
            sha = quant_eval.get("sha256") or quant_eval.get("gguf_sha256")
            if sha:
                hex_model_id = hex_custom_model_id(str(sha))

        supported = quant_upper in _HEX_ALLOWED_QUANTS
        if not supported:
            unsupported_quants.add(quant)

        wer_drift = abs(personal_wer - ft_personal_wer)
        parity_passed = (
            supported
            and wer_drift < (cfg.max_quant_wer_drift - _BOUNDARY_EPS)
            and personal_wer < (stock_personal_wer - _BOUNDARY_EPS)
            and personal_cer < (stock_personal_cer - _BOUNDARY_EPS)
            and (
                quant_general_wer is None
                or (quant_general_wer - stock_general_wer)
                <= (cfg.max_general_wer_regression + _BOUNDARY_EPS)
            )
        )
        rtf_passed: bool | None
        if rtf is None:
            rtf_passed = False if require_rtf else None
        else:
            rtf_passed = float(rtf) <= (cfg.max_end_to_end_cli_rtf + _BOUNDARY_EPS)
        labs_required = quant_upper in LABS_REQUIRED_QUANT_PRESETS
        passed = supported and parity_passed and (rtf_passed is True if require_rtf else rtf_passed is not False)

        quant_results.append(
            QuantBenchmarkResult(
                quant=quant,
                gguf_path=gguf_path,
                hex_model_id=hex_model_id,
                personal_wer=personal_wer,
                personal_cer=personal_cer,
                general_wer=quant_general_wer,
                wer_drift_vs_pytorch=wer_drift,
                end_to_end_cli_rtf=None if rtf is None else float(rtf),
                labs_required=labs_required,
                parity_passed=parity_passed,
                rtf_passed=rtf_passed,
                passed=passed,
            )
        )

    passing = {q.quant.upper(): q.quant for q in quant_results if q.passed}
    recommended_quant: str | None = None
    for preferred in ("Q8_0", "F16", "Q5_K_M", "Q6_K", "Q4_K_M"):
        if preferred in passing:
            recommended_quant = passing[preferred]
            break

    overall_passed = (
        wer_improved and cer_improved and general_regression_ok and recommended_quant is not None
    )

    blocking_reasons: list[str] = []
    if not wer_improved:
        blocking_reasons.append(
            f"Personal WER did not improve enough: stock {stock_personal_wer:.4f} -> "
            f"fine-tuned {ft_personal_wer:.4f} (need >= {cfg.min_wer_improvement:.4f} and strictly lower)."
        )
    if not cer_improved:
        blocking_reasons.append(
            f"Personal CER did not improve enough: stock {stock_personal_cer:.4f} -> "
            f"fine-tuned {ft_personal_cer:.4f} (need >= {cfg.min_cer_improvement:.4f} and strictly lower)."
        )
    if not general_regression_ok:
        blocking_reasons.append(
            f"General-speech WER regressed by {ft_general_wer - stock_general_wer:.4f} "
            f"(stock {stock_general_wer:.4f} -> fine-tuned {ft_general_wer:.4f}), exceeding "
            f"tolerance {cfg.max_general_wer_regression:.4f}."
        )
    if not quant_results:
        blocking_reasons.append("No quantized GGUF evaluations were provided; nothing can ship.")
    if recommended_quant is None and quant_results:
        details = []
        for q in quant_results:
            fails = []
            if q.quant in unsupported_quants:
                fails.append(f"unsupported Hex quantization {q.quant!r}")
            elif not q.parity_passed:
                gen_info = (
                    f", general WER {q.general_wer:.4f}" if q.general_wer is not None else ""
                )
                fails.append(
                    f"parity (drift {q.wer_drift_vs_pytorch:.4f} vs < {cfg.max_quant_wer_drift:.4f}, "
                    f"personal WER {q.personal_wer:.4f}, CER {q.personal_cer:.4f}{gen_info})"
                )
            if q.rtf_passed is False:
                if q.end_to_end_cli_rtf is None:
                    fails.append("RTF measurement missing")
                else:
                    fails.append(
                        f"RTF {q.end_to_end_cli_rtf:.2f} > {cfg.max_end_to_end_cli_rtf:.2f}"
                    )
            details.append(f"{q.quant}: {', '.join(fails) or 'failed'}")
        blocking_reasons.append(
            "No quantization passed all checks - " + "; ".join(details)
        )

    return DeploymentGateReport(
        stock_personal_wer=stock_personal_wer,
        stock_personal_cer=stock_personal_cer,
        finetuned_pytorch_personal_wer=ft_personal_wer,
        finetuned_pytorch_personal_cer=ft_personal_cer,
        stock_general_wer=stock_general_wer,
        finetuned_pytorch_general_wer=ft_general_wer,
        wer_improved=wer_improved,
        cer_improved=cer_improved,
        general_regression_ok=general_regression_ok,
        quant_results=quant_results,
        recommended_quant=recommended_quant,
        overall_passed=overall_passed,
        blocking_reasons=blocking_reasons,
    )


def format_deployment_gate_markdown(report: DeploymentGateReport) -> str:
    status = "PASSED" if report.overall_passed else "BLOCKED"
    lines = [
        f"# Deployment Gate: {status}",
        "",
        f"- **Recommended quantization:** `{report.recommended_quant}`",
        "",
        "## PyTorch personalization",
        "",
        "| Metric | Stock | Fine-tuned | Improved |",
        "| --- | --- | --- | --- |",
        (
            f"| Personal WER | {report.stock_personal_wer:.4f} | "
            f"{report.finetuned_pytorch_personal_wer:.4f} | {report.wer_improved} |"
        ),
        (
            f"| Personal CER | {report.stock_personal_cer:.4f} | "
            f"{report.finetuned_pytorch_personal_cer:.4f} | {report.cer_improved} |"
        ),
        (
            f"| General WER | {report.stock_general_wer:.4f} | "
            f"{report.finetuned_pytorch_general_wer:.4f} | {report.general_regression_ok} |"
        ),
        "",
        "## Quantization parity",
        "",
        "| Quant | WER | CER | Drift vs PyTorch | RTF | Labs | Parity | RTF ok | Passed |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for q in report.quant_results:
        rtf = "n/a" if q.end_to_end_cli_rtf is None else f"{q.end_to_end_cli_rtf:.3f}"
        rtf_ok = "n/a" if q.rtf_passed is None else str(q.rtf_passed)
        lines.append(
            f"| {q.quant} | {q.personal_wer:.4f} | {q.personal_cer:.4f} | "
            f"{q.wer_drift_vs_pytorch:.4f} | {rtf} | {q.labs_required} | "
            f"{q.parity_passed} | {rtf_ok} | {q.passed} |"
        )
    if report.blocking_reasons:
        lines += ["", "## Blocking reasons", ""]
        lines += [f"- {reason}" for reason in report.blocking_reasons]
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Benchmarkers
# ---------------------------------------------------------------------------


def _default_runner(cmd: list[str]) -> tuple[int, str, str, float]:
    start = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return proc.returncode, proc.stdout, proc.stderr, time.perf_counter() - start


def _hex_running_warning(hex_bin: str) -> str | None:
    """Best-effort daemon probe; cite the Phase 0 cold-start finding when Hex is not running."""
    binary = shutil.which(hex_bin)
    running = False
    pgrep = shutil.which("pgrep")
    if pgrep:
        for probe in (["-x", "Hex"], ["-f", "Hex.app"], ["-f", "hex daemon"]):
            try:
                result = subprocess.run(
                    [pgrep, *probe], capture_output=True, text=True, check=False
                )
            except OSError:
                break
            if result.returncode == 0 and result.stdout.strip():
                running = True
                break
    if running:
        return None
    if binary is None:
        return (
            f"`{hex_bin}` was not found on PATH and the Hex app/daemon does not appear to be "
            "running. Every CLI call cold-starts an embedded service when Hex is stopped "
            "(Phase 0: src/control/cli/embedded.rs:138), so timings below are NOT warm."
        )
    return (
        "Hex app/daemon does not appear to be running. `hex transcribe` tears down its embedded "
        "service on each invocation when Hex is stopped (Phase 0: src/control/cli/embedded.rs:138), "
        "so measured RTF includes repeated cold starts and is not a warm benchmark."
    )


def _audio_duration(rec: UtteranceRecord) -> float:
    try:
        import soundfile as sf

        return float(sf.info(rec.wav_path).duration)
    except Exception:  # noqa: BLE001 - fall back to manifest duration
        return float(rec.duration_s)


def _benchmark_metrics(references: list[str], hypotheses: list[str]) -> dict[str, Any]:
    metrics = compute_asr_metrics(references, hypotheses)
    return {
        "wer": float(metrics["normalized_wer"]),
        "cer": float(metrics["normalized_cer"]),
        "raw_wer": float(metrics["raw_wer"]),
        "raw_cer": float(metrics["raw_cer"]),
        "substitutions": int(metrics["substitutions"]),
        "deletions": int(metrics["deletions"]),
        "insertions": int(metrics["insertions"]),
        "hits": int(metrics["hits"]),
    }


def benchmark_hex_cli(
    records: list[UtteranceRecord],
    model_id: str,
    *,
    language: str = "en",
    hex_bin: str = "hex",
    warmup: bool = True,
    runner: Runner | None = None,
) -> dict[str, Any]:
    """Benchmark end-to-end local Hex CLI RTF with an injectable runner for deterministic tests."""
    if not records:
        raise ValueError("records must be non-empty")
    run = runner or _default_runner
    hex_running_warning = _hex_running_warning(hex_bin) if runner is None else None

    def invoke(rec: UtteranceRecord) -> tuple[int, str, str, float]:
        cmd = [
            hex_bin,
            "transcribe",
            rec.wav_path,
            "--model",
            model_id,
            "--language",
            language,
        ]
        return run(cmd)

    warmup_performed = False
    if warmup:
        w_code, _w_out, w_err, _w_elapsed = invoke(records[0])
        if w_code != 0:
            raise RuntimeError(
                f"hex transcribe warm-up failed for model {model_id!r} (exit {w_code}): "
                f"{(w_err or '').strip()}"
            )
        warmup_performed = True

    total_audio_s = 0.0
    total_wall_s = 0.0
    hypotheses: list[str] = []
    per_utterance: list[dict[str, Any]] = []
    for rec in records:
        duration = _audio_duration(rec)
        code, stdout, stderr, elapsed = invoke(rec)
        if code != 0:
            raise RuntimeError(
                f"hex transcribe failed on {rec.utterance_id!r} ({rec.wav_path}) "
                f"with exit code {code}: {(stderr or stdout or '').strip()}"
            )
        hypothesis = (stdout or "").strip()
        hypotheses.append(hypothesis)
        total_audio_s += duration
        total_wall_s += float(elapsed)
        per_utterance.append(
            {
                "utterance_id": rec.utterance_id,
                "wav_path": rec.wav_path,
                "duration_s": duration,
                "wall_s": float(elapsed),
                "exit_code": int(code),
                "hypothesis": hypothesis,
                "reference": rec.reference_text,
            }
        )

    references = [rec.reference_text for rec in records]
    return {
        "model_id": model_id,
        "language": language,
        "hex_bin": hex_bin,
        "end_to_end_cli_rtf": (total_wall_s / total_audio_s) if total_audio_s > 0 else 0.0,
        "total_audio_s": total_audio_s,
        "total_wall_s": total_wall_s,
        "warmup_performed": warmup_performed,
        "hex_running_warning": hex_running_warning,
        "metrics": _benchmark_metrics(references, hypotheses),
        "hypotheses": hypotheses,
        "per_utterance": per_utterance,
    }


def benchmark_transcribe_cli(
    records: list[UtteranceRecord],
    gguf_path: str | Path,
    transcribe_cli_bin: str | Path,
    *,
    language: str = "en",
    transcript_mode: str = "verbatim",
    runner: Runner | None = None,
) -> dict[str, Any]:
    """Benchmark a GGUF through transcribe.cpp's ``transcribe-cli`` (Colab Cell 7 parity)."""
    if not records:
        raise ValueError("records must be non-empty")
    run = runner or _default_runner
    gguf = str(gguf_path)
    binary = str(transcribe_cli_bin)

    total_audio_s = 0.0
    total_wall_s = 0.0
    hypotheses: list[str] = []
    per_utterance: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="transcribe_cli_bench_") as tmp_dir:
        tmp_txt = Path(tmp_dir) / "out.txt"
        for rec in records:
            if tmp_txt.exists():
                tmp_txt.unlink()
            cmd = [
                binary,
                "-m",
                gguf,
                "-l",
                language,
                "--style",
                transcript_mode,
                "-o",
                str(tmp_txt),
                rec.wav_path,
            ]
            duration = _audio_duration(rec)
            code, stdout, stderr, elapsed = run(cmd)
            if code != 0:
                raise RuntimeError(
                    f"transcribe-cli failed on {rec.utterance_id!r} ({rec.wav_path}) "
                    f"with exit code {code}: {(stderr or stdout or '').strip()}"
                )
            if tmp_txt.exists():
                hypothesis = tmp_txt.read_text(encoding="utf-8", errors="replace").strip()
            else:
                hypothesis = (stdout or "").strip()
            hypotheses.append(hypothesis)
            total_audio_s += duration
            total_wall_s += float(elapsed)
            per_utterance.append(
                {
                    "utterance_id": rec.utterance_id,
                    "wav_path": rec.wav_path,
                    "duration_s": duration,
                    "wall_s": float(elapsed),
                    "exit_code": int(code),
                    "hypothesis": hypothesis,
                    "reference": rec.reference_text,
                }
            )

    references = [rec.reference_text for rec in records]
    return {
        "gguf_path": gguf,
        "transcribe_cli_bin": binary,
        "language": language,
        "transcript_mode": transcript_mode,
        "end_to_end_cli_rtf": (total_wall_s / total_audio_s) if total_audio_s > 0 else 0.0,
        "total_audio_s": total_audio_s,
        "total_wall_s": total_wall_s,
        "metrics": _benchmark_metrics(references, hypotheses),
        "hypotheses": hypotheses,
        "per_utterance": per_utterance,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _gate_from_bundle(bundle: dict[str, Any], args: argparse.Namespace) -> DeploymentGateReport:
    config_data = dict(bundle.get("config") or {})
    if args.max_quant_drift is not None:
        config_data["max_quant_wer_drift"] = args.max_quant_drift
    if args.max_general_regression is not None:
        config_data["max_general_wer_regression"] = args.max_general_regression
    if args.max_rtf is not None:
        config_data["max_end_to_end_cli_rtf"] = args.max_rtf
    config = DeploymentGateConfig(**config_data)
    return evaluate_deployment_gate(
        stock_personal_refs=list(bundle["stock_personal_refs"]),
        stock_personal_hyps=list(bundle["stock_personal_hyps"]),
        ft_pytorch_personal_hyps=list(bundle["ft_pytorch_personal_hyps"]),
        stock_general_refs=list(bundle.get("stock_general_refs") or []),
        stock_general_hyps=list(bundle.get("stock_general_hyps") or []),
        ft_pytorch_general_hyps=list(bundle.get("ft_pytorch_general_hyps") or []),
        quant_evals=list(bundle.get("quant_evals") or []),
        config=config,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m voice_train.verify",
        description="Deployment gate and Hex/transcribe-cli benchmarkers.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    gate_parser = sub.add_parser("gate", help="Enforce the blocking deployment gate")
    gate_parser.add_argument("--eval-bundle", required=True, help="eval_results.json bundle")
    gate_parser.add_argument("--output-dir", required=True)
    gate_parser.add_argument("--max-quant-drift", type=float, default=None)
    gate_parser.add_argument("--max-general-regression", type=float, default=None)
    gate_parser.add_argument("--max-rtf", type=float, default=None)

    hex_parser = sub.add_parser("hex-bench", help="Benchmark local Hex CLI end-to-end RTF")
    hex_parser.add_argument("--manifest", required=True)
    hex_parser.add_argument("--model-id", required=True)
    hex_parser.add_argument("--language", default="en")
    hex_parser.add_argument("--output", required=True)
    hex_parser.add_argument("--stock-model-id", default=None)
    hex_parser.add_argument("--hex-bin", default="hex")
    hex_parser.add_argument("--no-warmup", action="store_true")

    args = parser.parse_args(argv)

    if args.command == "gate":
        bundle = load_json(args.eval_bundle)
        report = _gate_from_bundle(bundle, args)
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        save_json(report, out_dir / "deployment_gate_report.json")
        (out_dir / "deployment_gate_report.md").write_text(
            format_deployment_gate_markdown(report), encoding="utf-8"
        )
        if report.overall_passed:
            print(f"Deployment gate PASSED (recommended quant: {report.recommended_quant}).")
            return 0
        print("Deployment gate BLOCKED:", file=sys.stderr)
        for reason in report.blocking_reasons:
            print(f"  - {reason}", file=sys.stderr)
        return 1

    records = read_utterances_jsonl(args.manifest)
    custom = benchmark_hex_cli(
        records,
        args.model_id,
        language=args.language,
        hex_bin=args.hex_bin,
        warmup=not args.no_warmup,
    )
    payload: dict[str, Any] = {"custom": custom}
    if args.stock_model_id:
        stock = benchmark_hex_cli(
            records,
            args.stock_model_id,
            language=args.language,
            hex_bin=args.hex_bin,
            warmup=not args.no_warmup,
        )
        payload["stock"] = stock
        payload["wer_improvement"] = stock["metrics"]["wer"] - custom["metrics"]["wer"]
    save_json(payload, args.output)
    print(
        f"Hex CLI RTF: custom {custom['end_to_end_cli_rtf']:.3f} "
        f"(WER {custom['metrics']['wer']:.4f}) -> {args.output}"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
