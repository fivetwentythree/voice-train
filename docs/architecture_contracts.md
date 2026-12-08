# Voice Train — Master Architecture & Module Contracts

This document defines the locked interfaces, CLI entry points, file ownership, and Phase 0-audited
invariants for all implementation workers. Every worker must obey these exact contracts so parallel
worktrees merge cleanly and the Colab notebook invokes every stage without glue hacks.

## 1. Upstream Pins & Invariants (from `docs/phase0_gguf_feasibility_report.md`)

- **Model:** `CohereLabs/cohere-transcribe-2.0-nano` @ `5c711e69110b7a9759876fe2e1ad4d831ab7bdc8`
- **Transformers:** PyPI `transformers==5.27.0` (Python 3.11–3.13; `.python-version` is `3.12`)
- **transcribe.cpp:** `https://github.com/handy-computer/transcribe.cpp.git` @ `fcdf11ce393741db1bf7a84c9d3b6d74c6684866`
- **Hex by Anomaly:** `https://github.com/anomalyco/hex.git` @ `0bc0d8db1405de272ee18320728a89ab95e9ddcc`
- **Training audio limit:** strictly `<= 28.0s` (`MAX_TRAINING_CLIP_SEC`; model rejects `> 35.0s` with `output_labels=True`)
- **Feature layout:** `input_features` is `(B, T, 128)`, `attention_mask` is `(B, T)` → SpecAugment masks time on **axis 1**, frequency on **axis 2**.
- **Training forward contract:** ALWAYS pass BOTH processor-produced `decoder_input_ids` AND `labels` together; NEVER pass masked `labels` alone.
- **Frozen BatchNorm1d contract:** `model.encoder.layers.*.conv.norm` MUST be placed in `.eval()` mode during training even after `model.train()` is called.
- **LoRA clean merge contract:** standard LoRA (`use_dora=False`, `lora_bias=False`, `bias="none"`, `modules_to_save=None`). `use_rslora=True` is allowed because PEFT folds `alpha / sqrt(r)` cleanly into `W` with zero extra keys.
- **Export normalizer contract:**
  1. `merged = peft_model.merge_and_unload(); merged.to(torch.bfloat16)` (casts `_keep_in_fp32_modules_strict=["alignment_head"]` to BF16).
  2. Save single-file `model.safetensors` (`max_shard_size="50GB"`, `save_original_format=True`), then strip leading `"model."` from backbone keys (`core_model_loading.py:1709/2024` bug), drop duplicate `proj_out.weight` if present, assert exact **913** required BF16 float tensors with finite values and zero unexpected extra keys.
  3. Call `processor.save_pretrained(export_dir)` AND restore `prompt_template` and `prompt_slots` from `BASE_PROMPT_TEMPLATE` / `BASE_PROMPT_SLOTS` into `export_dir/processor_config.json`.
  4. Run `scripts/convert-cohere_v2.py` through our Python runtime shim injecting `SPM_WORD_START = "\u2581"`, `TRANSCRIPT_MODES = ("verbatim", "clean")`, `CTC_UNKNOWN_PIECE = "<unk>"`, and `_normalize_ctc_piece` onto `transformers.models.cohere_asr_v2.processing_cohere_asr_v2` (NEVER `scripts/envs/cohere_v2`).
  5. Build quantizer with `cmake -DTRANSCRIBE_BUILD_TOOLS=ON -DCMAKE_BUILD_TYPE=Release` + `--target transcribe-quantize`.
  6. Quantize to `F16`, `Q8_0`, and `Q5_K_M` (`Q5_K_S` does not exist; Hex rejects `BF16`; `Q5_K_M` requires *Labs › Smaller model files* in Hex).
  7. Hex custom model ID is `custom-<sha256[:16]>`. Warm RTF benchmarks require Hex running and measure **end-to-end CLI RTF**.

## 2. Locked Module & CLI Contracts (Zero Overlap Across 4 Parallel Workers)

### Worker 1 (`data_pipeline`)
- Files owned:
  - `src/voice_train/audio_qc.py`
  - `src/voice_train/dataset_pipeline.py`
  - `tests/test_audio_qc.py`
  - `tests/test_dataset_pipeline.py`
- Public Python APIs:
  - `audio_qc.inspect_audio_file(path, ...) -> AudioQCReport`
  - `audio_qc.run_preflight_qc(input_dir, output_json=None, ...) -> dict`
  - `dataset_pipeline.normalize_audio_to_wav16k(src_path, dst_path, ...) -> Path`
  - `dataset_pipeline.slice_audio_vad(wav_path, out_dir, session_id, ..., vad_backend="auto") -> list[UtteranceRecord]`
  - `dataset_pipeline.pretranscribe_utterances(records, transcriber, review_csv_path, manifest_path) -> list[UtteranceRecord]`
  - `dataset_pipeline.ingest_reviewed_csv(manifest_path, review_csv_path, out_manifest_path) -> list[UtteranceRecord]`
  - `dataset_pipeline.split_sessions(records, train_ratio=0.75, val_ratio=0.125, test_ratio=0.125, seed=42, require_min_sessions=3) -> dict[str, list[UtteranceRecord]]`
  - `dataset_pipeline.assert_no_split_leakage(splits, ngram_size=5, jaccard_threshold=0.70) -> None` (raises `SplitLeakageError`)
- Locked CLIs:
  - `python -m voice_train.audio_qc --input-dir <dir> --output <qc.json>`
  - `python -m voice_train.dataset_pipeline prepare --input-dir <raw_dir> --work-dir <work_dir> [--language en] [--transcript-mode verbatim] [--max-clip-sec 28.0] [--pretranscribe] [--model-id ...]`
  - `python -m voice_train.dataset_pipeline split --manifest <raw_manifest.jsonl> --review-csv <review_transcripts.csv> --out-dir <splits_dir> [--seed 42]`

### Worker 2 (`baseline_and_verify`)
- Files owned:
  - `src/voice_train/metrics.py`
  - `src/voice_train/baseline.py`
  - `src/voice_train/verify.py`
  - `tests/test_metrics_and_baseline.py`
  - `tests/test_verify.py`
- Public Python APIs:
  - `metrics.compute_asr_metrics(references, hypotheses) -> dict` (raw + normalized WER/CER, S/D/I/H, alignments)
  - `metrics.bootstrap_wer_delta_ci(references, stock_hyps, finetuned_hyps, n_resamples=500, seed=42) -> dict`
  - `baseline.apply_hex_replacements(text, rules) -> str` (exact Python port of `anomalyco/hex` `text_replacements.rs`)
  - `baseline.classify_baseline_errors(references, hypotheses) -> tuple[list[ErrorPairClassification], list[dict[str, str]]]`
  - `baseline.evaluate_baseline(records, hypotheses, ...) -> BaselineReport`
  - `baseline.run_zero_shot_baseline(manifest_path, output_dir, ..., transcriber=None) -> BaselineReport`
  - `verify.evaluate_deployment_gate(stock_personal_refs, stock_personal_hyps, ft_pytorch_personal_hyps, stock_general_refs, stock_general_hyps, ft_pytorch_general_hyps, quant_evals, config=DeploymentGateConfig()) -> DeploymentGateReport`
  - `verify.benchmark_hex_cli(records, model_id, language="en", hex_bin="hex", warmup=True, runner=None) -> dict`
- Locked CLIs:
  - `python -m voice_train.baseline --manifest <eval_manifest.jsonl> --output-dir <out_dir> [--language en] [--transcript-mode verbatim] [--model-id ...]`
  - `python -m voice_train.verify gate --eval-bundle <eval_results.json> --output-dir <out_dir> [--max-quant-drift 0.005] [--max-general-regression 0.005] [--max-rtf 0.50]`
  - `python -m voice_train.verify hex-bench --manifest <test.jsonl> --model-id <custom-id> --language en --output <hex_bench.json> [--stock-model-id cohere_transcribe_2_nano] [--hex-bin hex]`

### Worker 3 (`trainer_a100`)
- Files owned:
  - `src/voice_train/augment.py`
  - `src/voice_train/replay.py`
  - `src/voice_train/train_lora.py`
  - `tests/test_augment_and_replay.py`
  - `tests/test_train_lora.py`
- Public Python APIs:
  - `augment.SpecAugment(freq_mask_param=18, num_freq_masks=2, time_mask_ratio=0.05, num_time_masks=2, fill_value=0.0)` operating on `(B, T, 128)` respecting `attention_mask` `(B, T)`
  - `augment.perturb_waveform(audio, sample_rate=16000, speed_factors=(0.95, 1.0, 1.05), gain_jitter_db=3.0, rng=None) -> np.ndarray`
  - `replay.prepare_replay_and_general_eval(cache_dir, replay_count=200, eval_count=100, ...) -> tuple[list[UtteranceRecord], list[UtteranceRecord]]`
  - `replay.mix_epoch_records(personal_records, replay_records, replay_ratio=0.15, seed=42) -> list[UtteranceRecord]`
  - `train_lora.LengthBucketBatchSampler(durations, batch_size, seed=42)`
  - `train_lora.CohereAsrV2DataCollator(processor, spec_augment=None, language="en", transcript_mode="verbatim", training=True, max_audio_sec=28.0)`
  - `train_lora.apply_selective_freezing(model, config: TrainingConfig) -> dict[str, int]`
  - `train_lora.enforce_frozen_batchnorm_eval(model) -> int`
  - `train_lora.build_lora_config(config: TrainingConfig) -> Any` (builds `peft.LoraConfig` targeting exact allowed modules)
  - `train_lora.train_lora(train_manifest, val_manifest, config: TrainingConfig, replay_manifest=None) -> dict`
- Locked CLI:
  - `python -m voice_train.train_lora --train-manifest <train.jsonl> --val-manifest <val.jsonl> --output-dir <runs/lora> [--replay-manifest <replay.jsonl>] [--replay-ratio 0.15] [--epochs 6] [--lr 1.5e-4] [--batch-size 8] [--grad-accum 2] [--lora-r 16] [--freeze-encoder-layers 8] [--resume]`

### Worker 4 (`export_hex_and_notebook`)
- Files owned:
  - `src/voice_train/export_gguf.py`
  - `src/voice_train/build_notebook.py`
  - `notebooks/cohere_transcribe_personalize_colab.ipynb`
  - `tests/test_export_gguf.py`
  - `tests/test_notebook.py`
- Public Python APIs:
  - `export_gguf.normalize_ctc_piece(piece: str) -> str`
  - `export_gguf.install_transformers_527_converter_shim() -> None`
  - `export_gguf.normalize_safetensors_keys_for_converter(state_dict: dict[str, Any], expected_keys: set[str] | None = None) -> dict[str, Any]`
  - `export_gguf.restore_processor_prompt_config(export_dir: Path, base_processor_config: dict | None = None) -> Path`
  - `export_gguf.merge_and_export_normalized_checkpoint(base_model_id, adapter_dir, export_dir, ...) -> Path`
  - `export_gguf.build_transcribe_quantize(transcribe_cpp_dir: Path) -> Path`
  - `export_gguf.convert_to_bf16_gguf(checkpoint_dir: Path, transcribe_cpp_dir: Path, output_gguf: Path, ...) -> Path`
  - `export_gguf.quantize_gguf_variants(bf16_gguf: Path, quantize_bin: Path, out_dir: Path, presets=("F16", "Q8_0", "Q5_K_M")) -> dict[str, Path]`
  - `export_gguf.run_export_smoke_test(transcribe_cpp_dir: Path, work_dir: Path, ...) -> dict`
  - `export_gguf.write_hex_packaging_bundle(manifest: ExportManifest, output_dir: Path) -> Path`
  - `build_notebook.build_colab_notebook() -> nbformat.NotebookNode`
  - `build_notebook.write_colab_notebook(output_path: Path) -> Path`
- Locked CLIs:
  - `python -m voice_train.export_gguf export --base-model-id <id> --adapter-dir <adapter> --output-dir <export_dir> --transcribe-cpp-dir <dir> [--quants F16 Q8_0 Q5_K_M]`
  - `python -m voice_train.export_gguf smoke-test --transcribe-cpp-dir <dir> --work-dir <dir> [--checkpoint-dir <dir>]`
  - `python -m voice_train.build_notebook --output notebooks/cohere_transcribe_personalize_colab.ipynb`

## 3. Dependency & Testability Rules
- Core runtime libraries (`numpy`, `scipy`, `soundfile`, `jiwer==4.0.0`, `safetensors`, `pyyaml`, `nbformat`) plus `torch` (in `[dev]`) are available in the local macOS CI environment (`uv sync --extra dev`).
- Use `jiwer>=4.0` APIs (`jiwer.process_words`, `jiwer.process_characters`, `jiwer.wer`, `jiwer.cer`) — do NOT call removed `jiwer 2.x` functions (`compute_measures`).
- Every module MUST import cleanly in the local `[dev]` environment **without** requiring `transformers`, `peft`, `torchaudio`, `silero_vad`, `datasets`, `accelerate`, or `gguf` at import time (lazy-import Colab-only ML packages inside the functions/classes that actually need them, with clear install hints on `ImportError`).
- That way the **Local CI Gate** (`uv run pytest`) tests real `torch.bfloat16` safetensors normalization, real `BatchNorm1d` `.eval()` freezing, real `(B, T, 128)` `SpecAugment`, synthetic 16 kHz WAV QC/VAD/splitting/leakage guards, `jiwer` scoring + Hex replacement simulation, and `nbformat` notebook validation in seconds offline, while Google Colab Pro A100 installs `.[colab]` (`transformers==5.27.0`, `peft`, `accelerate`, `datasets`, `gguf`, `silero-vad`, etc.) cleanly!
