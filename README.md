<img src="assets/icon.svg" width="64" height="64" alt="">

# Voice Train

Personalize [`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (450M FastConformer encoder + Transformer decoder) to your own voice on **Google Colab Pro (A100)** and deploy it locally in **Hex by Anomaly** as a `transcribe.cpp`-compatible GGUF (`F16`, `Q8_0`, or `Q5_K_M`).

## Pipeline Overview

1. **Zero-Shot Baseline & Go/No-Go Gate (`voice_train.audio_qc`, `voice_train.baseline`):** Pre-flight audio QC (clipping, silence, SNR, DC offset, NaN/Inf detection) plus stock baseline evaluation on your real microphone audio. Classifies acoustic/accent misses vs. low-collision OOV/proper-noun errors using a faithful port of Hex's `text_replacements.rs` and gives an explicit `GO_FINETUNE` vs. `TRY_HEX_REPLACEMENTS_FIRST` recommendation.
2. **Raw Audio-to-Dataset Pipeline (`voice_train.dataset_pipeline`):** Acoustic-preserving 16 kHz mono WAV normalization, prosody-preserving Silero VAD slicing (`<= 28 s` single-chunk training limit), stock pre-transcription into a Google Sheets-friendly `review_transcripts.csv`, and atomic session-level train/val/test splitting guarded by multi-layer `SplitLeakageError` assertions (zero shared sessions, files, exact normalized transcripts, or overlapping phrases).
3. **Anti-Forgetting, High-Throughput A100 Fine-Tuning (`voice_train.train_lora`, `voice_train.augment`, `voice_train.replay`):** `bf16` LoRA (`transformers==5.27.0` + `peft`) with SDPA/TF32, length-bucketed batching, `(B, T, 128)` `SpecAugment`, mild waveform speed/gain perturbation, selective freezing (subsampler, lower 8 encoder layers keeping CTC layer 8 aligned, conv modules with pinned `.eval()` `BatchNorm1d`, alignment head, tied embeddings), 15% disjoint general-speech replay mix, unseen-session Val WER checkpoint selection, and resumable Google Drive checkpointing.
4. **Adapter Merge, Normalized GGUF Export & Hex Packaging (`voice_train.export_gguf`):** `merge_and_unload()`, explicit BF16 cast (`alignment_head` FP32 guard), leaked `model.` prefix stripping (enforcing all 913 exact converter keys), `processor_config.json` prompt restoration, `transformers==5.27.0` compatibility shim (verified bit-exact on 14,964/14,964 CTC vocab + 16,384/16,384 label mappings), `transcribe-quantize` (`F16`, `Q8_0`, `Q5_K_M`), SHA-256 `custom-<16hex>` IDs, and step-by-step `HEX_INSTALL_INSTRUCTIONS.md`.
5. **External Pass/Fail Verification Harness (`voice_train.verify`):** Blocking deployment gate requiring improved unseen-session WER & CER over stock, no general-speech WER regression beyond tolerance, `< 0.5`-point GGUF quantization drift vs. PyTorch, and warm end-to-end CLI Real-Time Factor measured locally on your Mac via `hex transcribe`.

## Quickstart

### 1. Run the Local CI Gate (before opening Colab)

```bash
uv sync --extra dev
uv run --extra dev pytest -v
uv run --extra dev ruff check src tests
```

### 2. Run the One-Click Google Colab Pro (A100) Notebook

1. Push this repository to GitHub (or point `REPO_URL` in Cell 0 to your fork).
2. Upload [`notebooks/cohere_transcribe_personalize_colab.ipynb`](notebooks/cohere_transcribe_personalize_colab.ipynb) to Google Colab and select **Runtime → Change runtime type → A100 GPU**.
3. Place 3+ separate real-microphone recording sessions into `/content/drive/MyDrive/voice-train/raw_recordings` (one folder per session).
4. Fill in the Cell 0 `#@param` form controls (`REPO_URL`, `DRIVE_ROOT`, `RAW_AUDIO_DIR`, `LANGUAGE`, `TRANSCRIPT_MODE`) and execute Cells 0–7 in order. Every cell after Cell 0 is resume-safe after a Colab disconnect (re-run Cell 0, then resume from your cell).

### 3. Install & Verify Locally on Your Mac in Hex by Anomaly

Download and unzip `hex_package.zip` from Google Drive (`stage5/hex_package.zip`):

```bash
unzip hex_package.zip && cd hex_package
hex model import "<recommended-gguf-file>.gguf" --name "my-voice-q8"
hex model use custom-<16hex> --language en
# Keep the Hex app running so the daemon stays warm (embedded.rs:138), then benchmark:
voice-train-verify hex-bench \
  --manifest test.jsonl \
  --model-id custom-<16hex> \
  --stock-model-id cohere_transcribe_2_nano \
  --language en \
  --output hex_bench.json
```

> **Note:** `F16` and `Q8_0` work out of the box in Hex. Importing `Q5_K_M` requires turning on **Hex → Settings → Labs → Smaller model files** (macOS Metal).

## Documentation

- [`docs/phase0_gguf_feasibility_report.md`](docs/phase0_gguf_feasibility_report.md) — Source-verified tensor-to-GGUF, converter, quantizer, and Hex compatibility audit.
- [`docs/architecture_contracts.md`](docs/architecture_contracts.md) — Locked module APIs, CLI contracts, and upstream pins.
