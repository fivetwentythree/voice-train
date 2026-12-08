# Phase 0 — GGUF Converter Feasibility Report

- Project: `voice-train` (Cohere Transcribe 2.0 Nano fine-tuning + local GGUF inference)
- Worktree base: `d65902b` on `main`
- Report date: 2026-12-08
- Scope: read-only feasibility research. No training or pipeline code was written.
- All inspected sources were the raw upstream files, read at the revisions named below.

---

## Verdict

**`FEASIBLE_WITH_WORKAROUND`** (GO — zero upstream C++/runtime blockers; requires a small Python export/converter compatibility adapter, fully verified below)

A LoRA fine-tuned, merged `CohereLabs/cohere-transcribe-2.0-nano` checkpoint can be converted to
`transcribe.cpp` GGUF, quantized to F16, Q8_0 or Q5_K_M, imported into Hex by Anomaly, and
benchmarked with `hex transcribe`.

**Go/No-Go answer: GO**, provided the pipeline implements these verified export/build workarounds
(detailed in [§4](#4-blockers-quirks-and-workarounds)):

1. **Cast to BF16 and strip the leaked `model.` prefix on export:** `merged_model.to(torch.bfloat16)`
   casts `alignment_head` out of fp32 (`_keep_in_fp32_modules_strict`), and saving must both reverse
   `conversion_mapping.py` **and** strip the leading `model.` prefix that `core_model_loading.py:1709`
   adds on load (default `save_pretrained(save_original_format=True)` leaves 880/913 backbone keys
   prefixed with `model.`, which aborts `convert-cohere_v2.py`). Emit a single `model.safetensors`
   with the exact 913 required BF16 tensors and no duplicate `proj_out.weight`.
2. **Preserve `prompt_template` and `prompt_slots` in `processor_config.json`:** `transformers==5.27.0`'s
   `processor.save_pretrained()` writes `alignment_tokenizer/`, tokenizer files, and `chat_template.jinja`,
   but drops the legacy `prompt_template` and `prompt_slots` keys that `convert-cohere_v2.py:386`
   reads. Copy/restore both keys from the base checkpoint's `processor_config.json` into the export dir.
3. **Run `convert-cohere_v2.py` through a `transformers==5.27.0` compatibility shim (not `scripts/envs/cohere_v2`):**
   `scripts/envs/cohere_v2/pyproject.toml:31` points to an author-local relative checkout, and
   `convert-cohere_v2.py` references 4 removed module attributes (`SPM_WORD_START`, `TRANSCRIPT_MODES`,
   `CTC_UNKNOWN_PIECE`, `_normalize_ctc_piece`) not present in `transformers==5.27.0`. A 12-line
   runtime shim injecting those 4 symbols into `processing_cohere_asr_v2` reproduces 14,964/14,964
   `stt.cohere_v2.ctc.vocab` pieces and 16,384/16,384 `stt.cohere_v2.ctc.token_to_label` entries
   bit-identically to `handy-computer/cohere-transcribe-2.0-nano-gguf@e964315`.
4. **Build `transcribe-quantize` with `-DTRANSCRIBE_BUILD_TOOLS=ON`:** `CMakeLists.txt:113` defaults
   `TRANSCRIBE_BUILD_TOOLS=OFF`, so explicit CMake configuration with `-DTRANSCRIBE_BUILD_TOOLS=ON`
   and `--target transcribe-quantize` is required (and must be verified on Colab Linux CPU before training).
5. **Quantize before Hex import (`F16`, `Q8_0`, or `Q5_K_M`):** Hex rejects BF16 GGUF files; it
   accepts F32, F16, Q8_0, and (with *Labs › Smaller model files*) Q4_K/Q5_K/Q6_K. `Q5_K_S` does
   not exist in `transcribe.cpp`; `Q5_K_M` is the supported 5-bit K preset.
6. **Pre-training smoke gate:** Before spending A100 training compute, execute a `save → normalize →
   convert → quantize` round-trip smoke check on the pinned Colab environment (`transformers==5.27.0`).

---

## Sources inspected

| Source | Revision inspected | Local path |
| --- | --- | --- |
| `CohereLabs/cohere-transcribe-2.0-nano` (HF) | API revision `5c711e69110b7a9759876fe2e1ad4d831ab7bdc8`; port pin `f99c59783033a47d6258fc658ed64b6e5be9c2de` | `/tmp/voice-train-phase0/hf` |
| `huggingface/transformers` | PyPI `transformers==5.27.0` (uploaded 2026-12-07); verified byte-identical on `cohere_asr_v2` & `conversion_mapping.py` to `main@38519f376522603eb669eec633e5de8ac6b050ba` | `/tmp/voice-train-phase0/transformers` (source snapshot) |
| `handy-computer/transcribe.cpp` | `fcdf11ce393741db1bf7a84c9d3b6d74c6684866` (main, 2026-12-07) | `/tmp/voice-train-phase0/transcribe.cpp` |
| `handy-computer/cohere-transcribe-2.0-nano-gguf` (HF) | `e964315c3683c5c767418452ccce0819f455ac11` | header parsed over HTTP Range |
| `anomalyco/transcribe.cpp` (Hex fork) | `5c01a045f55ba0068b61f1a82a2628aa7bf8919f` | `/tmp/voice-train-phase0/hex-transcribe-cpp` |
| `anomalyco/hex` | `0bc0d8db1405de272ee18320728a89ab95e9ddcc` (branch `dev`) | `/tmp/voice-train-phase0/hex` |
| `huggingface/peft` | `3e1a11d18af6784fa3fbf27654c66c0a2ca85c6c` (main, 2026-12-08) | `/tmp/voice-train-phase0/peft` (source snapshot) |

Safetensors and GGUF tensor tables were read from HTTP Range requests (first 8 bytes + JSON
header for safetensors; GGUF header for the published GGUFs), never by downloading the weights.

---

## 1. `CohereLabs/cohere-transcribe-2.0-nano` and `CohereAsrV2ForConditionalGeneration`

### 1.1 HF repository state

`https://huggingface.co/api/models/CohereLabs/cohere-transcribe-2.0-nano` reports:

- `gated: false`, `private: false` → **public, no token or license acceptance needed**.
- `sha: 5c711e69110b7a9759876fe2e1ad4d831ab7bdc8`, `lastModified: 2026-12-07T14:20:40Z`.
- `library_name: transformers`, `pipeline_tag: automatic-speech-recognition`, license Apache-2.0.

Files present (API `siblings`): `config.json`, `generation_config.json`,
`processor_config.json`, `special_tokens_map.json`, `tokenizer.json`,
`tokenizer_config.json`, `chat_template.jinja`, `README.md`, one `model.safetensors`,
`fp8_scales.safetensors`, an `alignment_tokenizer/`, test audio and assets.

Notable: there is **no `model.safetensors.index.json`** (single-file checkpoint) and **no
`preprocessor_config.json`** (the feature-extractor settings are nested under
`processor_config.json → feature_extractor`).

`model.safetensors` is 912,147,414 bytes; its HTTP `x-linked-etag` is
`4b59b6cec716eb988ac7e2e519293d42c5ddd6c615f58914849508f6d2bedc14`, matching the sha256 prefix
recorded by the `transcribe.cpp` port (`4b59b6ce…`, `docs/porting/families/cohere_v2.md`).

### 1.2 Config, processor, tokenizer, generation

From `config.json` (repo revision above):

- `architectures: ["CohereAsrV2ForConditionalGeneration"]`, `model_type: cohere_asr_v2`,
  `dtype: bfloat16`, `is_encoder_decoder: true`, `tie_word_embeddings: true`,
  `vocab_size: 16384`, `pad/bos/eos: 2/4/3`, `decoder_start_token_id: 13764`.
- Encoder (`encoder_config`): `hidden_size 768`, `num_hidden_layers 24`,
  `num_attention_heads 8` (head dim 96), `intermediate_size 2304`, `conv_kernel_size 9`,
  `subsampling_factor 8`, `subsampling_conv_channels 256`, `subsampling_conv_kernel_size 3`,
  `subsampling_conv_stride 2`, `num_mel_bins 128`, `qk_norm true`, `attention_bias false`,
  `attention_output_bias true`, `mlp_bias true`, `convolution_bias true`,
  `feed_forward_residual_scale 0.5`, `rms_norm_eps 2.44140625e-10`, RoPE theta 10000.
- Decoder (`decoder_config`): `hidden_size 1024`, `num_hidden_layers 4`,
  `num_attention_heads 8`, `num_key_value_heads 4`, `head_dim 128`,
  `intermediate_size 3072`, `attention_bias false`, `mlp_bias false`,
  `max_position_embeddings 4096`.
- Alignment head (`alignment_head_config`): `word_timestamp_layer 8`,
  `word_boundary_layer 18`, `vocab_size 14965`, `hidden_size 256`, `kernel_size 5`,
  `word_boundary_dilations [1,2,4,8]`.

From `processor_config.json`:

- `feature_extractor`: `CohereAsrFeatureExtractor`, `feature_size 128`, `sampling_rate 16000`,
  `n_fft 512`, `win_length 400`, `hop_length 160`, `preemphasis 0.97`, `dither 1e-05`,
  `max_audio_clip_s 35`, `overlap_chunk_second 5`, `return_attention_mask true`.
- `prompt_template`: `["▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>",
  "<|{transcript_mode}|>", "<|{language}|>"]`.
- `prompt_slots`: 14 language values (`ar de el en es fr it ja ko nl pl pt vi zh`), auto =
  `unklang`; transcript modes `verbatim`, `clean` (default `verbatim`).

`tokenizer_config.json`: BPE backend, `bos_token <|startoftranscript|>`, `eos_token
<|endoftext|>`, `pad <pad>`, plus a large `extra_special_tokens` list (language, style, PNC,
ITN, timestamp, speaker, emotion and split tokens). `special_tokens_map.json` agrees:
`bos_token <|startoftranscript|>`, `eos_token <|endoftext|>`, `unk_token <unk>`,
`pad_token <pad>`, and 251 `additional_special_tokens`.

`generation_config.json`: `decoder_start_token_id 13764`, `eos 3`, `pad 2`, `max_length 512`,
`transformers_version 5.4.0`.

### 1.3 Safetensors inventory (exact)

Read from the safetensors JSON header (`header length 109568`, metadata
`{"residual_stream_scale": "64"}`):

- **939 tensors**: 915 `BF16` + 24 `I64`.
- **456,018,847 elements** total. Excluding the 24 scalar `I64`
  `encoder.layers.N.conv.batch_norm.num_batches_tracked` counters leaves **456,018,823** float
  tensor elements (matching the `transcribe.cpp` catalog count), which comprise **455,948,663**
  parameter elements plus **70,160** non-trainable float buffer elements (36,864 `BatchNorm1d`
  `running_mean`/`running_var` elements + 33,296 `preprocessor.featurizer.{fb,window}` elements).

Module breakdown:

| Prefix | Tensors | Params |
| --- | ---: | ---: |
| `encoder.layers.*` (24 blocks) | 816 | 354,562,584 |
| `encoder.pre_encode.*` (8× subsampling) | 12 | 3,285,760 |
| `encoder.final_norm` | 1 | 768 |
| `transf_decoder._decoder.layers.*` + embed/bridge/final norm | 75 | 84,687,872 |
| `aux_ctc.heads.8.*` (CTC head) | 2 | 11,508,085 |
| `aux_ctc.boundary_head.*` (word boundary head) | 31 | 1,940,482 |
| `preprocessor.featurizer.{fb,window}` | 2 | 33,296 |

Per encoder block (identical key set in all 24 blocks): `feed_forward{1,2}.{gate,up,down}_proj.
{weight,bias}`, `self_attn.linear_{q,k,v}.weight`, `self_attn.linear_out.{weight,bias}`,
`self_attn.{q,k}_norm.weight` (96), `conv.pointwise_conv{1,2}.{weight,bias}`,
`conv.depthwise_conv.{weight,bias}`, `conv.batch_norm.{weight,bias,running_mean,running_var,
num_batches_tracked}`, and `norm_{feed_forward1,self_att,conv,feed_forward2}.weight`.

The decoder has no separate LM head: `tie_word_embeddings` is true and
`transf_decoder._decoder.embedding.token_embedding.weight` `[16384, 1024]` is the tied output
matrix. There is no `proj_out` tensor in the file.

### 1.4 Module tree of `CohereAsrV2ForConditionalGeneration`

`CohereAsrV2ForConditionalGeneration` is defined at
`src/transformers/models/cohere_asr_v2/modeling_cohere_asr_v2.py:1316`
(`huggingface/transformers@38519f37`).

```
CohereAsrV2ForConditionalGeneration
├── model: CohereAsrV2Model                                   (line 1026)
│   ├── encoder: CohereAsrV2Encoder                            (line 559)
│   │   ├── subsampler: CohereAsrV2EncoderSubsamplingConv2D    (line 254)
│   │   │   ├── layers.0: Conv2d        (1→256, k3 s2 p1)
│   │   │   ├── layers.{2,5}: Conv2d    (256→256, k3 s2 p1, groups=256) depthwise
│   │   │   ├── layers.{3,6}: Conv2d    (256→256, k1) pointwise
│   │   │   └── linear: Linear(4096 → 768)
│   │   ├── rotary_emb: CohereAsrV2EncoderRotaryEmbedding      (line 506)
│   │   ├── layers.{0..23}: CohereAsrV2EncoderBlock            (line 398)
│   │   │   ├── feed_forward1: CohereAsrV2EncoderFeedForward   (line 102)
│   │   │   │   └── gate_proj / up_proj / down_proj (Linear, biased)
│   │   │   ├── self_attn: CohereAsrV2EncoderAttention         (line 189)
│   │   │   │   └── q_proj / k_proj / v_proj / o_proj (Linear)
│   │   │   │       q_norm / k_norm (RMSNorm, head_dim 96)
│   │   │   ├── conv: CohereAsrV2EncoderConvolutionModule      (line 326)
│   │   │   │   ├── pointwise_conv1: Conv1d(k1)
│   │   │   │   ├── depthwise_conv: Conv1d(k9, groups=768)
│   │   │   │   ├── norm: BatchNorm1d
│   │   │   │   └── pointwise_conv2: Conv1d(k1)
│   │   │   ├── feed_forward2: CohereAsrV2EncoderFeedForward
│   │   │   └── norm_feed_forward1 / norm_self_att / norm_conv / norm_feed_forward2
│   │   └── out_norm: CohereAsrV2RMSNorm
│   ├── decoder: CohereAsrV2Decoder                            (line 908)
│   │   ├── embed_tokens: Embedding(16384, 1024)
│   │   ├── rotary_emb: CohereAsrV2RotaryEmbedding              (line 859)
│   │   ├── layers.{0..3}: CohereAsrV2DecoderLayer             (line 804)
│   │   │   ├── self_attn: CohereAsrV2Attention               (line 644)
│   │   │   │   └── q/k/v/o_proj, q_norm/k_norm (head_dim 128)
│   │   │   ├── encoder_attn: CohereAsrV2CrossAttention        (line 722)
│   │   │   │   └── q/k/v/o_proj, q_norm/k_norm
│   │   │   ├── mlp: CohereAsrV2DecoderMLP                    (line 627)
│   │   │   │   └── gate_proj / up_proj / down_proj (unbiased)
│   │   │   └── input_layernorm / post_attention_layernorm / final_layernorm
│   │   └── norm: CohereAsrV2RMSNorm
│   └── multi_modal_projector: CohereAsrV2MultiModalProjector  (line 1008)
│       └── linear: Linear(768 → 1024, no bias)
├── proj_out: Linear(1024 → 16384, no bias)   ← tied to model.decoder.embed_tokens
└── alignment_head: CohereAsrV2AlignmentHead                  (line 1248)
    ├── word_timestamp_head["8"]: CohereAsrV2EncoderCTCHead   (line 1101)
    ├── projector: CohereAsrV2AlignmentHeadProjector          (line 1194)
    │   ├── encoder_projection: Linear(768 → 256)
    │   ├── subframe_embeddings: Parameter[8, 256]
    │   └── mel_projection: Conv1d(128 → 256, k5, p2)
    └── word_boundary_head: CohereAsrV2WordBoundaryHead       (line 1227)
        ├── blocks.{0..3}: CohereAsrV2WordBoundaryHeadBlock   (line 1168)
        │   └── norm (MaskedGroupNorm), conv (Conv1d k5, dilated), pointwise_conv (k1)
        └── classifier: Conv1d(256 → 2, k1)
```

`_no_split_modules = ["CohereAsrV2EncoderBlock", "CohereAsrV2DecoderLayer"]` (line 456).

### 1.5 Reference implementation and version

- The model is **in-tree in `transformers`**, not remote code: the HF repo has no
  `modeling_*.py` and does not need `trust_remote_code`.
- Exact source: PyPI release **`transformers==5.27.0`** (uploaded 2026-12-07, wheel verified
  byte-identical on `src/transformers/models/cohere_asr_v2/*` and `src/transformers/conversion_mapping.py`
  to `huggingface/transformers@38519f376522603eb669eec633e5de8ac6b050ba`):
  `modeling_cohere_asr_v2.py` (1523 lines), `configuration_cohere_asr_v2.py`,
  `processing_cohere_asr_v2.py`, plus `src/transformers/conversion_mapping.py`.
- Minimum version: pin **`transformers==5.27.0`** (Python 3.11+). The HF model card's *"will be in
  its next release"* wording (`README.md:136-140`) is stale now that `5.27.0` is published on PyPI
  (`generation_config.json` was stamped with `5.4.0` during pre-release).
- The released checkpoint's key names are NeMo-style. `transformers` loads them through
  `conversion_mapping.py` (`cohere_asr_v2`, lines 2013-2050) combined with automatic base-model
  prefix insertion (`core_model_loading.py:1709`, adding `model.`). Every rule in
  `conversion_mapping.py` is a pure `WeightRenaming` (no chunking or transpose), **but** the
  reverse save path (`core_model_loading.py:2024`, invoked by `save_pretrained(save_original_format=True)`
  at `modeling_utils.py:3543`) does **not** strip the automatically added `model.` prefix (see §2.6).

### 1.6 PEFT/LoRA targets and `merge_and_unload()`

All backbone projections are plain `nn.Linear` (no fused QKV, no `Conv1d` except the conv
module and the alignment head). The encoder self-attention is effectively full MHA
(`CohereAsrV2EncoderConfig.__post_init__` sets `num_key_value_heads = num_attention_heads`),
while the decoder self-attention is GQA (8 query / 4 KV heads) and decoder cross-attention is
full MHA.

Recommended `target_modules` (exact HF suffixes; PEFT matches on the module-name suffix):

- Encoder attention: `self_attn.q_proj`, `self_attn.k_proj`, `self_attn.v_proj`,
  `self_attn.o_proj`
- Encoder FFN: `feed_forward1.{gate_proj,up_proj,down_proj}`,
  `feed_forward2.{gate_proj,up_proj,down_proj}`
- Encoder conv (optional; PEFT has a `Conv1d` LoRA layer,
  `peft@3e1a11d1 src/peft/tuners/lora/layer.py:1995`): `conv.pointwise_conv1`,
  `conv.pointwise_conv2`
- Decoder: `self_attn.{q,k,v,o}_proj`, `encoder_attn.{q,k,v,o}_proj`,
  `mlp.{gate,up,down}_proj`
- Optional bridge: `multi_modal_projector.linear`
- Optional heads: `alignment_head.word_timestamp_head.*`, `alignment_head.projector.*`,
  `alignment_head.word_boundary_head.*` (see the fp32 caveat in §1.7)

`merge_and_unload()` behaviour (`peft@3e1a11d1`,
`src/peft/tuners/tuners_utils.py:784-821`; merge math `src/peft/tuners/lora/layer.py:1054-1095`):
it merges `ΔW = B·A·scaling` into the base layer's weight and returns the plain base model
("The returned model has the same architecture as the original base model"). For standard
LoRA on `Linear`/`Conv1d` this restores the original module types and therefore the original
state-dict keys and shapes, with no `lora_A`/`lora_B` keys. Caveats:

- `modules_to_save`, `bias="lora_only"`, `use_dora` or `lora_bias=True` can leave extra
  parameters; do not use them for this pipeline.
- If LoRA targets the tied `proj_out`/`embed_tokens`, verify the tie after merging.
- Merge in the base dtype (BF16) and re-check finite weights; the merged weights are not
  bit-identical to a full fine-tune because of rounding, but they are key-for-key identical.

### 1.7 Attention implementations and BF16

`CohereAsrV2PreTrainedModel` declares (modeling lines 455-463):

- `_supports_sdpa = True`
- `_supports_flash_attn = True`
- `_supports_flex_attn = True`
- `_supports_attention_backend = True`
- `supports_gradient_checkpointing = True`

Every attention module dispatches through
`ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)`
(encoder lines 235-237, decoder 700-702, cross 785-787), so `eager`, `sdpa`,
`flash_attention_2` and `flex_attention` are all wired in. The checkpoint is BF16
(`config.json` `"dtype": "bfloat16"`), and A100 (SM80) supports BF16 natively.

Important training/saving caveat: `CohereAsrV2ForConditionalGeneration` declares
`_keep_in_fp32_modules_strict = ["alignment_head"]` (line 1318). In `transformers==5.27.0`
(`modeling_utils.py:3864-3866`) this forces the alignment head to **fp32** whenever the model is
loaded in fp16 *or* bf16. A `save_pretrained()` immediately after such a load will therefore write
fp32 alignment-head tensors, and the GGUF converter rejects anything that is not bf16
(`scripts/convert-cohere_v2.py:850`). Because `modeling_utils.py:3792` delegates ordinary `.to()`
directly to PyTorch `nn.Module.to()`, calling `merged_model.to(torch.bfloat16)` immediately before
export **does** cast `alignment_head` to BF16; the export script must also assert that all 913
consumed tensors in `model.safetensors` have dtype `BF16`.

### 1.8 SpecAugment, feature tensor layout, and freezing

There is **no built-in SpecAugment** in `CohereAsrV2ForConditionalGeneration`,
`CohereAsrV2Model`, the encoder or the processor at `transformers==5.27.0` (`38519f37`). Encoder
masking is limited to padding masks: the subsampler zeroes padded mel frames (`modeling:301-324`),
and the encoder builds `conv_mask`/bidirectional attention masks (`modeling:582-625`).

- **Exact feature tensor layout:** `CohereAsrFeatureExtractor` explicitly permutes features to
  **`input_features` shape `(B, T, 128)`** with `attention_mask` shape `(B, T)`
  (`src/transformers/models/cohere_asr/feature_extraction_cohere_asr.py:193`). Therefore any
  SpecAugment applied in the training loop MUST mask **time on axis 1** and **frequency on axis 2**
  (and respect `attention_mask` / valid lengths).

Freezing recommendations for parameter-efficient fine-tuning:

- Frontend/subsampling: `model.encoder.subsampler` (all convs + `linear`) — the mel frontend
  itself is frozen by nature.
- Convolution modules & BatchNorm: `model.encoder.layers.N.conv` (including its `BatchNorm1d`).
  **Critical PyTorch detail:** setting `requires_grad = False` alone does **not** freeze
  `BatchNorm1d` `running_mean`/`running_var` updates during `model.train()`. Frozen `BatchNorm1d`
  modules must explicitly be forced into `.eval()` mode at the start of every training epoch/step
  (or via an overridden `train()` hook).
- Lower encoder layers: `model.encoder.layers[:K]` (K is a configurable Phase 1 hyperparameter).
- Output heads not being trained: `alignment_head`, and `proj_out` (mind the tie to `embed_tokens`).
- Decoder: freeze selectively or adapt LoRA projections (`self_attn`, `encoder_attn`, `mlp`) while
  monitoring general-speech replay WER.

### 1.9 Forward/generate signatures, processor inputs, prompt and labels

`forward` (`modeling:1341-1402`):

```python
forward(
    input_features=None, attention_mask=None, decoder_input_ids=None,
    decoder_attention_mask=None, encoder_outputs=None, cache=None,
    decoder_inputs_embeds=None, decoder_position_ids=None,
    use_cache=None, labels=None, **kwargs,
) -> Seq2SeqLMOutput
```

**Critical training contract (pass BOTH `decoder_input_ids` and `labels`):**

- `processor(audio=..., text=..., output_labels=True)` (`processing_cohere_asr_v2.py:253-258`)
  already shifts the full prompt+transcript sequence once (`decoder_input_ids = input_ids[:, :-1]`,
  `labels = input_ids[:, 1:]`) and masks all special prompt/padding tokens except EOS to `-100`:

  ```python
  special = torch.isin(labels, torch.tensor(self.tokenizer.all_special_ids))
  labels[special & (labels != self.tokenizer.eos_token_id)] = -100
  ```

- When **both** `decoder_input_ids` and `labels` are passed into `model.forward(...)`, the model
  performs no input shift and computes cross-entropy with `shift_labels=labels` (no double-shift,
  `modeling:1383`).
- **Never pass masked `labels` without `decoder_input_ids`:** if `decoder_input_ids is None`,
  `forward()` calls `shift_tokens_right(labels, pad_token_id=2, decoder_start_token_id=13764)`
  (`modeling:1295-1313`), which replaces every `-100` prompt position with `pad_token_id`, destroying
  the language/style prompt conditioning!
- **Single-chunk training constraint:** `processor(..., output_labels=True)` raises `ValueError`
  if any training audio exceeds `max_audio_clip_s` (35 s) and splits into multiple chunks
  (`processing:247-252`). Our dataset VAD slicer MUST cap training utterances safely below 35 s
  (e.g., `<= 28.0 s`).

`generate` (`modeling:1463-1522`) takes `input_features`, `attention_mask` and `**kwargs`; it
requires an explicit decoder prompt. `return_alignment_logits=True` or
`return_word_timestamp_logits=True` additionally returns the CTC/boundary head logits from the
same encoder pass; that path requires greedy/sampled decoding with one sequence per input.

Processor inference path: `CohereAsrV2Processor.apply_transcription_request(audio, language,
transcript_mode="verbatim", tokenize=True, **kwargs)` (`processing:339-389`) returns
`input_features`, `attention_mask`, `audio_chunk_index` and `decoder_input_ids`.

Prompt (verified by the `transcribe.cpp` converter and by the processor's own rendering):
`▁ <|startofcontext|> <|startoftranscript|> <|pnc|> <|verbatim|clean|> <|lang|>` =
`[13764, 7, 4, 5, 221|222, <lang>]`; `language=None` uses `<|unklang|>` = 21. English is 62.
There is no ITN slot in the prompt; `<|itn|>`/`<|noitn|>` exist in the vocabulary but are not
used by the processor.

### 1.10 Existing pre-converted GGUFs

Yes, official `transcribe.cpp` conversions exist:

- `handy-computer/cohere-transcribe-2.0-nano-gguf` at `e964315c…` contains BF16, F16, Q8_0,
  Q6_K, Q5_K_M and Q4_K_M GGUFs (sizes 942 MB / 942 MB / 528 MB / 421 MB / 386 MB / 335 MB).
- Hex by Anomaly ships the Q8_0 file as a built-in model (`anomalyco/hex@0bc0d8d`,
  `src/transcription/artifacts.rs:160-176`, sha256 `2afb16bc…`, 527,797,280 bytes), which matches
  the HF LFS object id exactly.
- The model card also lists third-party GGUF builds (`cstr/cohere-transcribe-2.0-nano-GGUF`),
  but those are not the `transcribe.cpp` layout and were not verified here.

---

## 2. `transcribe.cpp` converter, quantizer and C++ GGUF runtime

### 2.1 Upstream, support status

- Repo: `https://github.com/handy-computer/transcribe.cpp`
- Commit inspected: `fcdf11ce393741db1bf7a84c9d3b6d74c6684866` (2026-12-07), whose message is
  *"Add Cohere Transcribe 2 (cohere_v2), release 0.6.0 (#318)"*.
- `cohere_v2` is fully supported: `src/arch/cohere_v2/` contains the encoder, decoder,
  alignment, long-form, text, model and weights code; the architecture is registered in
  `src/transcribe-arch.cpp:118-135`.
- The variant catalog entry `catalog/cohere-transcribe-2.0-nano.json` names upstream
  `CohereLabs/cohere-transcribe-2.0-nano` at `f99c597` and publishes the GGUFs under
  `handy-computer/cohere-transcribe-2.0-nano-gguf`.

### 2.2 Converter mapping (exact)

`scripts/convert-cohere_v2.py` (944 lines):

- `tensor_map()` at line 468 builds `(source name, GGUF name, transform, expected source shape)`
  for all tensors.
- `SKIP_SUFFIXES = (".num_batches_tracked",)` and
  `SKIP_EXACT = {"preprocessor.featurizer.fb", "preprocessor.featurizer.window"}` (lines 564-565).
- Completeness is enforced at conversion time: missing source tensors raise (line 783) and any
  unconsumed safetensors tensor outside the skip list raises (lines 784-787).
- Every source tensor must be BF16 (line 850) and must match the expected shape (line 852).
- The output is read back and every tensor is checked bit-exact (`verify`, line 883-914).

I extracted `tensor_map()` from the file with `ast` and ran it against the real
`config.json` header values, then compared with the safetensors header:

| Check | Result |
| --- | --- |
| `tensor_map()` entries | 913 (913 unique sources, 913 unique GGUF names) |
| Safetensors float tensors consumed | 913 |
| Safetensors tensors unmapped (outside skip list) | **0** |
| Mapped sources missing from safetensors | **0** |
| Shape mismatches against the safetensors header | **0** |
| Skipped tensors | 24 × `num_batches_tracked`, `preprocessor.featurizer.fb`, `preprocessor.featurizer.window` |
| Converter tensors + 2 frontend buffers | 915 = the published GGUF's tensor count |

The only transforms are **54** `squeeze_k1` operations on kernel-1 Conv1d weights (drop the
trailing kernel axis), applied to the 48 encoder `conv.pointwise_conv{1,2}.weight` tensors,
`ts.ctc.weight`, `ts.boundary.classifier.weight`, and the 4
`aux_ctc.boundary_head.blocks.{0..3}.pw.weight` → `ts.boundary.blocks.{0..3}.pw.weight` tensors.
No transpose, split or concatenation is applied. GGUF dims are
the reverse of torch shapes (ggml `ne` order); I verified all 913 mapped tensors' GGUF dims
against the expected torch shapes and found **0 mismatches**.

### 2.3 C++ loader verification

`src/arch/cohere_v2/weights.cpp:445-589` (`build_weights`) looks up every tensor the converter
writes, and `src/arch/cohere_v2/model.cpp:401-435` additionally loads
`frontend.mel_filterbank` and `frontend.window`. The loader has no optional tensor slots: all
915 tensors of a converted file are required. Tensor-name and `ne`-shape expectations in
`build_weights` match the converter output (e.g. `enc.pre_encode.out.weight` at
`weights.cpp:483` expects `[C*freq, d] = [4096, 768]`).

### 2.4 Quantizer and supported types

`tools/transcribe-quantize/` (`main.cpp`, `policy.cpp`):

- CLI: `transcribe-quantize INPUT.gguf OUTPUT.gguf --quant PRESET` (`-q` also accepted;
  `docs/tools/quantization.md:20-30`, `tools/transcribe-quantize/main.cpp`).
- **Build prerequisite (`CMakeLists.txt:113`):** `TRANSCRIBE_BUILD_TOOLS` defaults to `OFF`.
  Configure with `-DTRANSCRIBE_BUILD_TOOLS=ON` and build `--target transcribe-quantize`. Source
  supports a Linux CPU build, though a live Colab Linux compile must still be executed as part of
  our pre-training smoke gate.
- Implemented presets (`policy.cpp:294-333`): `F16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`,
  `Q8_0`, `Q6_K`, `Q5_K_M`, `Q4_K_M`.
- **`Q5_K_M` exists. `Q5_K_S` does not exist** (the docs' roadmap at
  `docs/tools/quantization.md:219` lists only planned Q3_K_S/IQ2_XXS/IQ4_XS). "Q5_K" is a
  tensor type inside `Q5_K_M`, not a preset name.
- Tensors kept unquantized are the policy's `Norm`, `Conv`, `ConvPw` and head buckets: norms,
  biases, BatchNorm stats, frontend buffers and timestamp heads stay F32; conv kernels are
  F32/F16 (`policy.cpp:340-452`). For `cohere_v2`, the FFN `down_proj` gets one extra step
  (`is_bumped_ffn_down`, `policy.cpp:359-370`).

Parsed from the published **Q5_K_M** GGUF header: 915 tensors = 580 F32 + 250 Q5_K +
53 Q6_K + 32 Q8_0, `general.file_type = 17` (MOSTLY_Q5_K_M). The 32 Q8_0 tensors are the
encoder attention output projections and decoder self/cross attention output projections; the
53 Q6_K tensors are the FFN down projections plus the tied token embedding; the Q5_K tensors
are the remaining matmul weights. Parsed **Q8_0**: 580 F32 + 335 Q8_0, `file_type 7`.
Parsed **F16**: 580 F32 + 335 F16, `file_type 1`.

### 2.5 Published GGUF header metadata

The F16 GGUF (`handy-computer/cohere-transcribe-2.0-nano-gguf@e964315c…`) is GGUF v3 with
130 metadata KVs and 915 tensors (header 1,252,823 bytes). Key entries:

- `general.architecture = "cohere_v2"`, `general.name = "Cohere Transcribe 2.0 nano"`,
  `general.size_label = "456M"`, `general.file_type = 1`, `general.languages` = the 14 codes.
- `stt.variant = "cohere-transcribe-2.0-nano"`, `stt.capability.*` (timestamps/word timestamps
  true; translate/streaming/diarization false; lang_detect true).
- `stt.frontend.*` (mel, 16 kHz, 128 mels, n_fft 512, win 400, hop 160, hann, per-feature
  normalization, dither 0.0, pre-emphasis 0.97).
- `stt.cohere_v2.encoder.*` (24 layers, 768 d_model, 8 heads, head_dim 96, d_ff 2304,
  swiglu_silu, rms_norm eps, rope neox, conv kernel 9, subsampling 8/256/k3/s2).
- `stt.cohere_v2.decoder.*` (4 layers, 1024 d_model, 8 heads / 4 KV, head_dim 128, d_ff 3072,
  tied head, vocab 16384).
- `stt.cohere_v2.prompt.*` (template, prefix `[13764, 7, 4, 5]`, language ids, auto 21,
  styles `[221, 222]`), `stt.cohere_v2.ts.*`, `stt.cohere_v2.ctc.*`,
  `stt.cohere_v2.frontend.*`, tokenizer arrays.

This is exactly the metadata schema that the Hex fork's `cohere_v2` runtime reads.

### 2.6 Converting a merged fine-tuned checkpoint (exact requirements & verified workarounds)

A merged `CohereAsrV2ForConditionalGeneration` checkpoint has identical tensor shapes and semantics
to upstream, **but naive `model.save_pretrained()` + `processor.save_pretrained()` + unmodified
`scripts/convert-cohere_v2.py` fails in four distinct ways** verified directly in source:

1. **CRITICAL — `save_pretrained()` leaves a leading `model.` prefix on 880/913 keys:**
   `modeling_utils.py:3332` defaults `save_original_format=True` and invokes `conversion_mapping.py`
   reversal at line 3543, **but** `core_model_loading.py:1709` automatically prepends `model.` to
   backbone keys during loading and reversal at `core_model_loading.py:2024` does not strip it.
   Replaying all 26 `cohere_asr_v2` renaming rules produces e.g. `model.encoder.pre_encode.conv.0.weight`
   and `model.transf_decoder._decoder.layers.0.self_attention.q_proj.weight` (880/913 keys wrong),
   while `save_original_format=False` writes HF names (`model.encoder.subsampler.*`), so both fail
   `convert-cohere_v2.py:781`.
   - **Verified fix:** Reverse the 26 rules (or post-process `save_original_format=True` output) and
     strip the leading `"model."` prefix from backbone keys (leaving `aux_ctc.*` untouched), omit
     any duplicate `proj_out.weight` (tied to `transf_decoder._decoder.embedding.token_embedding.weight`),
     and assert exact match against all 913 required converter keys (the 24 `num_batches_tracked`
     buffers may remain since `SKIP_SUFFIXES` skips them). This restores **913/913 required keys,
     0 extras outside allowed skips, and 0 shape mismatches**.
2. **CRITICAL — `convert-cohere_v2.py` raises `AttributeError` on `transformers==5.27.0`:**
   `convert-cohere_v2.py` was authored against a pre-release fork (`scripts/envs/cohere_v2/pyproject.toml:31`
   points to author-local `../../../../transformers-cohere-asr-v2/transformers-cohere-asr-v2`) and
   references 4 attributes on `transformers.models.cohere_asr_v2.processing_cohere_asr_v2` (`P`)
   that were removed before `transformers==5.27.0` (`38519f37`):
   - `P.SPM_WORD_START` (`convert-cohere_v2.py:395`) → `"\u2581"`
   - `P.TRANSCRIPT_MODES` (`convert-cohere_v2.py:403`) → `("verbatim", "clean")`
   - `P.CTC_UNKNOWN_PIECE` (`convert-cohere_v2.py:281,426`) → `"<unk>"`
   - `P._normalize_ctc_piece(piece)` (`convert-cohere_v2.py:285,426`) → keeps `<0x..>` byte tokens
     verbatim; preserves leading `▁`; applies `unicodedata.normalize("NFKC", body).casefold()`;
     strips characters in Unicode categories `C`/`P`/`S` except `"."`; returns `""` if empty.
   - **Verified fix:** Run `convert-cohere_v2.py` through a lightweight Python wrapper in our
     `transformers==5.27.0` environment (never `uv run --project scripts/envs/cohere_v2`) that
     injects these 4 symbols onto `processing_cohere_asr_v2` before calling the converter. Tested
     directly against `CohereLabs/cohere-transcribe-2.0-nano/tokenizer.json`,
     `alignment_tokenizer/tokenizer.json`, and the published `handy-computer/cohere-transcribe-2.0-nano-gguf@e964315`
     header: reproduces **14,964/14,964** `stt.cohere_v2.ctc.vocab` pieces (exact order),
     **16,384/16,384** `stt.cohere_v2.ctc.token_to_label` entries, and **0** `alignment_tokenizer`
     mismatches.
3. **MAJOR — `processor.save_pretrained()` drops `prompt_template` and `prompt_slots`:**
   `convert-cohere_v2.py:386-406` reads `processor_config.json["prompt_template"]` and
   `["prompt_slots"]`. Because `CohereAsrV2Processor.__init__` in `transformers==5.27.0` accepts
   neither argument and `ProcessorMixin.to_dict()` (`processing_utils.py:1177`) serializes only
   constructor attributes, `processor.save_pretrained()` saves `alignment_tokenizer/`,
   `chat_template.jinja`, and tokenizer files, **but strips `prompt_template` and `prompt_slots`**,
   causing `KeyError` during conversion.
   - **Verified fix:** After `processor.save_pretrained(export_dir)`, merge the preserved
     `prompt_template` and `prompt_slots` objects from the base `CohereLabs/cohere-transcribe-2.0-nano`
     `processor_config.json` back into `export_dir/processor_config.json`.
4. **BF16-only source (`convert-cohere_v2.py:850`):** A merged model loaded in BF16 keeps
   `alignment_head` in FP32 due to `_keep_in_fp32_modules_strict`. Call
   `merged_model.to(torch.bfloat16)` immediately before export (confirmed to cast `alignment_head`
   via `modeling_utils.py:3792`) and assert all 913 required tensors are `torch.bfloat16`.
5. **Single-file `model.safetensors` & safetensors metadata:** The converter opens
   `model_dir / "model.safetensors"` directly (line 778; keep `max_shard_size="50GB"` or write a
   single safetensors file). Ordinary saving replaces safetensors `__metadata__` with `format="pt"`
   (`modeling_utils.py:3434`), dropping `residual_stream_scale`; verified that `convert-cohere_v2.py`
   never reads safetensors `__metadata__`, so this is harmless.
6. **Exact key set & CLI args:** Any extra key (adapter artifacts, `modules_to_save`, `proj_out.weight`)
   aborts conversion (lines 784-787). Use `merge_and_unload()`, pass `--repo-id` / `--variant` and
   optional second positional `OUTPUT.gguf` path (`convert-cohere_v2.py:917-944`). `general.languages`
   is always emitted as the 14 `CARD_LANGUAGES` (harmless for Hex); `fp8_scales.safetensors` is ignored.

---

## 3. Hex by Anomaly: custom GGUF loader, CLI, word replacements

### 3.1 Repository and pinned engine

- Repo: `https://github.com/anomalyco/hex`, branch `dev`, commit
  `0bc0d8db1405de272ee18320728a89ab95e9ddcc` (inspected 2026-12-08).
- `Cargo.toml:46-58` pins `anomalyco/transcribe.cpp` at
  `5c01a045f55ba0068b61f1a82a2628aa7bf8919f`, described as *"transcribe.cpp 0.6.0 (branch
  hex/0.6.0-cohere-v2) plus four Hex patches"* (Vulkan shader subset, Metal residency
  heartbeat, Fluid Speech Pro pre-Conformer block, Parakeet vocabulary/RNN-T changes).
  `THIRD_PARTY_NOTICES.md:397-400` records the same pin.
- I checked out the fork commit (`5c01a045f55ba0068b61f1a82a2628aa7bf8919f`, 2026-12-07):
  `src/arch/cohere_v2/` is **byte-identical** to upstream `transcribe.cpp@fcdf11c`
  (`diff -rq` empty), as is `scripts/convert-cohere_v2.py`, and its catalog contains
  `cohere-transcribe-2.0-nano.json`. So the GGUF contract in §2 applies unchanged to Hex.

### 3.2 How Hex loads local/custom GGUF models

- Model files live under `<data dir>/hex/models` (`src/app_paths.rs:31-58`); on macOS
  `dirs::data_dir()` is `~/Library/Application Support`, so imports are stored at
  `~/Library/Application Support/hex/models/custom/<16 hex>.gguf`
  (`custom_models.rs:232`, `:350`).
- There is no hardcoded model allowlist for imports, only an architecture allowlist
  (`src/transcription/custom_models.rs:39-49`):
  `parakeet`, `whisper`, `qwen3_asr`, `cohere_asr`, **`cohere_v2`**, `sensevoice`, `gigaam`.
  `cohere_v2` is listed as "Cohere Transcribe 2".
- Import validation (`custom_models.rs:608-682`) reads only the GGUF header and requires:
  a known `general.architecture`; a non-empty `stt.variant`; at least one tensor; tensor types
  the build can run; and a non-empty `general.languages` whose names Hex knows. It does not
  check `general.name`, parameter count, or a publisher checksum.
- Supported tensor types (`gguf_header.rs:40-50`): F32, F16, Q8_0 always; Q4_K, Q5_K, Q6_K
  when `tensor_types()` allows K quants (`custom_models.rs:583-588`). BF16 is **not**
  supported. K quants require *Labs › Smaller model files* (on macOS the Metal kernels cover
  them; on Linux/Windows K quants additionally require CPU execution).
- The import ID is `custom-` + the first 16 hex digits of the file's SHA-256
  (`custom_models.rs:60-89`), and the file is copied under that digest with a receipt and
  manifest. `hex model import <path> [--name N]` is the CLI (`src/control/cli.rs:342-347`).
- Hex also scans the Hugging Face cache for compatible GGUF files and can use them in place
  (`custom_models.rs:1-20`, docs/cli.md:226-236).
- Hex additionally ships the official Cohere 2 Nano Q8_0 artifact in its own catalog
  (`artifacts.rs:160-176`, `definitions.rs:466-482`), so the stock model can be benchmarked
  without any import.

Consequence: an arbitrary fine-tuned `cohere_v2` GGUF with `stt.variant`, `general.languages`
and F16/Q8_0/Q5_K_M tensors imports cleanly with no patching of Hex. An F16 file needs no Lab;
a Q5_K_M file needs the K-quant Lab on.

### 3.3 `hex transcribe` CLI and RTF measurement

CLI definition (`src/control/cli.rs:104-121`):

```
hex transcribe <file> [--model <id>] [--language <L>] [--json]
```

It accepts WAV, M4A/MP4/MOV, CAF, AIFF, MP3, FLAC, Ogg and WebM, works with Hex running or
stopped (it starts an embedded service when stopped), never pastes or saves to History, and
prints only the transcript (or the JSON reply). Select the imported model with
`--model custom-<16hex>`; select the built-in one with `--model cohere_transcribe_2_nano`.
The docs are `docs/cli.md` ("`hex transcribe`", ~lines 190-210).

There is **no timing/RTF output in `hex transcribe`**. Hex's own RTF code
(`src/transcription/benchmark.rs:193-353`) is a developer harness not exposed as a CLI
command. Furthermore, `src/control/cli/transcribe.rs:43` calls `embedded::done()` after each CLI
invocation and `src/control/cli/embedded.rs:138` tears down the owned embedded service whenever
Hex is not already running. Consequently, running `hex transcribe` twice with Hex stopped cold-starts
a fresh service both times.

To measure warm **end-to-end CLI RTF** (which includes audio decoding and CLI/IPC transport in
addition to model inference):

1. Keep the Hex app/daemon running with the target model selected (`hex model use <id> --language en`).
2. Run one warm-up `hex transcribe` call to ensure the model is resident in memory.
3. Time subsequent calls externally and divide wall time by audio duration:

```bash
/usr/bin/time -p hex transcribe clip.wav --model custom-<id> --language en
afinfo clip.wav   # duration
```

Note also that `hex transcribe` bypasses Hex's Output word-replacement post-processing step, so CLI
benchmarking measures raw model transcription quality cleanly.

### 3.4 Built-in word replacements

Source: `src/dictation/text_replacements.rs` (`ReplacementSet`, `TextReplacement`).

- Each configured phrase is compiled with `regex::escape` and
  `RegexBuilder::case_insensitive(true).unicode(true)` (`text_replacements.rs:173`, `compile`).
  Matching is therefore **literal, case-insensitive, Unicode-aware**, not regex and not token-based.
- `phrase_matches`/`phrase_boundary` accept a match only when the characters immediately
  before and after are not "word characters" (alphanumeric or `_`, with script-specific
  handling for CJK), i.e. whole-phrase word boundaries.
- Candidates are selected by longest match first, then earliest start, then rule order
  (`replace`, lines 50-90); overlapping shorter matches are dropped.
- A "protection" rule for vocabulary terms wins ties and writes the original text back, so a
  replacement cannot rewrite a protected term or change its casing.
- Replacement is applied to the transcript as an Output step after transcription
  (`src/dictation/processor.rs:362-390`); `hex vocabulary` is a separate mechanism that
  steers the acoustic model, not a post-hoc replacement.

For the Phase 1 Go/No-Go gate this means: because `text_replacements.rs` performs escaped literal
whole-phrase matching, **any** deterministic, repeatable misheard phrase (even if phonetically
distant) could in principle be rewritten by a literal rule—**provided** the misheard string does
not collide with legitimate words in normal speech. Therefore our Phase 1 Go/No-Go classifier must
separate **acoustic/accent misses** (inconsistent substitutions, deletions, insertions, or common
words misheard as other common words where literal replacement would corrupt real sentences) from
**safe replacement-fixable OOV/proper-noun errors** (repeatable, low-collision spellings/variants
of domain terms or proper nouns).

---

## 4. Blockers, quirks and workarounds

| # | Severity | Finding | Verified Workaround / Engineering Contract |
| --- | --- | --- | --- |
| 1 | **Critical** | Default `save_pretrained(save_original_format=True)` leaves leading `model.` on 880/913 backbone keys (`core_model_loading.py:1709` vs `2024`), causing `convert-cohere_v2.py:781` to fail | Export adapter reverses `conversion_mapping.py` and strips leading `model.` from backbone keys, omits `proj_out.weight`, and asserts exact 913-key match |
| 2 | **Critical** | `convert-cohere_v2.py` calls 4 removed attributes (`SPM_WORD_START`, `TRANSCRIPT_MODES`, `CTC_UNKNOWN_PIECE`, `_normalize_ctc_piece`) absent in `transformers==5.27.0`, raising `AttributeError` | Run `convert-cohere_v2.py` via a Python compatibility shim injecting those 4 exact symbols (verified 14,964/14,964 CTC vocab + 16,384/16,384 `token_to_label` bit-exact match) |
| 3 | **Major** | `processor.save_pretrained()` drops `prompt_template` and `prompt_slots` from `processor_config.json` (`processing_utils.py:1177`), causing `KeyError` at `convert-cohere_v2.py:386` | Preserve/restore `prompt_template` and `prompt_slots` from the base `CohereLabs/cohere-transcribe-2.0-nano` `processor_config.json` into the export dir |
| 4 | **Major** | `scripts/envs/cohere_v2/pyproject.toml:31` points to an author-local path; `CMakeLists.txt:113` defaults `TRANSCRIBE_BUILD_TOOLS=OFF` | Do not use `scripts/envs/cohere_v2`; run converter in pinned `transformers==5.27.0` env, and build quantizer with `-DTRANSCRIBE_BUILD_TOOLS=ON --target transcribe-quantize` |
| 5 | **Major** | `hex transcribe` tears down its embedded service when Hex is stopped (`embedded.rs:138`), so repeat cold CLI runs do not warm the model | Keep Hex running with the target model loaded for warm benchmarks; label external timing as **end-to-end CLI RTF** |
| 6 | Quirk | Converter requires every float tensor to be BF16 (`convert-cohere_v2.py:850`); `alignment_head` loads in fp32 (`_keep_in_fp32_modules_strict`) | Call `merged_model.to(torch.bfloat16)` immediately before export (`modeling_utils.py:3792` casts it) and assert all 913 consumed tensors are BF16 |
| 7 | Quirk | Converter reads only single `model.safetensors` (`convert-cohere_v2.py:778`) and rejects any extra key outside `SKIP_SUFFIXES`/`SKIP_EXACT` | Use `merge_and_unload()`, avoid `modules_to_save`/DoRA/`lora_bias`, save single unsharded `model.safetensors`, pass `--repo-id` and `--variant` |
| 8 | Constraint | Hex rejects BF16 GGUF (accepts F32/F16/Q8_0 + K quants) | Quantize to `F16`, `Q8_0`, or `Q5_K_M` before `hex model import` |
| 9 | Constraint | Hex rejects `Q5_K_M` unless *Labs › Smaller model files* is enabled (and CPU on Linux/Windows) | Enable Labs flag on macOS Metal or use `Q8_0` / `F16` |
| 10 | Gap | `Q5_K_S` does not exist in `transcribe-quantize` | Use `Q5_K_M` (plus `F16` and `Q8_0`) |
| 11 | Training | Passing masked `labels` without `decoder_input_ids` corrupts prompt tokens (`modeling:1295-1313`); `output_labels=True` rejects audio > 35 s (`processing:247-252`) | Always pass processor-produced `decoder_input_ids` **and** `labels` together; cap training VAD segments strictly below 35 s (e.g. `<= 28 s`) |
| 12 | Training | No built-in SpecAugment; `input_features` layout is `(B, T, 128)` (`feature_extraction_cohere_asr.py:193`); frozen `BatchNorm1d` still mutates stats in `.train()` | Apply SpecAugment on time=axis 1, freq=axis 2; force frozen `encoder.layers.*.conv.norm` modules into `.eval()` during training |
| 13 | Note | `general.languages` always emits all 14 card languages; word-timestamp heads are quant-sensitive | Harmless in Hex; verify timing/WER on `F16`/`Q8_0`/`Q5_K_M` and enforce <0.5 WER drift parity gate |

No upstream C++/runtime blocker was found: the architecture, C++ loader, quantizer, Hex import
path, and Hex runtime all support fine-tuned `cohere_v2` weights today once the Python export and
converter compatibility layer above is included.

---

## 5. Go/No-Go for Phase 1

**GO (`FEASIBLE_WITH_WORKAROUND`).** The exact question:

> Can a LoRA fine-tuned, merged `CohereLabs/cohere-transcribe-2.0-nano` checkpoint be cleanly
> converted to `transcribe.cpp` GGUF (F16, Q8_0, Q5_K*) and loaded locally in Hex by Anomaly +
> benchmarked via `hex transcribe`?

Answer:

- **Convert:** yes, via our export normalizer (BF16 cast + leading `model.` strip + `prompt_template`/`prompt_slots`
  preservation) and `transformers==5.27.0` converter compatibility shim (913/913 float tensors +
  2 frontend buffers = 915 GGUF tensors; 14,964/14,964 CTC vocab + 16,384/16,384 `token_to_label`
  verified bit-exact). `Q5_K*` means `Q5_K_M`; `Q5_K_S` is not implemented.
- **Load in Hex:** yes. `cohere_v2` is in Hex's import architecture allowlist, and Hex already
  ships the official Q8_0 file of this model. `F16` and `Q8_0` import without Labs; `Q5_K_M` needs
  *Labs › Smaller model files*.
- **Benchmark:** yes, via `hex transcribe <file> --model <id> --language <L>` with Hex running
  and the target model pre-loaded; external wall time / audio duration measures **end-to-end CLI RTF**.

**Mandatory Pre-Training Smoke Gate (Colab):** Pin `transformers==5.27.0` (verified identical on
`cohere_asr_v2` to `38519f37`), build `transcribe-quantize` with `-DTRANSCRIBE_BUILD_TOOLS=ON`,
and execute a `save → normalize → convert → quantize` smoke test before starting A100 LoRA training.

---

## Appendix A — Portable Reproduction Commands

```bash
# 1. Read the HF metadata and safetensors header without downloading weights
curl -s https://huggingface.co/api/models/CohereLabs/cohere-transcribe-2.0-nano

# 2. Build transcribe-quantize on Linux CPU (Colab) or macOS from pinned transcribe.cpp@fcdf11c
git clone https://github.com/handy-computer/transcribe.cpp.git /tmp/transcribe.cpp
git -C /tmp/transcribe.cpp checkout fcdf11ce393741db1bf7a84c9d3b6d74c6684866
cmake -S /tmp/transcribe.cpp -B /tmp/transcribe.cpp/build \
  -DTRANSCRIBE_BUILD_TOOLS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/transcribe.cpp/build --target transcribe-quantize -j

# 3. Export merged LoRA checkpoint (BF16 cast, strip leading `model.`, preserve prompt_template/prompt_slots)
#    and convert to BF16 GGUF via the Phase 1 transformers==5.27.0 compatibility shim (NOT scripts/envs/cohere_v2)
#    wrapping `scripts/convert-cohere_v2.py <checkpoint_dir> <OUT-BF16.gguf> --repo-id ... --variant ...`:
#    (Implemented in Phase 1 as `voice_train.export_gguf`)

# 4. Quantize BF16 GGUF -> Hex-compatible F16 / Q8_0 / Q5_K_M
/tmp/transcribe.cpp/build/bin/transcribe-quantize OUT-BF16.gguf OUT-F16.gguf --quant F16
/tmp/transcribe.cpp/build/bin/transcribe-quantize OUT-BF16.gguf OUT-Q8_0.gguf --quant Q8_0
/tmp/transcribe.cpp/build/bin/transcribe-quantize OUT-BF16.gguf OUT-Q5_K_M.gguf --quant Q5_K_M

# 5. Import into Hex and benchmark warm end-to-end CLI RTF (keep Hex app/daemon running!)
hex model import OUT-Q8_0.gguf --name "my-finetune-q8"
hex model use custom-<16hex> --language en
hex transcribe clip.wav --model custom-<16hex> --language en          # warm-up with Hex running
/usr/bin/time -p hex transcribe clip.wav --model custom-<16hex> --language en
afinfo clip.wav                                                       # divide real time by duration
```

## Appendix B — Primary citations

- HF model: `https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano` @
  `5c711e69110b7a9759876fe2e1ad4d831ab7bdc8` (`config.json`, `processor_config.json`,
  `tokenizer_config.json`, `generation_config.json`, `tokenizer.json`,
  `alignment_tokenizer/tokenizer.json`, `chat_template.jinja`, `model.safetensors` header).
- Transformers: PyPI `transformers==5.27.0` (byte-identical on `cohere_asr_v2` & `conversion_mapping.py`
  to `https://github.com/huggingface/transformers` @ `38519f376522603eb669eec633e5de8ac6b050ba`):
  `src/transformers/models/cohere_asr_v2/modeling_cohere_asr_v2.py:189,254,326,398,559,644,722,804,908,1026,1101,1168,1194,1227,1248,1295-1522`,
  `configuration_cohere_asr_v2.py:46-259`,
  `processing_cohere_asr_v2.py:43,213-389,761-785`,
  `src/transformers/models/cohere_asr/feature_extraction_cohere_asr.py:193`,
  `src/transformers/conversion_mapping.py:2013-2050`,
  `src/transformers/core_model_loading.py:1709,2024`,
  `src/transformers/modeling_utils.py:3328-3543,3792,3864-3866`,
  `src/transformers/processing_utils.py:1177`.
- transcribe.cpp: `https://github.com/handy-computer/transcribe.cpp` @
  `fcdf11ce393741db1bf7a84c9d3b6d74c6684866`,
  `CMakeLists.txt:113`, `scripts/envs/cohere_v2/pyproject.toml:31`,
  `scripts/convert-cohere_v2.py:250-565,778-944`,
  `src/arch/cohere_v2/weights.cpp:445-589`,
  `src/arch/cohere_v2/model.cpp:401-435`,
  `tools/transcribe-quantize/main.cpp`, `tools/transcribe-quantize/policy.cpp:294-370`,
  `catalog/cohere-transcribe-2.0-nano.json`,
  `docs/porting/families/cohere_v2.md`, `docs/models/cohere-transcribe-2.0-nano.md`.
- Published GGUF: `https://huggingface.co/handy-computer/cohere-transcribe-2.0-nano-gguf` @
  `e964315c3683c5c767418452ccce0819f455ac11`.
- Hex: `https://github.com/anomalyco/hex` @ `0bc0d8db1405de272ee18320728a89ab95e9ddcc`,
  `Cargo.toml:46-58`, `src/transcription/artifacts.rs:160-176`,
  `src/transcription/definitions.rs:466-482`, `src/transcription/custom_models.rs:39-49,60-89,232,350,583-682,726-835`,
  `src/transcription/gguf_header.rs:40-160`,
  `src/app_paths.rs:31-58`, `src/control/cli.rs:104-121,342-347`,
  `src/control/cli/transcribe.rs:43`, `src/control/cli/embedded.rs:138`,
  `src/dictation/text_replacements.rs:50-90,173-220`, `src/dictation/processor.rs:362-390`.
- Hex's engine fork: `https://github.com/anomalyco/transcribe.cpp` @
  `5c01a045f55ba0068b61f1a82a2628aa7bf8919f`.
- PEFT: `https://github.com/huggingface/peft` @
  `3e1a11d18af6784fa3fbf27654c66c0a2ca85c6c`,
  `src/peft/tuners/tuners_utils.py:784-821`, `src/peft/tuners/lora/layer.py:1054-1095,1995`.
