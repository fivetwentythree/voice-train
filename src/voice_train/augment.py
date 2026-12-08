"""Waveform and feature-space augmentation for Cohere ASR fine-tuning.

The feature extractor emits ``input_features`` with shape ``(B, T, 128)`` (time on
axis 1, frequency on axis 2) and an ``attention_mask`` of shape ``(B, T)``.  Every
mask applied here respects that layout and never touches padded frames.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import torch
from torch import nn

from voice_train.contracts import MAX_TRAINING_CLIP_SEC, SAMPLE_RATE

__all__ = ["SpecAugment", "perturb_waveform"]


def _randint(low: int, high: int) -> int:
    """Inclusive-exclusive integer draw that is safe when the range is empty."""
    if high <= low:
        return low
    return int(torch.randint(low, high, (1,)).item())


class SpecAugment(nn.Module):
    """SpecAugment for ``(B, T, F)`` log-mel features respecting ``attention_mask``.

    Frequency masks are applied along axis 2 and time masks along axis 1.  Only
    frames where ``attention_mask == 1`` may be modified; padded frames are left
    bit-identical.  The module is a strict no-op in ``eval`` mode.
    """

    def __init__(
        self,
        freq_mask_param: int = 18,
        num_freq_masks: int = 2,
        time_mask_ratio: float = 0.05,
        num_time_masks: int = 2,
        fill_value: float = 0.0,
    ) -> None:
        super().__init__()
        if freq_mask_param < 0:
            raise ValueError("freq_mask_param must be >= 0")
        if num_freq_masks < 0 or num_time_masks < 0:
            raise ValueError("mask counts must be >= 0")
        if not 0.0 <= time_mask_ratio <= 1.0:
            raise ValueError("time_mask_ratio must be between 0 and 1")
        self.freq_mask_param = int(freq_mask_param)
        self.num_freq_masks = int(num_freq_masks)
        self.time_mask_ratio = float(time_mask_ratio)
        self.num_time_masks = int(num_time_masks)
        self.fill_value = float(fill_value)

    def forward(
        self,
        input_features: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not self.training:
            return input_features
        if input_features.dim() != 3:
            raise ValueError(
                f"SpecAugment expects (B, T, F) input_features, got {tuple(input_features.shape)}"
            )

        batch, time, freq = input_features.shape
        out = input_features.clone()

        def valid_length(i: int) -> int:
            if attention_mask is None:
                return time
            return max(0, min(time, int(attention_mask[i].sum().item())))

        # --- Frequency masking (axis 2), only over valid time frames ---------
        max_freq_width = min(self.freq_mask_param, max(0, freq - 1))
        for _ in range(self.num_freq_masks):
            if max_freq_width <= 0:
                break
            width = _randint(0, max_freq_width + 1)
            if width <= 0:
                continue
            f0 = _randint(0, max(1, freq - width + 1))
            for i in range(batch):
                v = valid_length(i)
                if v > 0:
                    out[i, :v, f0 : f0 + width] = self.fill_value

        # --- Time masking (axis 1), per sample, never touching padding -------
        if self.time_mask_ratio > 0.0 and self.num_time_masks > 0:
            for i in range(batch):
                v = valid_length(i)
                if v < 4:
                    continue
                max_width = int(v * self.time_mask_ratio)
                if max_width <= 0:
                    continue
                masked = 0
                for _ in range(self.num_time_masks):
                    remaining = (v - 1) - masked  # keep total masked strictly < v
                    if remaining <= 0:
                        break
                    width = min(_randint(0, max_width + 1), max_width, remaining)
                    if width <= 0:
                        continue
                    t0 = _randint(0, max(1, v - width + 1))
                    out[i, t0 : t0 + width, :] = self.fill_value
                    masked += width

        return out

    def extra_repr(self) -> str:
        return (
            f"freq_mask_param={self.freq_mask_param}, num_freq_masks={self.num_freq_masks}, "
            f"time_mask_ratio={self.time_mask_ratio}, num_time_masks={self.num_time_masks}, "
            f"fill_value={self.fill_value}"
        )


def _resample_to_length(audio: np.ndarray, speed: float) -> np.ndarray:
    """Speed-perturb by resampling; output length is ``len(audio) / speed``."""
    if audio.size < 8 or abs(speed - 1.0) < 1e-6:
        return audio
    ratio = Fraction(1.0 / speed).limit_denominator(200)
    up, down = ratio.numerator, ratio.denominator
    if up == down:
        return audio
    try:
        from scipy.signal import resample_poly

        return np.asarray(resample_poly(audio, up, down), dtype=np.float32)
    except (ImportError, ValueError, TypeError, RuntimeError):
        # Linear-interpolation fallback (still duration-preserving by speed).
        new_len = max(1, round(audio.size / speed))
        x_old = np.linspace(0.0, 1.0, num=audio.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
        return np.interp(x_new, x_old, audio).astype(np.float32)


def perturb_waveform(
    audio: np.ndarray,
    *,
    sample_rate: int = SAMPLE_RATE,
    speed_factors: tuple[float, ...] = (0.95, 1.0, 1.05),
    gain_jitter_db: float = 3.0,
    max_duration_s: float = MAX_TRAINING_CLIP_SEC,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply mild speed perturbation + gain jitter while respecting ``max_duration_s``.

    Slowing audio down lengthens it; if that would exceed ``max_duration_s`` the
    speed is restricted to factors ``>= 1.0`` (never producing an over-long clip).
    Deterministic for a seeded ``rng``.
    """
    generator = rng if rng is not None else np.random.default_rng()
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        return audio

    duration_s = audio.size / float(sample_rate)
    factors = [float(f) for f in speed_factors if float(f) > 0.0] or [1.0]
    allowed = [f for f in factors if duration_s / f <= max_duration_s + 1e-9]
    if allowed:
        speed = float(generator.choice(allowed))
    else:
        fast = [f for f in factors if f >= 1.0] or [1.0]
        speed = float(generator.choice(fast))

    audio = _resample_to_length(audio, speed)

    if gain_jitter_db > 0:
        db = float(generator.uniform(-gain_jitter_db, gain_jitter_db))
        audio = audio * np.float32(10.0 ** (db / 20.0))

    max_samples = round(max_duration_s * sample_rate)
    if audio.size > max_samples:
        audio = audio[:max_samples]

    return np.clip(audio, -0.99, 0.99).astype(np.float32)
