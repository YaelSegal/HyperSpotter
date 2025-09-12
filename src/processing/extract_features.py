from typing import Any, Dict

import torch
import torchaudio.transforms as ta_trans
import whisper


class WhisperLogMelSpectrogram(torch.nn.Module):

    def __init__(self, params: Dict[str, Any], augmentations_dict: Dict[str, Any], eval: bool = False):
        """
        Args:
            params (Dict[str, Any]): Parameters for the log mel spectrogram.
            augmentations_dict (Dict[str, Any]): Augmentation settings.
            eval (bool): Flag indicating if the model is in evaluation mode.
        """
        super().__init__()
        self.params = params
        self.augmentations = augmentations_dict
        modules = []
        if self.augmentations.use_augmentations and not eval:
            if self.augmentations.use_freq_masking:
                modules.append(ta_trans.FrequencyMasking(self.augmentations.max_freq_mask))
            if augmentations_dict.use_time_masking:
                modules.append(
                    ta_trans.TimeMasking(self.augmentations.max_time_mask, p=self.augmentations.time_mask_prob)
                )
        masking = torch.nn.Sequential(*modules) if len(modules) > 0 else None
        self.masking = masking

    def __call__(self, waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
        """
        Args:
            waveform (torch.Tensor): Input waveform tensor of shape [num_audio_channels, num_time_steps].
            sample_rate (int): Sample rate in samples per second.

        Returns:
            torch.Tensor: Batched tensor of shape [N, T, C].
        """
        params = self.params
        x = waveform.mean(axis=0, keepdims=True)  # average over channels
        resampler = ta_trans.Resample(sample_rate, params.sample_rate)
        x = resampler(x)
        features = whisper.log_mel_spectrogram(x)
        if self.masking is not None:
            features = self.masking(features)

        return features.squeeze(0).T  # [C,T] -> [T,C]


def features_factory(cfg: Dict[str, Any], eval: bool = False):
    """
    Factory function for creating WhisperLogMelSpectrogram instances.

    Args:
        cfg (Dict[str, Any]): Configuration settings.
        eval (bool): Flag indicating if the model is in evaluation mode.

    Returns:
        Features: Instance of Features.
    """
    return WhisperLogMelSpectrogram(cfg.features, cfg.augmentations, eval)
