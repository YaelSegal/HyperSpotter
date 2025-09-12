import os
from typing import Dict

import torch
from omegaconf import OmegaConf
from torch import Tensor, nn
from torch.nn import functional as F

import src.models.audio_encoder_modules as audio_encoder_modules
import src.models.perceiver_pytorch as perceiver_pytorch
import src.models.text_encoder_modules as text_encoder_modules
from src.utils import build_mask_by_len, count_parameters


class LambdaLayer(nn.Module):
    def __init__(self, lambd):
        super(LambdaLayer, self).__init__()
        self.lambd = lambd

    def forward(self, x):
        return self.lambd(x)


class Embedding2Weights(nn.Module):
    """
    A module that converts embeddings to weights using linear layers.
    """

    def __init__(self, input_features: int, hidden_features: int, output_features: int):
        """
        Initializes the Embedding2Weights module.

        Args:
        - input_features (int): Number of input features.
        - hidden_features (int): Number of hidden features.
        - output_features (int): Number of output features.
        """
        super().__init__()
        self.connector = nn.Linear(input_features, hidden_features)
        self.weights_layer = nn.Sequential(nn.PReLU(), nn.Linear(hidden_features, output_features))

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass of the module.

        Args:
        - x (Tensor): Input tensor.

        Returns:
        - Tensor: Output weights tensor.
        """
        x_connect = self.connector(x)
        x_weights = self.weights_layer(x_connect)
        return x_weights

    def freeze(self, requires_grad: bool):
        """
        Freezes or unfreezes the parameters of the module.

        Args:
        - requires_grad (bool): Whether to freeze or unfreeze the parameters.
        """
        for param in self.parameters():
            param.requires_grad = requires_grad


class WhisperHyperSpotter(nn.Module):
    """
    A Perceiver-based classifier that integrates audio and text inputs.
    """

    def __init__(self, params: Dict):
        """
        Initializes the HyperSpotter.

        Args:
        - params (Dict): A dictionary containing the model configuration parameters.
        """
        super().__init__()
        self.params = params
        self.audio_encoder = audio_encoder_modules.WhisperAudioEncoder(params.audio_encoder.name)
        self.text_encoder = text_encoder_modules.BaseTextEncoder(params.text_encoder)

        if params.classifier.name == "atten_conv":
            weight_size = params.classifier.kernel_size * params.classifier.latent_dim * params.classifier.conv_layers
            e_hidden = params.classifier.hidden_size if "hidden_size" in params.classifier else weight_size
            self.embedding_2_ms = Embedding2Weights(params.text_encoder.hidden_size, e_hidden, weight_size)
            self.perceiver_classifier = perceiver_pytorch.AdaptiveAttentionConvPerceiver(
                input_channels=params.classifier.d_model,
                input_axis=1,
                num_freq_bands=6,
                max_freq=10.0,
                depth=params.classifier.depth,
                num_latents=params.classifier.num_latents,
                latent_dim=params.classifier.latent_dim,
                cross_heads=params.classifier.cross_heads,
                latent_heads=params.classifier.latent_heads,
                cross_dim_head=params.classifier.cross_dim_head,
                latent_dim_head=params.classifier.latent_dim_head,
                num_classes=params.classifier.output_size,
                attn_dropout=params.classifier.dropout,
                ff_dropout=params.classifier.dropout,
                weight_tie_layers=params.classifier.weight_tie_layers,
                fourier_encode_data=params.classifier.fourier_encode_data,
                self_per_cross_attn=params.classifier.self_per_cross_attn,
                conv_layers=params.classifier.conv_layers,
                kernel_size=params.classifier.kernel_size,
                stride=params.classifier.stride,
                dilation=params.classifier.dilation,
                conv_type=params.classifier.conv_type,
            )

        else:
            raise NotImplementedError("Only atten_conv model is supported for now")

        print("WhisperHyperSpotter - audio_encoder")
        count_parameters(self.audio_encoder, print_total_only=True)
        print("WhisperHyperSpotter - embedding_2_ms")
        count_parameters(self.embedding_2_ms, print_total_only=True)
        print("WhisperHyperSpotter - perceiver_classifier")
        count_parameters(self.perceiver_classifier, print_total_only=True)
        print("WhisperHyperSpotter - text_encoder")
        count_parameters(self.text_encoder, print_total_only=True)

    def freeze(self, params: Dict):
        """
        Freezes or unfreezes the parameters of the model based on the given parameters.

        Args:
        - params (Dict): A dictionary containing freeze configurations for different parts of the model.
        """
        self.audio_encoder.freeze(requires_grad=not params.audio_encoder.freeze)
        self.text_encoder.freeze(requires_grad=not params.text_encoder.freeze)
        self.perceiver_classifier.freeze(requires_grad=not params.classifier.freeze)

    def encode_text(self, keyword: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """
        Encodes the text input.

        Args:
        - keyword (torch.Tensor): The text input tensor.
        - lengths (torch.Tensor): Tensor containing the lengths of each input sequence.

        Returns:
        - torch.Tensor: Encoded text tensor.
        """
        text_encoding = self.text_encoder(keyword, lengths)
        return text_encoding

    def get_text_weights(self, keyword: torch.Tensor, keyword_lengths) -> torch.Tensor:
        """
        Converts text encoding to weights.

        Args:
        - text_encoding (torch.Tensor): Encoded text tensor.

        Returns:
        - torch.Tensor: Weights tensor derived from the text encoding.
        """
        text_encoding = self.text_encoder(keyword, keyword_lengths)
        text_weights = self.embedding_2_ms(text_encoding)
        return text_weights

    def run_classifier(
        self, audio: torch.Tensor, text_weights: torch.Tensor, audio_length: torch.Tensor
    ) -> torch.Tensor:
        """
        Runs the classifier on the audio and text weights.

        Args:
        - audio (torch.Tensor): Input audio tensor.
        - text_weights (torch.Tensor): Weights derived from the text encoding.
        - audio_length (torch.Tensor): Lengths of each audio sequence.

        Returns:
        - torch.Tensor: Model output logits.
        """
        with torch.no_grad():
            audio = self.audio_encoder(audio)
        new_audio_len = audio_length // 2

        if len(text_weights.shape) == 2:
            # repeat text_weights and audio so each audio example will have a pair with each text example
            B_audio = audio.shape[0]
            B_text = text_weights.shape[0]
            # Repeat audio: for each audio, repeat it B_text times
            audio = audio.unsqueeze(1).repeat(1, B_text, 1, 1).reshape(-1, audio.shape[1], audio.shape[2])
            new_audio_len = new_audio_len.unsqueeze(1).repeat(1, B_text).reshape(-1)

            # Repeat text_weights: tile it so it's repeated for each audio
            text_weights = text_weights.repeat(B_audio, 1)

            audio = audio[:, : max(new_audio_len), :]
            mask = build_mask_by_len(new_audio_len, audio.device).bool()

        else:
            raise NotImplementedError("Only 2D text_weights are supported for now (batch_size, weights_dim)")

        logits = self.perceiver_classifier(audio, text_weights, mask=mask)
        # reshape logits to match the audio batch size
        logits = logits.reshape(B_audio, B_text)
        return logits

    def forward(
        self, audio: torch.Tensor, audio_length: torch.Tensor, keyword: torch.Tensor, keyword_lengths: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass of the model.

        Args:
        - audio (torch.Tensor): Input audio tensor.
        - audio_length (torch.Tensor): Lengths of each audio sequence.
        - keyword (torch.Tensor): Input keyword tensor.
        - keyword_lengths (torch.Tensor): Lengths of each keyword sequence.

        Returns:
        - torch.Tensor: Model output logits.
        """
        with torch.no_grad():
            audio = self.audio_encoder(audio)

        text_encoding = self.text_encoder(keyword, keyword_lengths)
        text_weights = self.embedding_2_ms(text_encoding)

        new_audio_len = audio_length // 2
        audio = audio[:, : max(new_audio_len), :]
        mask = build_mask_by_len(audio_length // 2, audio.device).bool()

        logits = self.perceiver_classifier(audio, text_weights, mask=mask)
        return logits


def load_encoder(audio_encoder_cfg: Dict) -> nn.Module:
    """
    Load an audio encoder model based on the provided configuration.

    Args:
    - audio_encoder_cfg: The configuration of the audio encoder model.

    Returns:
    - nn.Module: The loaded audio encoder model.
    """
    if audio_encoder_cfg.name == "conformer":
        return audio_encoder_modules.SmallFootprintConformerEncoder(audio_encoder_cfg)
    else:
        raise NotImplementedError(f"Only conformer model is supported for now and get {audio_encoder_cfg.name}")


class ConformerHyperSpotter(nn.Module):
    """
    HyperSpotter model

    """

    def __init__(self, params):
        super().__init__()
        self.params = params
        if params.audio_encoder.initmodel:
            print("load audio_encoder from checkpoint")
            audio_encoder_ckpt = torch.load(params.audio_encoder.initmodel)
            audio_encoder_params = OmegaConf.create(audio_encoder_ckpt["config"])
            self.audio_encoder = load_encoder(audio_encoder_params)
            self.audio_encoder.load_state_dict(audio_encoder_ckpt["model_state_dict"])
        else:
            self.audio_encoder = load_encoder(params.audio_encoder)
        self.decoder_layers = torch.nn.Conv1d(
            params.classifier.d_model, params.audio_encoder.n_classes, kernel_size=1, bias=True
        )

        self.text_encoder = text_encoder_modules.BaseTextEncoder(params.text_encoder)

        if params.classifier.name == "atten_conv":
            weight_size = params.classifier.kernel_size * params.classifier.latent_dim * params.classifier.conv_layers
            e_hidden = params.classifier.hidden_size if "hidden_size" in params.classifier else weight_size
            self.embedding_2_ms = Embedding2Weights(params.text_encoder.hidden_size, e_hidden, weight_size)
            self.perceiver_classifier = perceiver_pytorch.AdaptiveAttentionConvPerceiver(
                input_channels=params.classifier.d_model,
                input_axis=1,
                num_freq_bands=6,
                max_freq=10.0,
                depth=params.classifier.depth,
                num_latents=params.classifier.num_latents,
                latent_dim=params.classifier.latent_dim,
                cross_heads=params.classifier.cross_heads,
                latent_heads=params.classifier.latent_heads,
                cross_dim_head=params.classifier.cross_dim_head,
                latent_dim_head=params.classifier.latent_dim_head,
                num_classes=params.classifier.output_size,
                attn_dropout=params.classifier.dropout,
                ff_dropout=params.classifier.dropout,
                weight_tie_layers=params.classifier.weight_tie_layers,
                fourier_encode_data=params.classifier.fourier_encode_data,
                self_per_cross_attn=params.classifier.self_per_cross_attn,
                conv_layers=params.classifier.conv_layers,
                kernel_size=params.classifier.kernel_size,
                stride=params.classifier.stride,
                dilation=params.classifier.dilation,
                conv_type=params.classifier.conv_type,
            )

        else:
            raise NotImplementedError("Only base_perceiver model is supported for now")

        print("conformer_hyper_spotter - audio_encoder")
        count_parameters(self.audio_encoder, print_total_only=True)

        print("conformer_hyper_spotter - text_encoder")
        count_parameters(self.text_encoder, print_total_only=True)

        print("conformer_hyper_spotter - embedding_2_ms")
        count_parameters(self.embedding_2_ms, print_total_only=True)

        print("conformer_hyper_spotter - perceiver_classifier")
        count_parameters(self.perceiver_classifier, print_total_only=True)

    def freeze(self, params):
        self.audio_encoder.freeze(not params.audio_encoder.freeze)
        self.text_encoder.freeze(not params.text_encoder.freeze)
        self.embedding_2_ms.freeze(not params.classifier.freeze)
        self.perceiver_classifier.freeze(not params.classifier.freeze)

    def encode_text(self, keyword, lengths):
        text_encoding = self.text_encoder(keyword, lengths)
        return text_encoding

    def get_text_weights(self, keyword: torch.Tensor, keyword_lengths) -> torch.Tensor:
        """
        Converts text encoding to weights.

        Args:
        - text_encoding (torch.Tensor): Encoded text tensor.

        Returns:
        - torch.Tensor: Weights tensor derived from the text encoding.
        """
        text_encoding = self.text_encoder(keyword, keyword_lengths)
        text_weights = self.embedding_2_ms(text_encoding)
        return text_weights

    def run_classifier(
        self, audio: torch.Tensor, text_weights: torch.Tensor, audio_length: torch.Tensor
    ) -> torch.Tensor:
        """
        Runs the classifier on the audio and text weights.

        Args:
        - audio (torch.Tensor): Input audio tensor.
        - text_weights (torch.Tensor): Weights derived from the text encoding.
        - audio_length (torch.Tensor): Lengths of each audio sequence.

        Returns:
        - torch.Tensor: Model output logits.
        """
        audio, new_audio_len = self.audio_encoder(audio.transpose(1, 2), audio_length)
        if len(text_weights.shape) == 2:
            # repeat text_weights and audio so each audio example will have a pair with each text example
            B_audio = audio.shape[0]
            B_text = text_weights.shape[0]
            # Repeat audio: for each audio, repeat it B_text times
            audio = audio.unsqueeze(1).repeat(1, B_text, 1, 1).reshape(-1, audio.shape[1], audio.shape[2])
            new_audio_len = new_audio_len.unsqueeze(1).repeat(1, B_text).reshape(-1)

            # Repeat text_weights: tile it so it's repeated for each audio
            text_weights = text_weights.repeat(B_audio, 1)

            audio = audio[:, : max(new_audio_len), :]
            mask = build_mask_by_len(new_audio_len, audio.device).bool()

        else:
            raise NotImplementedError("Only 2D text_weights are supported for now (batch_size, weights_dim)")

        logits = self.perceiver_classifier(audio, text_weights, mask=mask)
        # reshape logits to match the audio batch size
        logits = logits.reshape(B_audio, B_text)
        return logits

    def forward(self, audio, audio_length, keyword, keyword_lengths):

        audio, new_audio_len = self.audio_encoder(audio.transpose(1, 2), audio_length)
        emissions = self.decoder_layers(audio.transpose(1, 2)).transpose(1, 2)
        text_encoding = self.text_encoder(keyword, keyword_lengths)
        text_weights = self.embedding_2_ms(text_encoding)

        audio = audio[:, : max(new_audio_len), :]
        mask = build_mask_by_len(new_audio_len, audio.device).bool()

        logits = self.perceiver_classifier(audio, text_weights, mask=mask)
        return audio, emissions, new_audio_len, logits


def models_factory(params):
    if params.name == "whisper_hyper_spotter":
        return WhisperHyperSpotter(params)
    elif params.name == "conformer_hyper_spotter":
        return ConformerHyperSpotter(params)
    else:
        raise NotImplementedError("Only whisper_hyper_spotter and conformer_hyper_spotter are supported for now")


def save_model(model, model_path, model_name, config):
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config,
        },
        os.path.join(model_path, model_name),
    )
