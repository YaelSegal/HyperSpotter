from typing import Tuple

import whisper
from torch import Tensor, nn
from torchaudio.models import Conformer


class WhisperAudioEncoder(nn.Module):
    def __init__(self, name) -> None:
        super(WhisperAudioEncoder, self).__init__()
        self.model = whisper.load_model(name).encoder
        self.freeze(requires_grad=True)  # by default, we want to train the encoder

    def freeze(self, requires_grad):
        for param in self.parameters():
            param.requires_grad = requires_grad

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): [B, F,T] input audio tensor, expected to be log-mel spectrogram
        """
        output = self.model(x.transpose(1, 2))
        return output


class Conv2dSubampling(nn.Module):
    """
    was taken from : https://github.com/sooftware/conformer/blob/f2ec74c478da72686c36aa028d188a976d7b7486/conformer/convolution.py#L168
    Convolutional 2D subsampling (to 1/4 length)

    Args:
        in_channels (int): Number of channels in the input image
        out_channels (int): Number of channels produced by the convolution

    Inputs: inputs
        - **inputs** (batch, time, dim): Tensor containing sequence of inputs

    Returns: outputs, output_lengths
        - **outputs** (batch, time, dim): Tensor produced by the convolution
        - **output_lengths** (batch): list of sequence output lengths
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super(Conv2dSubampling, self).__init__()
        self.sequential = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2),
            nn.ReLU(),
        )

    def forward(self, inputs: Tensor, input_lengths: Tensor) -> Tuple[Tensor, Tensor]:
        outputs = self.sequential(inputs.unsqueeze(1))
        batch_size, channels, subsampled_lengths, sumsampled_dim = outputs.size()

        outputs = outputs.permute(0, 2, 1, 3)
        outputs = outputs.contiguous().view(batch_size, subsampled_lengths, channels * sumsampled_dim)

        output_lengths = input_lengths >> 2
        output_lengths -= 1

        return outputs, output_lengths


class SmallFootprintConformerEncoder(nn.Module):
    def __init__(
        self,
        params,
    ):
        super().__init__()
        self.conv_subsample = Conv2dSubampling(1, params.hidden_dim)
        self.input_projection = nn.Sequential(
            nn.Linear(params.hidden_dim * (((params.n_mels - 1) // 2 - 1) // 2), params.hidden_dim),
            nn.Dropout(p=params.dropout),
        )

        self.conformer = Conformer(
            input_dim=params.hidden_dim,
            num_heads=params.n_head,
            ffn_dim=params.ffn_dim,
            num_layers=params.n_layer,
            depthwise_conv_kernel_size=params.depthwise_conv_kernel_size,
            dropout=params.dropout,
            use_group_norm=params.use_group_norm,
            convolution_first=params.convolution_first,
        )

    def forward(self, x, xlens):
        x_subsample, sub_lengths = self.conv_subsample(x.transpose(1, 2), xlens)
        out = self.input_projection(x_subsample)
        out, lengths = self.conformer(out[:, : max(sub_lengths)], sub_lengths)
        return out, lengths

    def freeze(self, requires_grad):
        for param in self.parameters():
            param.requires_grad = requires_grad
