from typing import Any, Dict

import torch
from torch import nn


class BaseTextEncoder(nn.Module):
    def __init__(self, params: Dict[str, Any]) -> None:
        """
        Initialize the BaseTextEncoder.

        Args:
            params (Dict[str, Any]): Parameters for the encoder.
                - vocab_size (int): Size of the vocabulary.
                - embedding_size (int): Size of the token embedding.
                - hidden_size (int): Size of the hidden LSTM state.
                - num_layers (int): Number of LSTM layers.
                - dropout (float): Dropout probability.
        """
        super(BaseTextEncoder, self).__init__()
        self.lookup = nn.Embedding(params.vocab_size, params.embedding_size)

        self.lstm = nn.LSTM(
            input_size=params.embedding_size,
            hidden_size=params.hidden_size,
            num_layers=params.num_layers,
            dropout=params.dropout,
            batch_first=True,
        )
        self.params = params
        self.freeze(requires_grad=True)  # by default, we want to train the encoder

    def freeze(self, requires_grad: bool = True) -> None:
        """
        Freeze or unfreeze the parameters of the encoder.

        Args:
            requires_grad (bool): Whether to require gradient for the parameters.
        """
        for param in self.parameters():
            param.requires_grad = requires_grad

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the encoder.

        Args:
            x (torch.Tensor): [B, T] tensor of token ids
            lengths (torch.Tensor): [B] tensor of sequence lengths

        Returns:
            torch.Tensor: Hidden state of the LSTM [B, hidden_size]
        """
        x = self.lookup(x)
        packed_input = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        packed_output, (hidden, cell) = self.lstm(packed_input)
        unpacked_output, _ = nn.utils.rnn.pad_packed_sequence(packed_output, batch_first=True)
        return hidden[-1]
