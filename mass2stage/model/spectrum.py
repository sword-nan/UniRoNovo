import math
from typing import Optional, Literal, Union, Iterable

import torch
import torch.nn as nn

from mass2stage.model.components import FloatEncoder, Layer, get_activations
from mass2stage.config import model as model_configs

class PeakEncoder(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        lambda_min: float=math.pow(10, -3),
        lambda_max: float=math.pow(10, 4)
    ):
        super().__init__()
        self.mz_encoder = FloatEncoder(
            hidden_size // 2,
            lambda_min=lambda_min,
            lambda_max=lambda_max
        )
        self.int_encoder = FloatEncoder(
            hidden_size - hidden_size // 2,
            lambda_min=1e-6,
            lambda_max=1
        )

    def forward(self, mz: torch.FloatTensor, intensity: torch.FloatTensor):
        encoded_mz = self.mz_encoder(mz)
        encoded_intensity = self.int_encoder(intensity)
        encoded = torch.cat([encoded_mz, encoded_intensity], dim=-1)
        return encoded

class MultiFeedForwardModule(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: Optional[Union[int, Iterable[int]]],
        output_size: int,
        *,
        activation: Literal["relu", "selu", "gelu"] = "gelu",
        dropout: float = 0.1,
        dropout_last_layer: bool = True,
    ):
        super(MultiFeedForwardModule, self).__init__()
        self._activation = get_activations(activation, hidden_size=hidden_size)

        if not hasattr(hidden_size, "__iter__"):
            if hidden_size is None:
                hidden_size = [output_size]
            else:
                hidden_size = [hidden_size]

        self._layers = []
        layer_dims = [input_size] + hidden_size + [output_size]

        for i in range(1, len(layer_dims) - 1):
            self._layers.append(nn.Linear(layer_dims[i - 1], layer_dims[i]))
            self._layers.append(self._activation)
            self._layers.append(nn.Dropout(dropout))

        self._layers.append(nn.Linear(layer_dims[-2], layer_dims[-1]))

        if dropout_last_layer:
            self._layers.append(nn.Dropout(dropout))
        self._layers = nn.Sequential(*self._layers)

    def forward(self, x):
        return self._layers(x)

class SpectrumEncoder(nn.Module):
    def __init__(
        self,
        n_head: int,
        n_layer: int,
        hidden_size: int,
        intermediate_size: int,
        dropout: float,
        activation: Literal["relu", "selu", "gelu", "silu", "swilu"]="swilu",
        post_norm: bool=True,
        lambda_min: float=math.pow(10, -3),
        lambda_max: float=math.pow(10, 4)
    ):
        super().__init__()
        self.precursor_encoder = FloatEncoder(hidden_size)
        self.precursor_projection = MultiFeedForwardModule(
            input_size=hidden_size,
            hidden_size=intermediate_size,
            output_size=hidden_size,
            activation=activation,
            dropout=dropout,
            dropout_last_layer=False
        )
        
        self.peak_encoder = PeakEncoder(
            hidden_size,
            lambda_min,
            lambda_max
        )
        self.rope = FloatEncoder(
            hidden_size // n_head,
            scale=1,
            lambda_min=lambda_min,
            lambda_max=lambda_max
        )
        self.layers = nn.ModuleList(
            [Layer(
                n_head=n_head,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                dropout=dropout,
                activation=activation,
                post_norm=post_norm
            ) for _ in range(n_layer)]
        )
    
    def forward(
        self, 
        mz: torch.FloatTensor, 
        intensity: torch.FloatTensor, 
        attention_mask: Optional[torch.BoolTensor]=None
    ):
        device = mz.device
        batch_size = mz.shape[0]
        peak = self.peak_encoder(
            mz=mz[:, 1:],
            intensity=intensity[:, 1:]
        )
        precursor = self.precursor_encoder(mz[:, [0]])
        precursor = self.precursor_projection(precursor)

        spectrum = torch.concat([precursor, peak], dim=1)
        precursor_positions = torch.zeros(batch_size, 1, device=device)
        positions = torch.concat([precursor_positions, mz[:, 1:]], dim=1)
        pos_emb = self.rope.get_cos_sin_emb(positions)
        hidden_states = spectrum
        for layer in self.layers:
            layer_outputs: model_configs.LayerOutput = layer(
                hidden_states=hidden_states,
                pos_emb=pos_emb,
                attention_mask=attention_mask,
                past_key_value=None,
                cache_return_config=model_configs.EncoderOutputConfig(
                    return_hidden_states=False,
                    return_cache=False
                )
            )
            hidden_states = layer_outputs.last_hidden_states

        return hidden_states