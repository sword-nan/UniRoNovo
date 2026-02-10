import math
from typing import Optional, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from mass2stage.config import model as model_configs

class SwiGLU(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.fc1(x)) * self.fc2(x)

def get_activations(activation: str, **kwargs):
    if activation == 'relu':
        return nn.ReLU()
    elif activation == 'selu':
        return nn.SELU()
    elif activation == 'gelu':
        return nn.GELU()
    elif activation == "silu":
        return nn.SiLU()
    elif activation == "swilu":
        return SwiGLU(**kwargs)
    else:
        raise ValueError(f"activation {activation} not in the expected set")

def prepare_for_scores(hidden_states: torch.Tensor, n_head: int, d_head: int):
    # [batch, seq_len, d]
    new_shape = hidden_states.shape[:-1] + (n_head, d_head)
    hidden_states = hidden_states.view(*new_shape)
    return hidden_states.permute(0, 2, 1, 3)

def recover_hidden_states(hidden_states: torch.Tensor):
    # n_head * head_size
    hidden_size = hidden_states.shape[1] * hidden_states.shape[-1]
    hidden_states = hidden_states.transpose(1, 2).contiguous()
    shapes = hidden_states.shape[:-2]
    hidden_states = hidden_states.view(*shapes, hidden_size)
    return hidden_states

def _apply_rotary_pos_emb(hidden_states: torch.Tensor, sinusoidal_pos: tuple[torch.Tensor, torch.Tensor]):
    cos_emb, sin_emb = sinusoidal_pos
    front, behind = hidden_states.chunk(2, dim=-1)
    if cos_emb.dim() == 3:
        cos_emb = cos_emb[:, None, :, :]
        sin_emb = sin_emb[:, None, :, :]
    rotated_front = front * cos_emb - behind * sin_emb
    # [batch_size, n_head, seq_len, d // 2]
    rotated_behind = behind * cos_emb + front * sin_emb
    # [batch_size, n_head, seq_len, d]
    outputs = torch.cat([rotated_front, rotated_behind], dim=-1)
    return outputs.to(hidden_states.dtype)

class FloatEncoder(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        scale: float=2 * math.pi,
        lambda_min: float=math.pow(10, -3),
        lambda_max: float=math.pow(10, 4)
    ):
        """
            如果仅表示正常的位置，则取:
            -   scale: 1
            -   lambda_min = 1
            -   lambda_max = 10000
        """
        super().__init__()
        if hidden_size % 2 != 0:
            raise ValueError(f"{self.__class__.__name__} requires even hidden_size")
        
        self.lambda_min = lambda_min
        self.lambda_max = lambda_max

        freq = lambda_max / lambda_min
        indices = torch.arange(0, hidden_size, 2)
        w = scale / lambda_min * torch.exp(
            -indices / (hidden_size - 2) * torch.log(torch.tensor(freq))
        )
        self.register_buffer("w", w)
    
    def get_cos_sin_emb(self, positions: torch.Tensor):
        if positions.dim() == 2:
            positions = positions.unsqueeze(-1)
        outputs = self.w * positions
        return outputs.cos(), outputs.sin()

    def forward(self, x: torch.Tensor):
        """
            Parameters:
            -   x: [batch, seq]
            Retuns:
            -   [batch, seq, hidden_size]
        """
        x = x[:, :, None]
        cos_emb, sin_emb = self.get_cos_sin_emb(x)
        return torch.cat([sin_emb, cos_emb], dim=-1)

class WordEmbeddings(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        pad_token_id: int,
        dropout: float
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size, padding_idx=pad_token_id)
        self.norm = nn.RMSNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, input_ids: torch.LongTensor):
        embeds = self.embedding(input_ids)
        embeds = self.norm(embeds)
        embeds = self.dropout(embeds)
        return embeds

class SelfAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        n_head: int,
        dropout: float
    ):
        super().__init__()
        if hidden_size % n_head != 0:
            raise ValueError(f"hidden_size must be divisible by n_head, but got {hidden_size} and {n_head}")

        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        self.dropout = dropout
        self.n_head = n_head
        self.hidden_size = hidden_size
        self.d_head = hidden_size // n_head

    def forward(
        self,
        hidden_states: torch.Tensor,
        pos_emb: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.BoolTensor]=None,
        past_key_value: Optional[model_configs.KVCache]=None,
        cache_return_config: model_configs.EncoderOutputConfig=model_configs.default_output_config
    ):
        """
            hidden_states: [batch, seq_len, hidden_size] 隐层状态
            attention_mask: [batch, seq_len] 注意力掩码,  True 表示可见, False 表示遮掩
            past_key_value: Key/Value Cache, 用于缓存之前的 Key/Value 状态, 避免重复计算
        """
        q = self.query(hidden_states)
        k = self.key(hidden_states)
        v = self.value(hidden_states)
        q = prepare_for_scores(q, self.n_head, self.d_head)
        k = prepare_for_scores(k, self.n_head, self.d_head)
        v = prepare_for_scores(v, self.n_head, self.d_head)
        q = _apply_rotary_pos_emb(q, pos_emb)
        k = _apply_rotary_pos_emb(k, pos_emb)
        if past_key_value is not None:
            k = torch.cat([past_key_value.key, k], dim=2)
            v = torch.cat([past_key_value.value, v], dim=2)
        
        if attention_mask is not None:
            if attention_mask.dim() == 2:
                attention_mask = attention_mask[:, None, None, :]
            elif attention_mask.dim() == 3:
                attention_mask = attention_mask[:, None, :, :]
        
        atten_output = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attention_mask,
            dropout_p=self.dropout if self.training else 0.0
        )
        atten_output = recover_hidden_states(atten_output)

        return model_configs.AttentionOutput(
            atten_output=atten_output,
            past_key_value=model_configs.KVCache(
                key=k,
                value=v,
            ) if cache_return_config.return_cache else None
        )

class CausalSelfAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        n_head: int,
        dropout: float
    ):
        super().__init__()
        if hidden_size % n_head != 0:
            raise ValueError(f"hidden_size must be divisible by n_head, but got {hidden_size} and {n_head}")

        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        self.dropout = dropout
        self.n_head = n_head
        self.hidden_size = hidden_size
        self.d_head = hidden_size // n_head

    def forward(
        self,
        hidden_states: torch.Tensor,
        pos_emb: tuple[torch.Tensor, torch.Tensor],
        past_key_value: Optional[model_configs.KVCache]=None,
        cache_return_config: model_configs.EncoderOutputConfig=model_configs.default_output_config
    ):
        """
            hidden_states: [batch, seq_len, hidden_size] 隐层状态
            attention_mask: [batch, seq_len] 注意力掩码,  True 表示可见, False 表示遮掩
            past_key_value: Key/Value Cache, 用于缓存之前的 Key/Value 状态, 避免重复计算
        """
        q = self.query(hidden_states)
        k = self.key(hidden_states)
        v = self.value(hidden_states)
        q = prepare_for_scores(q, self.n_head, self.d_head)
        k = prepare_for_scores(k, self.n_head, self.d_head)
        v = prepare_for_scores(v, self.n_head, self.d_head)
        q = _apply_rotary_pos_emb(q, pos_emb)
        k = _apply_rotary_pos_emb(k, pos_emb)
        if past_key_value is not None:
            k = torch.cat([past_key_value.key, k], dim=2)
            v = torch.cat([past_key_value.value, v], dim=2)
        
        # 推理时使用 kv cache 导致长度不一致
        is_causal = (q.size(-2) == k.size(-2))
        atten_output = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=is_causal, # 如果一直表示 True 则导致 1 * K 的矩阵中仅有最左上角的 token 可见
            dropout_p=self.dropout if self.training else 0.0
        )
        atten_output = recover_hidden_states(atten_output)

        return model_configs.AttentionOutput(
            atten_output=atten_output,
            past_key_value=model_configs.KVCache(
                key=k,
                value=v,
            ) if cache_return_config.return_cache else None
        )

class CrossAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        mem_hidden_size: int,
        n_head: int,
        dropout: float
    ):
        super().__init__()
        if hidden_size % n_head != 0:
            raise ValueError(f"hidden_size must be divisible by n_head, but got {hidden_size} and {n_head}")

        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(mem_hidden_size, hidden_size)
        self.value = nn.Linear(mem_hidden_size, hidden_size)
        self.dropout = dropout
        self.n_head = n_head
        self.hidden_size = hidden_size
        self.d_head = hidden_size // n_head

    def forward(
        self,
        hidden_states: torch.Tensor,
        mem_hidden_states: torch.Tensor,
        mem_attention_mask: Optional[torch.BoolTensor]=None,
    ):
        """
            hidden_states: [batch, seq_len, hidden_size] 隐层状态
            attention_mask: [batch, seq_len] 注意力掩码,  True 表示可见, False 表示遮掩
            past_key_value: Key/Value Cache, 用于缓存之前的 Key/Value 状态, 避免重复计算
        """
        q = self.query(hidden_states)
        k = self.key(mem_hidden_states)
        v = self.value(mem_hidden_states)
        q = prepare_for_scores(q, self.n_head, self.d_head)
        k = prepare_for_scores(k, self.n_head, self.d_head)
        v = prepare_for_scores(v, self.n_head, self.d_head)

        if mem_attention_mask is not None:
            if mem_attention_mask.dim() == 2:
                mem_attention_mask = mem_attention_mask[:, None, None, :]
            elif mem_attention_mask.dim() == 3:
                mem_attention_mask = mem_attention_mask[:, None, :, :]
        
        atten_output = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=mem_attention_mask,
            dropout_p=self.dropout if self.training else 0.0
        )
        atten_output = recover_hidden_states(atten_output)

        return model_configs.AttentionOutput(atten_output=atten_output)

class SelfOutput(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        dropout: float,
        post_norm: bool=True
    ):
        super().__init__()
        self.norm = nn.RMSNorm(hidden_size)
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout)
        if not post_norm:
            self.norm = nn.Identity()

    def forward(self, hidden_states: torch.Tensor, input_tensor: torch.Tensor):
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.norm(hidden_states + input_tensor)
        return hidden_states

class Attention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        n_head: int,
        dropout: float,
        is_causal: bool=False,
        mem_hidden_size: Optional[int]=None,
        post_norm: bool=True
    ):
        super().__init__()
        self.is_cross_attention = mem_hidden_size is not None
        self.is_causal = is_causal
        self.norm = nn.RMSNorm(hidden_size)
        if post_norm:
            self.norm = nn.Identity()

        self.attention = SelfAttention(
            hidden_size,
            n_head,
            dropout
        )

        if is_causal:
            self.attention = CausalSelfAttention(
                hidden_size,
                n_head,
                dropout
            )
        
        if self.is_cross_attention:
            self.attention = CrossAttention(
                hidden_size,
                mem_hidden_size,
                n_head,
                dropout
            )
        
        self.output = SelfOutput(
            hidden_size,
            dropout,
            post_norm
        )
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        pos_emb: tuple[torch.Tensor, torch.Tensor]=None,
        mem_hidden_states: Optional[torch.FloatTensor]=None,
        mem_attention_mask: Optional[torch.BoolTensor]=None,
        attention_mask: Optional[torch.BoolTensor]=None,
        past_key_value: Optional[model_configs.KVCache]=None,
        cache_return_config: model_configs.EncoderOutputConfig=model_configs.default_output_config
    ):
        hidden_states = self.norm(hidden_states)
        if self.is_cross_attention:
            attention_outputs: model_configs.AttentionOutput = self.attention(
                hidden_states=hidden_states,
                mem_hidden_states=mem_hidden_states,
                mem_attention_mask=mem_attention_mask
            )
        else:
            if self.is_causal:
                attention_outputs: model_configs.AttentionOutput = self.attention(
                    hidden_states=hidden_states,
                    pos_emb=pos_emb,
                    past_key_value=past_key_value,
                    cache_return_config=cache_return_config
                )
            else:
                attention_outputs: model_configs.AttentionOutput = self.attention(
                    hidden_states=hidden_states,
                    pos_emb=pos_emb,
                    attention_mask=attention_mask,
                    past_key_value=past_key_value,
                    cache_return_config=cache_return_config
                )
        
        output = attention_outputs.atten_output
        output = self.output(output, hidden_states)

        return model_configs.AttentionOutput(
            atten_output=output,
            past_key_value=attention_outputs.past_key_value
        )

class Intermediate(nn.Module):
    def __init__(
        self, 
        hidden_size: int,
        intermediate_size: int,
        activation: Literal["relu", "selu", "gelu", "silu", "swilu"]="swilu",
        post_norm: bool=True
    ):
        super().__init__()
        self.dense = nn.Linear(hidden_size, intermediate_size)
        self._activation = get_activations(activation, hidden_size=intermediate_size)
        self.norm = nn.RMSNorm(hidden_size)
        if post_norm:
            self.norm = nn.Identity()

    def forward(self, hidden_states: torch.Tensor):
        hidden_states = self.norm(hidden_states)
        hidden_states = self.dense(hidden_states)
        hidden_states = self._activation(hidden_states)
        return hidden_states

class Output(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        dropout: float,
        post_norm: bool=True
    ):
        super().__init__()
        self.dense = nn.Linear(intermediate_size, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.RMSNorm(hidden_size)
        if not post_norm:
            self.norm = nn.Identity()

    def forward(self, hidden_states: torch.Tensor, input_tensor: torch.Tensor):
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.norm(hidden_states + input_tensor)
        return hidden_states

class FFN(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        dropout: float,
        activation: Literal["relu", "selu", "gelu", "silu", "swilu"]="swilu",
        post_norm: bool=True
    ):
        super().__init__()
        self.intermediate = Intermediate(
            hidden_size,
            intermediate_size,
            activation,
            post_norm
        )
        self.output = Output(
            hidden_size,
            intermediate_size,
            dropout,
            post_norm
        )
    
    def forward(self, hidden_states: torch.Tensor):
        intermediate_states = self.intermediate(hidden_states)
        output = self.output(intermediate_states, hidden_states)
        return output

class Layer(nn.Module):
    def __init__(
        self,
        n_head: int,
        hidden_size: int,
        intermediate_size: int,
        dropout: float,
        is_causal: bool=False,
        mem_hidden_size: Optional[int]=None,
        activation: Literal["relu", "selu", "gelu", "silu", "swilu"]="swilu",
        post_norm: bool=True
    ):
        super().__init__()
        self.self_attention = Attention(
            hidden_size,
            n_head,
            dropout,
            is_causal=is_causal,
            post_norm=post_norm
        )
        self.has_cross_attention = mem_hidden_size is not None
        if self.has_cross_attention:
            self.cross_attention = Attention(
                hidden_size,
                n_head,
                dropout,
                mem_hidden_size=mem_hidden_size
            )

        self.ffn = FFN(
            hidden_size,
            intermediate_size,
            dropout,
            activation,
            post_norm
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        pos_emb: tuple[torch.Tensor, torch.Tensor],
        mem_hidden_states: Optional[torch.FloatTensor]=None,
        attention_mask: Optional[torch.BoolTensor]=None,
        mem_attention_mask: Optional[torch.BoolTensor]=None,
        past_key_value: Optional[model_configs.KVCache]=None,
        cache_return_config: model_configs.EncoderOutputConfig=model_configs.default_output_config
    ):
        self_attention_outputs: model_configs.AttentionOutput = self.self_attention(
            hidden_states=hidden_states,
            pos_emb=pos_emb,
            attention_mask=attention_mask,
            past_key_value=past_key_value,
            cache_return_config=cache_return_config
        )
        hidden_states = self_attention_outputs.atten_output
        if self.has_cross_attention:
            cross_attention_outputs: model_configs.AttentionOutput = self.cross_attention(
                hidden_states=self_attention_outputs.atten_output,
                mem_hidden_states=mem_hidden_states,
                mem_attention_mask=mem_attention_mask
            )
            hidden_states = cross_attention_outputs.atten_output
        
        hidden_states = self.ffn(hidden_states)
        
        return model_configs.LayerOutput(
            last_hidden_states=hidden_states,
            past_key_value=self_attention_outputs.past_key_value
        )

class Encoder(nn.Module):
    def __init__(
        self,
        n_head: int,
        n_layer: int,
        hidden_size: int,
        intermediate_size: int,
        dropout: float,
        is_causal: bool=False,
        mem_hidden_size: Optional[int]=None,
        activation: Literal["relu", "selu", "gelu", "silu", "swilu"]="swilu",
        post_norm: bool=True
    ):
        super().__init__()
        self.rope = FloatEncoder(
            hidden_size // n_head,
            1,
            1,
            10000
        )
        self.layers = nn.ModuleList(
            Layer(
                n_head=n_head,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                dropout=dropout,
                mem_hidden_size=mem_hidden_size,
                is_causal=is_causal,
                activation=activation,
                post_norm=post_norm
            ) for _ in range(n_layer)
        )

    @property
    def device(self):
        return next(self.parameters()).device

    def _forward_layers(
        self,
        hidden_states: torch.Tensor,
        pos_emb: torch.Tensor,
        mem_hidden_states: Optional[torch.Tensor]=None,
        attention_mask: Optional[torch.Tensor]=None,
        mem_attention_mask: Optional[torch.BoolTensor]=None,
        cache: Optional[model_configs.Cache]=None,
        cache_return_config: model_configs.EncoderOutputConfig=model_configs.default_output_config,
    ):
        key_values_cache = []
        all_hidden_states = []
        for idx, layer in enumerate(self.layers):
            layer_outputs: model_configs.LayerOutput = layer(
                hidden_states=hidden_states,
                pos_emb=pos_emb,
                mem_hidden_states=mem_hidden_states,
                attention_mask=attention_mask,
                mem_attention_mask=mem_attention_mask,
                past_key_value=cache.kv_cache[idx] if cache is not None else None,
                cache_return_config=cache_return_config
            )
            hidden_states = layer_outputs.last_hidden_states
            if cache_return_config.return_cache:
                key_values_cache.append(layer_outputs.past_key_value)
            if cache_return_config.return_hidden_states:
                all_hidden_states.append(hidden_states)
        
        return hidden_states, all_hidden_states, key_values_cache

    def forward(
        self,
        hidden_states: torch.Tensor,
        mem_hidden_states: Optional[torch.Tensor]=None,
        attention_mask: Optional[torch.BoolTensor]=None,
        mem_attention_mask: Optional[torch.BoolTensor]=None,
        cache: Optional[model_configs.Cache]=None,
        cache_return_config: model_configs.EncoderOutputConfig=model_configs.default_output_config
    ):
        batch_size, seq_len = hidden_states.shape[:2]
        device = hidden_states.device
        # --- 位置编码 ---
        if cache is not None and cache.cache_positions is not None:
            start_positions = cache.cache_positions  # (batch_size,)
        else:
            past_length = cache.past_length if cache is not None else 0
            start_positions = torch.full((batch_size,), past_length, device=device, dtype=torch.long)

        arange = torch.arange(seq_len, device=device)
        positions = start_positions[:, None] + arange[None, :]   # (batch_size, seq_len)
        pos_emb = self.rope.get_cos_sin_emb(positions)

        hidden_states, all_hidden_states, key_values_cache = self._forward_layers(
            hidden_states,
            pos_emb,
            mem_hidden_states,
            attention_mask,
            mem_attention_mask,
            cache,
            cache_return_config
        )

        return model_configs.EncoderOutput(
            last_hidden_states=hidden_states,
            hidden_states=all_hidden_states if cache_return_config.return_hidden_states else None,
            cache=model_configs.Cache(
                kv_cache=key_values_cache,
                cache_positions=start_positions + seq_len
            ) if cache_return_config.return_cache else None
        )

class LMHead(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        vocab_size: int,
        activation: Literal["relu", "selu", "gelu", "silu"]="selu"
    ):
        super().__init__()
        self.dense = nn.Linear(hidden_size, hidden_size)
        self._activation = get_activations(activation)
        self.layer_norm = nn.RMSNorm(hidden_size)
        self.decoder = nn.Linear(hidden_size, vocab_size, bias=False)
        self.bias = nn.Parameter(torch.zeros(vocab_size))
        self.decoder.bias = self.bias

    def forward(self, hidden_states: torch.Tensor):
        hidden_states = self.dense(hidden_states)
        hidden_states = self._activation(hidden_states)
        hidden_states = self.layer_norm(hidden_states)
        logits = self.decoder(hidden_states)
        return logits