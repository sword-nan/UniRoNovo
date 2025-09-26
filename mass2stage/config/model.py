from typing import Optional
from dataclasses import dataclass

import torch

@dataclass
class KVCache:
    key: torch.Tensor # [batch, n_head, seq, d_head]
    value: torch.Tensor # [batch, n_head, seq, d_head]
    
    def past_length(self):
        return self.key.shape[2]

    def update(self, key: torch.Tensor, value: torch.Tensor):
        self.key = torch.concat([self.key, key], dim=2)
        self.value = torch.concat([self.value, value], dim=2)

@dataclass
class AttentionOutput:
    atten_output: torch.Tensor
    atten_score: torch.Tensor=None
    past_key_value: Optional[KVCache]=None

@dataclass
class LayerOutput:
    last_hidden_states: torch.Tensor
    past_key_value: Optional[KVCache]=None

@dataclass
class Cache:
    kv_cache: list[KVCache]
    # 如果只是单批次生成即无 padding，则不需要使用 cache_positions
    # 仅 cache.past_length() + 1 开始
    cache_positions: Optional[torch.LongTensor]=None # [batch, ] 标识当前的 token 所在的位置 (防止前面有 padding 导致 position 不对)
    
    @property
    def past_length(self):
        return self.kv_cache[0].past_length()

    def get_ith(self, idx: int):
        return self.kv_cache[idx]
    
    def update_cache_positions(self):
        self.cache_positions += 1
    
    def update(self, keys: list[torch.Tensor], values: list[torch.Tensor]):
        for kv_cache, key, value in zip(self.kv_cache, keys, values):
            kv_cache.update(key, value)

@dataclass
class EncoderOutputConfig:
    return_hidden_states: bool=False
    return_cache: bool = False

@dataclass
class EncoderOutput:
    last_hidden_states: torch.Tensor
    hidden_states: list[torch.Tensor]
    cache: Optional[Cache]=None

default_output_config = EncoderOutputConfig()