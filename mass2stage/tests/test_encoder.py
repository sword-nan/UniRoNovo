# tests/test_cache.py
import math
import torch
import pytest

from mass2stage.model.components import Encoder, WordEmbeddings
from mass2stage.model.spectrum import SpectrumEncoder
import mass2stage.config.model as model_configs

def make_models(hidden_size=8, intermediate_size=32, dropout=0.1, n_head=2, n_layer=2):
    encoder_config = {
        "n_head": n_head,
        "n_layer": n_layer,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "dropout": dropout,
        "activation": "gelu",
        "post_norm": False
    }

    spectrum_encoder_config = {
        "n_head": n_head,
        "n_layer": n_layer,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "dropout": dropout,
        "activation": "gelu",
        "post_norm": True,
        "lambda_min": math.pow(10, -3),
        "lambda_max": math.pow(10, 4)
    }

    encoder = Encoder(**encoder_config)
    spectrum_encoder = SpectrumEncoder(**spectrum_encoder_config)
    word_embedding = WordEmbeddings(100, hidden_size, 0, dropout)

    encoder.eval()
    spectrum_encoder.eval()
    word_embedding.eval()
    return encoder, spectrum_encoder, word_embedding

@pytest.mark.parametrize("batch_size,src_len,tgt_len", [
    (1, 4, 3),
    (2, 4, 5),
    (2, 6, 7),
    (3, 8, 4),
    (5, 10, 10)
])
def test_cache(batch_size, src_len, tgt_len):
    torch.manual_seed(42)

    hidden_size = 8
    encoder, spectrum_encoder, word_embedding = make_models(hidden_size=hidden_size)

    # attention mask (随机 True/False，至少保证前面几个是 True)
    valid_length = torch.randint(1, src_len, (batch_size, ))
    attention_mask = torch.arange(0, src_len)[None, :] <= valid_length[:, None]

    # 随机造 source 输入
    mz = torch.randn(batch_size, src_len)
    intensity = torch.rand(batch_size, src_len)

    src_hidden_states = spectrum_encoder(
        mz=mz, 
        intensity=intensity, 
        attention_mask=attention_mask
    )
    batch_size = mz.shape[0]
    device = mz.device
    hidden_states = spectrum_encoder(mz, intensity, attention_mask)
    precursor_positions = torch.zeros(batch_size, 1, device=device)
    positions = torch.concat([precursor_positions, mz[:, 1:]], dim=1)
    spectrum_pos_emb = spectrum_encoder.rope.get_cos_sin_emb(positions)
    src_output = encoder.encode(
        src_hidden_states,
        spectrum_pos_emb,
        attention_mask=attention_mask,
        cache_return_config=model_configs.EncoderOutputConfig(
            return_cache=True,
            return_hidden_states=False
        )
    )
    assert torch.all(src_output.cache.cache_positions == 0)

    # 随机造 target token
    tgt_token = torch.randint(0, 100, (batch_size, tgt_len))
    tgt_hidden_states = word_embedding(tgt_token)

    hidden_states = torch.concat(
        [src_hidden_states, tgt_hidden_states],
        dim=1
    )
    causal_mask = torch.ones((tgt_len, tgt_len))
    causal_mask = torch.tril(causal_mask, diagonal=0).bool()
    causal_mask = causal_mask.repeat(batch_size, 1, 1)
    tgt_positions = torch.arange(tgt_len)[None, :].repeat(batch_size, 1)
    extend_attn_mask = attention_mask.unsqueeze(1).repeat(1, tgt_len, 1)
    # [batch, tgt, tgt + src]
    tgt_mask = torch.concat([extend_attn_mask, causal_mask], dim=2)
    extend_attn_mask =  attention_mask.unsqueeze(1).repeat(1, src_len, 1)
    src_mask = torch.concat(
        [extend_attn_mask, torch.zeros((batch_size, src_len, tgt_len)).bool()],
        dim=2
    )
    mask = torch.concat([src_mask, tgt_mask], dim=1)
    peptide_pos_emb = encoder.rope.get_cos_sin_emb(tgt_positions)
    pos_emb = (
        torch.concat([spectrum_pos_emb[0], peptide_pos_emb[0]], dim=1),
        torch.concat([spectrum_pos_emb[1], peptide_pos_emb[1]], dim=1)
    )
    # 直接输入全量的数据
    true_res = encoder.full_forward(
        hidden_states,
        positions,
        pos_emb,
        mask,
        model_configs.EncoderOutputConfig(
            return_cache=True
        )
    )

    # 全量 decode
    all_output = encoder.decode(
        tgt_hidden_states,
        src_output.cache.past_length,
        attention_mask,
        src_output.cache,
    )

    # 对比 full decode 和 cache decode
    for i, j in zip(range(tgt_len), range(src_len, src_len + tgt_len)):
        torch.testing.assert_close(
            true_res.last_hidden_states[:, j],
            all_output.last_hidden_states[:, i]
        )

    # 逐 token decode
    cache = src_output.cache
    for i in range(tgt_hidden_states.shape[1]):
        hidden_states = tgt_hidden_states[:, [i]]
        output = encoder.decode(
            hidden_states,
            src_output.cache.past_length,
            attention_mask,
            cache,
            cache_return_config=model_configs.EncoderOutputConfig(
                return_cache=True
            )
        )

        # 对比 step vs full decode
        torch.testing.assert_close(
            output.last_hidden_states,
            all_output.last_hidden_states[:, [i]],
            rtol=1e-4,
            atol=1e-5
        )
        assert output.cache.past_length == i + 1 + src_output.cache.past_length, f""
        torch.testing.assert_close(
            output.cache.cache_positions,
            src_output.cache.cache_positions + 1 + i,
        )
        # 更新 cache
        cache = output.cache