from dataclasses import dataclass

import torch
import torch.nn.functional as F
import einops
import numpy as np
from tqdm import tqdm

from mass2stage.data.dataloaders import DeNovoDataLoaderModule
from mass2stage.module.stage2 import Stage2
from mass2stage.tokenizer.peptide import PTMPeptideTokenizer, SOS, PAD, H2O, ISOTOPE, PROTON
import mass2stage.config.model as model_configs

"""
    B: batch_size
    S: beam_size
    L: vocab_size
"""

@dataclass
class Meta:
    # 每个 token 对应的质量
    idx2masses: torch.FloatTensor
    # 是否是氨基酸负 token
    is_aa_neg_token: torch.BoolTensor
    # 是否是 N -terminal token
    is_n_term_token: torch.BoolTensor
    # 是否是特殊 token
    is_special_token: torch.BoolTensor
    # 同位素偏移量
    isotope_offsets: torch.FloatTensor

RESULT_TYPE = np.dtype([("ground_truth", "U80"), ("prediction", "U80"), ("score", np.float32)])

def repeat_cache_for_beam(cache: model_configs.Cache, beam_size: int):
    new_kv_cache = []
    for kv in cache.kv_cache:
        new_kv = model_configs.KVCache(
            key=kv.key.repeat_interleave(
                beam_size,
                dim=0
            ).clone(),
            value=kv.value.repeat_interleave(
                beam_size,
                dim=0
            ).clone(),
        )
        new_kv_cache.append(new_kv)
    
    new_positions = cache.cache_positions.repeat_interleave(
            beam_size, 
            dim=0
        ).clone()

    return model_configs.Cache(
        kv_cache=new_kv_cache,
        cache_positions=new_positions
    )

def reorder_cache(cache: model_configs.Cache, new_order: torch.LongTensor):
    for kv in cache.kv_cache:
        kv.key = kv.key[new_order]
        kv.value = kv.value[new_order]
    
    cache.cache_positions = cache.cache_positions[new_order]

def _prepare_token_metadata(tokenizer: PTMPeptideTokenizer, device: torch.device | str, max_isotope: int = 1):
    vocab_size = tokenizer.vocab_size
    idx2masses = torch.zeros(vocab_size)
    for aa, mass in tokenizer.masses.items():
        idx2masses[tokenizer.vocab2idx[aa]] = mass
    
    is_aa_neg_token = torch.zeros(vocab_size, dtype=torch.bool)
    for aa, mass in tokenizer.masses.items():
        if mass < 0:
            is_aa_neg_token[tokenizer.vocab2idx[aa]] = True

    is_n_term_token = torch.zeros(vocab_size, dtype=torch.bool)
    for aa in tokenizer.masses:
        if aa.startswith(("+", "-")):
            is_n_term_token[tokenizer.vocab2idx[aa]] = True

    is_special_token = torch.zeros(vocab_size, dtype=torch.bool)
    for t in [SOS, PAD]:
        is_special_token[tokenizer.vocab2idx[t]] = True

    isotope_offsets = torch.tensor([i * ISOTOPE for i in range(max_isotope + 1)], dtype=torch.float32)

    return Meta(
        idx2masses=idx2masses.to(device),
        is_aa_neg_token=is_aa_neg_token.to(device),
        is_n_term_token=is_n_term_token.to(device),
        is_special_token=is_special_token.to(device),
        isotope_offsets=isotope_offsets.to(device),
    )

def _decode_step(module: Stage2, tokens_last, src_len, spectra_mask, cache, dtype):
    hidden_states = module.word_embedding(tokens_last).to(dtype)
    decoder_outputs = module.encoder.decode(
        hidden_states,
        src_len,
        spectra_mask,
        cache,
        model_configs.EncoderOutputConfig(
            return_cache=True,
            return_hidden_states=False
        ),
    )
    logits = module.head(decoder_outputs.last_hidden_states)[:, -1, :].float()
    return F.log_softmax(logits, dim=-1), decoder_outputs.cache

def _apply_quality_control(
    step: int,
    tokens: torch.LongTensor,
    tokenizer: PTMPeptideTokenizer,
    precursors: torch.FloatTensor,
    meta: Meta,
    mass_tolerance: float,
    min_peptide_len: int,
    finished: torch.BoolTensor,
    discarded: torch.BoolTensor,
):
    """
    tokens: [B, S, L]
    finished: [B*S, ]
    discarded: [B*S, ]

    针对反向生成 (C→N) 的质量控制逻辑。
    包括：
      1. PAD / STOP 判定
      2. N-terminal 修饰合法性检测（reverse 模式）
      3. 长度控制
      4. 质量误差筛选
      5. 支持负质量 token 检查
    """
    B, S, L = tokens.shape
    device = tokens.device
    flat_tokens = einops.rearrange(tokens, "B S L -> (B S) L")
    cur_tokens = flat_tokens[:, step]

    PAD_idx = tokenizer.vocab2idx[PAD]
    SOS_idx = tokenizer.vocab2idx[SOS]

    # ---------- (1) PAD / STOP ----------
    finished[:] = cur_tokens == SOS_idx
    discarded[:] = cur_tokens == PAD_idx

    # ---------- (2) N-terminal 修饰合法性检测 ----------
    if step > 2:
        is_n_term_token = meta.is_n_term_token
        BxS, L = flat_tokens.shape
        idx = torch.arange(BxS, device=device)

        # 当前 token 和前一 token 是否都是 N-terminal 修饰
        is_n_term_final = is_n_term_token[flat_tokens[idx, step]]
        is_n_term_prev = is_n_term_token[flat_tokens[idx, step - 1]]
        multiple_mods = is_n_term_final & is_n_term_prev

        # 计算 final_pos：已完成的 beam 用 step-1，否则用 step
        final_pos = torch.full((BxS,), step, device=device)
        final_pos[finished] = step - 1

        # mask: 仅在 final_pos 之前的 token 检查内部 N 端修饰
        mask = torch.arange(L, device=device)[None, :] < final_pos[:, None]
        internal_mods = (is_n_term_token[flat_tokens] & mask).any(dim=1)

        # 标记非法 beam
        discarded |= multiple_mods | internal_mods

    # ---------- (3) 长度限制 ----------
    if step < min_peptide_len:
        return finished, discarded, torch.zeros_like(finished)

    # ---------- (4) 质量控制 ----------
    idx2m = meta.idx2masses
    # print(f"idx2m: {idx2m}")
    precursor_charges = einops.repeat(precursors[:, 1], "B -> (B S)", S=S)
    precursor_mz = einops.repeat(precursors[:, 2], "B -> (B S)", S=S)
    isotope_offsets = meta.isotope_offsets

    # 当前肽段质量
    peptide_masses = idx2m[flat_tokens[:, 1 : step + 1]].sum(1) + H2O
    calc_mz = torch.where(precursor_charges > 0, (peptide_masses / precursor_charges) + PROTON, peptide_masses)

    # 异位素修正误差
    iso_shift = isotope_offsets[None, :] / precursor_charges[:, None]
    mass_errors = torch.abs((calc_mz[:, None] - (precursor_mz[:, None] - iso_shift)) / precursor_mz[:, None] * 1e6)
    fits_mass = (mass_errors < mass_tolerance).any(dim=1)

    # ---------- (5) 负质量 token 检查 ----------
    exceeds_mass = torch.zeros_like(finished, dtype=torch.bool)
    if not finished.all():
        neg_token_mask = meta.is_aa_neg_token
        neg_tokens = torch.arange(len(neg_token_mask), device=device)[neg_token_mask]
        for neg_token in neg_tokens:
            neg_masses = peptide_masses + idx2m[neg_token]
            neg_mz = torch.where(precursor_charges > 0, (neg_masses / precursor_charges) + PROTON, neg_masses)
            neg_errors = (
                (neg_mz[:, None] - (precursor_mz[:, None] - isotope_offsets / precursor_charges[:, None]))
                / precursor_mz[:, None]
                * 1e6
            )
            exceeds_mass |= ~finished & (neg_errors > mass_tolerance).all(dim=1)

    # ---------- beam_fits_precursor ----------
    peptide_len = step - finished.to(torch.long)  # 去掉 SOS
    beam_fits_precursor = finished & fits_mass & (peptide_len >= min_peptide_len)
    beam_fits_precursor |= exceeds_mass & fits_mass
    finished |= exceeds_mass
    
    return finished, discarded, beam_fits_precursor

def _finalize_results(
    tokens: torch.LongTensor,
    scores: torch.FloatTensor,
    beam_fits_precursor: torch.BoolTensor,
    tokenizer: PTMPeptideTokenizer,
    gd_tokens: torch.LongTensor
):
    # print(f"scores: {scores}")
    best_preds, best_scores = [], []
    scores = torch.exp(scores)
    # print(scores)
    scores[~beam_fits_precursor.view(scores.shape[0], scores.shape[1])] -= 1
    best_beam_ids = torch.argmax(scores, dim=1)
    # print(f"best_beam_ids: {best_beam_ids}")
    best_scores = scores[
        torch.arange(
            scores.size(0),
            device=scores.device
        ),
        best_beam_ids
    ]
    best_preds = tokens[
        torch.arange(
            tokens.size(0),
            device=tokens.device
        ),
        best_beam_ids
    ]
    # print(f"best_preds: {best_preds}")
    # print(f"best_scores: {best_scores}")
    pred_strs = tokenizer.detokenize_by_array(best_preds.cpu().numpy())
    true_strs = tokenizer.detokenize_by_array(gd_tokens.cpu().numpy())
    return np.array(list(zip(true_strs, pred_strs, best_scores)), dtype=RESULT_TYPE)

@torch.no_grad()
def beam_search_direct(
    module: Stage2,
    data_module: DeNovoDataLoaderModule,
    max_len: int,
    device: str,
    dtype: torch.dtype,
    desc: str,
    gradscaling_enabled: bool=True,
    num_beams: int=5,
    mass_tolerance: float=50.0,
    max_isotope: int=1,
    min_peptide_len: int=6,
):
    tokenizer = data_module.peptide_tokenizer
    meta = _prepare_token_metadata(tokenizer, device, max_isotope)
    # print(meta, tokenizer.idx2vocab)
    results = []

    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=gradscaling_enabled):
        for i, batch in enumerate(tqdm(data_module.test_dataloader(), desc=desc, dynamic_ncols=True)):
            spectra, precursors, spectra_mask, gd_peptide_tokens, _ = batch
            B = spectra.size(0)
            spectra = spectra.to(device=device, dtype=dtype)
            precursors = precursors.to(device)
            spectra_mask = spectra_mask.to(device)
            
            enc_out = module.encode_spectrum(
                spectra[..., 0],
                spectra[..., 1],
                spectra_mask,
                model_configs.EncoderOutputConfig(
                    return_cache=True,
                    return_hidden_states=False
                ),
            )
            src_len = enc_out.cache.past_length
            tokens = torch.full((B, 1), tokenizer.vocab2idx[SOS], dtype=torch.long, device=device)
            # 初始化获取第一步产生的 beam
            init_log_probs, init_cache = _decode_step(
                module,
                tokens,
                src_len,
                spectra_mask,
                enc_out.cache,
                dtype,
            )
            init_log_probs, init_tokens = torch.topk(init_log_probs, num_beams, dim=-1)
            cache = repeat_cache_for_beam(init_cache, num_beams)

            tokens = torch.full(
                (B, num_beams, max_len),
                tokenizer.vocab2idx[SOS],
                dtype=torch.long,
                device=device
            )
            tokens[:, :, 1] = init_tokens
            beam_scores = init_log_probs
            
            # 记录每条 beam 的有效生成长度
            seq_lengths = torch.ones(
                (B, num_beams),
                device=device,
                dtype=torch.long
            )
            finished = torch.zeros(
                (B * num_beams,),
                dtype=torch.bool,
                device=device
            )
            discarded = torch.zeros_like(finished)
            for step in range(2, max_len):
                # 取上一步 token
                last_tokens = einops.rearrange(tokens[:, :, step-1], "B S -> (B S) 1")
                # print(last_tokens.shape)
                log_probs, cache = _decode_step(
                    module,
                    last_tokens,
                    src_len,
                    einops.repeat(spectra_mask, "B L -> (B S) L", S=num_beams),
                    cache,
                    dtype,
                )

                # reshape 成 B S V
                log_probs = einops.rearrange(log_probs, "(B S) V -> B S V", B=B, S=num_beams)
                
                flat_finished = finished.view(B, num_beams)
                # 对已完成 beam 不再累加 log_prob
                # 赋值负无穷即可
                log_probs = log_probs.masked_fill(flat_finished[:, :, None], 0)
                total_scores = beam_scores.unsqueeze(-1) + log_probs
                # 长度增长
                seq_lengths[~flat_finished] += 1
                # top-k 选择
                flat = einops.rearrange(total_scores, "B S V -> B (S V)")
                # [B, S]
                flat = flat / seq_lengths.repeat_interleave(log_probs.shape[-1], dim=-1)
                topk_scores, topk_idx = torch.topk(flat, num_beams, dim=-1)
                # 确定 beam 以及 beam 内的 vocab 索引
                s_idx = topk_idx // log_probs.shape[-1]
                v_idx = topk_idx % log_probs.shape[-1]
                # 更新 token 序列
                # [B, S, V]
                tokens = tokens[torch.arange(B).unsqueeze(1), s_idx]
                tokens[:, :, step] = v_idx
                # top-k 同步重排
                seq_lengths = seq_lengths[torch.arange(B).unsqueeze(1), s_idx]
                # 更新还原 beam scores
                beam_scores = topk_scores * seq_lengths

                # 更新 cache 顺序
                indices = torch.arange(B, device=device).unsqueeze(1) * num_beams + s_idx
                new_order = indices.reshape(-1)
                finished = finished[new_order]
                discarded = discarded[new_order]
                reorder_cache(cache, new_order)
                
                # 更新 finished / discarded
                # beam_fits_precursor 表示已经结束但质量符合要求
                # 如果没有符合要求需要对其分数进行惩罚即 -1
                finished, discarded, beam_fits_precursor = _apply_quality_control(
                    step,
                    tokens,
                    tokenizer,
                    precursors,
                    meta,
                    mass_tolerance,
                    min_peptide_len,
                    finished,
                    discarded,
                )
                if finished.all():
                    break
            
            beam_scores = beam_scores / seq_lengths
            results.append(
                _finalize_results(
                    tokens,
                    beam_scores,
                    beam_fits_precursor,
                    tokenizer,
                    gd_peptide_tokens
                )
            )
    
    return np.concatenate(results, axis=0)