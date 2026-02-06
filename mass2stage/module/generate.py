from dataclasses import dataclass

import torch
import torch.nn.functional as F
import einops
import numpy as np
from tqdm import tqdm

from mass2stage.data.dataloaders import DeNovoDataLoaderModule
from mass2stage.config.predict import BeamSearchConfig
from mass2stage.module.stage2 import Stage2
from mass2stage.module.unideid import UniDeID
from mass2stage.tokenizer.peptide import PTMPeptideTokenizer, SOS, PAD, H2O, ISOTOPE, PROTON
import mass2stage.config.model as model_configs

"""
    B: batch_size
    S: beam_size
    T: max_len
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

@dataclass
class Current:
    # [B, S, T]
    tokens: torch.LongTensor
    # [B, S, T, L]
    scores: torch.FloatTensor
    # [B, S]
    cumsum_scores: torch.FloatTensor
    # 
    cache: model_configs.Cache

    def set_cache(self, cache: model_configs.Cache):
        self.cache = cache

@dataclass
class History:
    # [B, S, T, T]
    tokens: torch.LongTensor
    # [B, S, T]
    scores: torch.FloatTensor

@dataclass
class BeamFlag:
    # [B * S]
    active: torch.BoolTensor
    # [B * S]
    finished: torch.BoolTensor
    # [B * S]
    discarded: torch.BoolTensor
    # [B * S]
    fits: torch.BoolTensor

    def reset(self):
        self.finished.zero_()
        self.discarded.zero_()
        self.fits.zero_()

@dataclass
class Size:
    batch_size: int
    beam_size: int
    min_len: int
    max_len: int
    vocab_size: int
    mass_tolerance: float

@dataclass
class SpecialTokens:
    sos: int
    pad: int

@dataclass
class State:
    size: Size
    special_tokens: SpecialTokens
    current: Current
    history: History
    beam_flag: BeamFlag

RESULT_TYPE = np.dtype([("ground_truth", "U80"), ("prediction", "U80"), ("score", np.float32)])

def repeat_cache_for_beam(cache: model_configs.Cache, beam_size: int):
    if beam_size <= 0:
        raise ValueError("beam_size must be > 0")
    
    new_kv_cache: list[model_configs.KVCache] = []
    for i, kv in enumerate(cache.kv_cache):
        if kv.key.size(0) != kv.value.size(0):
            raise ValueError(f"kv.key and kv.value batch dim mismatch at layer {i}")
        
        # repeat_interleave then clone to avoid sharing memory between beams
        new_kv = model_configs.KVCache(
            key=kv.key.repeat_interleave(
                beam_size,
                dim=0
            ).clone(),
            value=kv.value.repeat_interleave(
                beam_size,
                dim=0
            ).clone()
        )
        new_kv_cache.append(new_kv)

    # repeat positions as well and clone
    new_positions = cache.cache_positions.repeat_interleave(
        beam_size,
        dim=0
    ).clone()

    return model_configs.Cache(
        kv_cache=new_kv_cache,
        cache_positions=new_positions
    )

def reorder_cache(cache: model_configs.Cache, new_order: torch.LongTensor):
    if new_order.dim() != 1:
        raise ValueError("new_order must be a 1D LongTensor")
    
    for kv in cache.kv_cache:
        device = kv.key.device
        idx = new_order.to(device)
        kv.key = torch.index_select(kv.key, 0, idx).clone()
        kv.value = torch.index_select(kv.value, 0, idx).clone()
    
    device = cache.cache_positions.device
    idx = new_order.to(device)
    cache.cache_positions = torch.index_select(cache.cache_positions, 0, idx).clone()

def _prepare_token_metadata(
    tokenizer: PTMPeptideTokenizer,
    dtype: torch.dtype,
    device: torch.device | str,
    max_isotope: int=1
):
    vocab_size = tokenizer.vocab_size
    # 氨基酸的质量数
    # idx -> mass
    idx2masses = torch.zeros(vocab_size)
    for aa, mass in tokenizer.masses.items():
        idx2masses[tokenizer.vocab2idx[aa]] = mass
    # 是否是负质量数
    is_aa_neg_token = torch.zeros(vocab_size, dtype=torch.bool)
    for aa, mass in tokenizer.masses.items():
        if mass < 0:
            is_aa_neg_token[tokenizer.vocab2idx[aa]] = True
    # 是否是 N 端的 token
    is_n_term_token = torch.zeros(vocab_size, dtype=torch.bool)
    for aa in tokenizer.masses:
        if aa.startswith(("+", "-")):
            is_n_term_token[tokenizer.vocab2idx[aa]] = True
    # 是否是 SOS 和 PAD token
    is_special_token = torch.zeros(vocab_size, dtype=torch.bool)
    for t in [SOS, PAD]:
        is_special_token[tokenizer.vocab2idx[t]] = True
    
    # 同位素偏移量 (1, ..., max_isotope) 最大容忍数
    isotope_offsets = torch.tensor([i * ISOTOPE for i in range(max_isotope + 1)], dtype=dtype)

    return Meta(
        idx2masses=idx2masses.to(device),
        is_aa_neg_token=is_aa_neg_token.to(device),
        is_n_term_token=is_n_term_token.to(device),
        is_special_token=is_special_token.to(device),
        isotope_offsets=isotope_offsets.to(device),
    )

def _prepare_current_info(
    B: int, S: int, T: int, L: int,
    dtype: torch.dtype,
    device: torch.device | str,
    pad_token: int,
    sos_token: int,
):
    tokens = torch.full(
        (B, S, T),
        fill_value=pad_token,
        dtype=torch.long,
        device=device
    )
    tokens[:, :, 0] = sos_token

    scores = torch.full(
        (B, S, T, L),
        fill_value=float("-inf"),
        device=device,
        dtype=dtype
    )
    scores[:, :, 0, :] = 0.0

    cumsum_scores = torch.zeros(
        (B, S),
        device=device,
        dtype=dtype
    )

    return Current(
        tokens=tokens,
        scores=scores,
        cumsum_scores=cumsum_scores,
        cache=None
    )

def _prepare_history_info(
    B: int, S: int, T: int,
    dtype: torch.dtype,
    device: torch.device | str,
    pad_token: int
):
    tokens = torch.full(
        (B, S, T, T),
        fill_value=pad_token,
        dtype=torch.long,
        device=device
    )
    scores = torch.full(
        (B, S, T),
        fill_value=-2.0,
        device=device,
        dtype=dtype
    )

    return History(
        tokens=tokens,
        scores=scores,
    )

def _prepare_beamflag(
    B: int, S: int,
    device: torch.device | str
):
    return BeamFlag(
        active=torch.ones(B * S, dtype=torch.bool, device=device),
        finished=torch.zeros(B * S, dtype=torch.bool, device=device),
        discarded=torch.zeros(B * S, dtype=torch.bool, device=device),
        fits=torch.zeros(B * S, dtype=torch.bool, device=device),
    )

def _prepare_state(
    B: int, S: int, T: int, L: int,
    mass_tolerance: float, min_len: int,
    dtype: torch.dtype,
    device: torch.device | str,
    pad_token: int,
    sos_token: int,
):
    history = _prepare_history_info(
        B, S, T, dtype,
        device=device,
        pad_token=pad_token
    )
    current = _prepare_current_info(
        B, S, T, L,
        dtype,
        device=device,
        pad_token=pad_token,
        sos_token=sos_token
    )
    beam_flag = _prepare_beamflag(B, S, device)
    size = Size(
        B,
        S,
        min_len,
        T,
        L,
        mass_tolerance
    )

    return State(
        history=history,
        current=current,
        beam_flag=beam_flag,
        size=size,
        special_tokens=SpecialTokens(
            sos_token,
            pad_token
        ),
    )

def _decode_step(module: Stage2 | UniDeID, tokens_last, src_len, spectra_mask, cache: model_configs.Cache, dtype):
    if isinstance(module, UniDeID):
        positions = cache.cache_positions
        if positions.dim() == 1:
            positions = positions.unsqueeze(-1)
        hidden_states = module.word_embedding(tokens_last, positions).to(dtype)
    else:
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
    if isinstance(module, Stage2):
        logits = module.head(decoder_outputs.last_hidden_states)[:, -1, :].float()
    else:
        logits = module.denovo_head(decoder_outputs.last_hidden_states)[:, -1, :].float()
    
    return F.log_softmax(logits, dim=-1), decoder_outputs.cache

def _apply_quality_control(
    step: int,
    meta: Meta,
    state: State,
    precursors: torch.FloatTensor
):
    """针对反向生成 (C→N) 的质量控制逻辑"""
    min_peptide_len = state.size.min_len
    mass_tolerance = state.size.mass_tolerance
    device = precursors.device
    flat_tokens = einops.rearrange(state.current.tokens, "B S T -> (B S) T")
    cur_tokens = flat_tokens[:, step]

    # 重置
    state.beam_flag.reset()

    # 检测 beam 的活跃状态
    state.beam_flag.finished = cur_tokens == state.special_tokens.sos
    state.beam_flag.discarded = cur_tokens == state.special_tokens.pad

    # ---------- N-terminal 修饰合法性检测 ----------
    if step > 2:
        is_n_term_token = meta.is_n_term_token
        BxS = state.size.batch_size * state.size.beam_size
        idx = torch.arange(BxS, device=device)
        
        # 当前 token 和前一 token 是否都是 N-terminal 修饰
        is_n_term_final = is_n_term_token[flat_tokens[idx, step]]
        is_n_term_prev = is_n_term_token[flat_tokens[idx, step - 1]]
        multiple_mods = is_n_term_final & is_n_term_prev

        # 计算 final_pos：已完成的 beam 用 step-1，否则用 step
        final_pos = torch.full((BxS,), step, device=device)
        final_pos[state.beam_flag.finished] = step - 1

        # mask: 仅在 final_pos 之前的 token 检查内部 N 端修饰
        # [B * S, T]
        mask = torch.arange(state.size.max_len, device=device)[None, :] < final_pos[:, None]
        internal_mods = (is_n_term_token[flat_tokens] & mask).any(dim=1)

        # 标记非法 beam
        state.beam_flag.discarded |= multiple_mods | internal_mods

    if step < 2:
        return

    # ---------- 质量控制 ----------
    idx2m = meta.idx2masses
    # [B * S, step]
    pred_tokens = flat_tokens[:, 1:step + 1]
    current_length = step - state.beam_flag.finished.to(torch.long)
    isotope_offsets = meta.isotope_offsets

    # 当前肽段质量
    # [B * S, ]
    peptide_masses = idx2m[pred_tokens].sum(dim=1) + H2O
    precursor_charges = precursors[:, 1].to(torch.long)
    calc_mz = torch.where(
        precursor_charges > 0,
        (peptide_masses / precursor_charges) + PROTON,
        peptide_masses
    )
    precursor_mz = precursors[:, 2]

    # 异位素修正误差
    # [B * S, n_isoshift]
    iso_shift = isotope_offsets[None, :] / precursor_charges[:, None]
    # [B * S]
    mass_errors = torch.abs((calc_mz[:, None] - (precursor_mz[:, None] - iso_shift)) / precursor_mz[:, None] * 1e6)
    fits_mass = (mass_errors < mass_tolerance).any(dim=1)
    
    # ---------- 负质量 token 检查 ----------
    exceeds_mass = torch.zeros_like(state.beam_flag.finished, dtype=torch.bool)
    if not state.beam_flag.finished.all():
        neg_token_mask = meta.is_aa_neg_token
        neg_tokens = torch.arange(state.size.vocab_size, device=device)[neg_token_mask]
        for neg_token in neg_tokens:
            neg_masses = peptide_masses + idx2m[neg_token]
            neg_mz = torch.where(precursor_charges > 0, (neg_masses / precursor_charges) + PROTON, neg_masses)
            neg_errors = (
                (neg_mz[:, None] - (precursor_mz[:, None] - iso_shift))
                / precursor_mz[:, None]
                * 1e6
            )
            exceeds_mass |= ~state.beam_flag.finished & (neg_errors > mass_tolerance).all(dim=1)

    # ---------- beam_fits_precursor ----------
    state.beam_flag.fits = state.beam_flag.finished & fits_mass & (current_length >= min_peptide_len)
    state.beam_flag.discarded |= state.beam_flag.finished & (current_length < min_peptide_len)
    state.beam_flag.finished |= exceeds_mass
    state.beam_flag.fits |= exceeds_mass

def _finalize_results(
    state: State,
    tokenizer: PTMPeptideTokenizer,
    gd_tokens: torch.LongTensor
):
    flat_scores = einops.rearrange(state.history.scores, "B S T -> B (S T)")
    # 本质是 [B, S, T, T], 但是 rearrange 要求字符不同
    flat_tokens = einops.rearrange(state.history.tokens, "B S T L -> B (S T) L")
    max_data = torch.max(flat_scores, dim=-1)
    top1_scores, col = max_data.values, max_data.indices
    row = torch.arange(state.size.batch_size)
    best_preds = flat_tokens[row, col, :]
    pred_strs = tokenizer.detokenize_by_array(best_preds.cpu().numpy())
    true_strs = tokenizer.detokenize_by_array(gd_tokens.cpu().numpy())
    return np.array(list(zip(true_strs, pred_strs, top1_scores)), dtype=RESULT_TYPE)

def is_done(beam_flag: BeamFlag):
    return not beam_flag.active.any()

def update_beamflag(beam_flag: BeamFlag):
    beam_flag.finished |= beam_flag.discarded
    beam_flag.active = ~beam_flag.finished

def init_state(
    logprobs: torch.FloatTensor,
    state: State,
    meta: Meta,
    cache: model_configs.Cache,
    precursors: torch.FloatTensor,
):
    step = 1
    state.current.set_cache(cache)
    state.current.scores[:, :, step, :] = einops.repeat(logprobs, "B L -> B S L", S=state.size.beam_size)
    topk_scores, topk_idx = torch.topk(logprobs, k=state.size.beam_size, dim=-1)
    # [B, S]
    v_idx = topk_idx
    state.current.tokens[:, :, step] = v_idx
    state.current.cumsum_scores = topk_scores
    _apply_quality_control(
        step,
        meta,
        state,
        precursors
    )
    write_to_history(
        step,
        state.history,
        state.size,
        state.current,
        state.beam_flag,
        state.special_tokens
    )
    update_beamflag(state.beam_flag)

def write_to_history(
    step: int,
    history: History,
    size: Size,
    current: Current,
    beam_flag: BeamFlag,
    special_tokens: SpecialTokens
):
    flat_tokens = einops.repeat(current.tokens, "B S L -> (B S) L")
    # 已经完成的 beam 且未弃用
    written_idx = beam_flag.finished & ~beam_flag.discarded
    if not written_idx.any():
        return

    indices = written_idx.nonzero(as_tuple=True)[0]
    row = indices // size.beam_size
    col = indices % size.beam_size
    mean_scores = current.cumsum_scores[row, col] / step
    exp_scores = torch.exp(mean_scores)
    fits_scores = torch.where(beam_flag.fits[indices], exp_scores, exp_scores - 1)
    written_tokens = flat_tokens[indices]
    if step + 1 < size.max_len:
        written_tokens[:, step + 1] = special_tokens.sos
    
    history.tokens[row, col, step, :] = written_tokens
    history.scores[row, col, step] = fits_scores

def update_beams(
    step: int,
    size: Size,
    current: Current,
):
    device = current.scores.device
    flat_cursum_scores = einops.repeat(
        current.cumsum_scores,
        "B S -> B S V",
        V=size.vocab_size
    )
    flat_cursum_scores = flat_cursum_scores + current.scores[:, :, step, :]
    
    cursum_scores = einops.rearrange(
        flat_cursum_scores,
        "B S V -> B (S V)"
    )
    topk_scores, topk_idx = torch.topk(
        cursum_scores,
        k=size.beam_size,
        dim=-1
    )
    # [B, S]
    row = topk_idx // size.vocab_size
    col = topk_idx % size.vocab_size
    # 根据 topk_idx 对 current_tokens 进行重排
    row = einops.rearrange(row, "B S -> (B S)")
    b_idx = einops.repeat(
        torch.arange(size.batch_size, device=device),
        "B -> (B S)",
        S=size.beam_size
    )
    batch_offsets = b_idx * size.beam_size
    current.tokens[:, :, :step] = einops.rearrange(
        current.tokens[b_idx, row, : step], # [B * S, L]
        "(B S) L -> B S L",
        S=size.beam_size
    )
    current.tokens[:, :, step] = col
    current.cumsum_scores = topk_scores

    reorder_cache(
        current.cache,
        batch_offsets + row
    )

def update_state(
    step: int,
    state: State,
    meta: Meta,
    cache: model_configs.Cache,
    active_score: torch.FloatTensor,
    precursors: torch.FloatTensor
):
    active_idx = state.beam_flag.active.nonzero(as_tuple=True)[0]
    row = active_idx // state.size.beam_size
    col = active_idx % state.size.beam_size
    state.current.scores[row, col, step, :] = active_score
    state.current.set_cache(cache)

    update_beams(
        step,
        state.size,
        state.current
    )

    _apply_quality_control(
        step,
        meta,
        state,
        precursors
    )

    write_to_history(
        step,
        state.history,
        state.size,
        state.current,
        state.beam_flag,
        state.special_tokens
    )

    update_beamflag(state.beam_flag)

@torch.no_grad()
def beam_search_direct(
    module: Stage2 | UniDeID,
    data_module: DeNovoDataLoaderModule,
    device: str,
    desc: str,
    beamsearch_config: BeamSearchConfig,
    dtype: torch.dtype=torch.float32
):
    tokenizer = data_module.peptide_tokenizer
    meta = _prepare_token_metadata(
        tokenizer,
        dtype,
        device,
        beamsearch_config.max_isotope
    )
    results = []
    S, T, L = beamsearch_config.num_beams, beamsearch_config.max_len, tokenizer.vocab_size
    sos_token = tokenizer.vocab2idx[SOS]
    pad_token = tokenizer.vocab2idx[PAD]
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=beamsearch_config.gradscaling_enabled):
        for _, batch in enumerate(tqdm(data_module.test_dataloader(), desc=desc, dynamic_ncols=True)):
            # ------- 初始化 -------
            spectra, precursors, spectra_mask, gd_peptide_tokens, _ = batch
            B = spectra.size(0)
            spectra = spectra.to(device=device, dtype=dtype)
            precursors = precursors.to(device, dtype=dtype)
            precursors = einops.repeat(
                precursors,
                "B L -> (B S) L",
                S=beamsearch_config.num_beams
            )
            spectra_mask = spectra_mask.to(device)
            if isinstance(module, Stage2):
                enc_out = module.encode_spectrum(
                    spectra[..., 0],
                    spectra[..., 1],
                    spectra_mask,
                    model_configs.EncoderOutputConfig(
                        return_cache=True,
                        return_hidden_states=False
                    ),
                )
            else:
                spectrum_outputs = module.encode_spectrum(
                    spectra[..., 0],
                    spectra[..., 1],
                    spectra_mask
                )
                spectra_hidden_states = module.mlp(spectrum_outputs.last_hidden_states)
                enc_out = module.encode_aligned_spectrum(
                    spectra[..., 0],
                    spectra_hidden_states,
                    spectra_mask,
                    model_configs.EncoderOutputConfig(
                        return_cache=True,
                        return_hidden_states=False
                )
            )
            
            src_len = enc_out.cache.past_length

            # 状态信息
            state = _prepare_state(
                B, S, T, L,
                beamsearch_config.mass_tolerance,
                beamsearch_config.min_len,
                dtype, device,
                pad_token, sos_token 
            )

            sos_tokens = torch.full(
                (B, 1),
                sos_token,
                dtype=torch.long, device=device
            )
            # 初始化获取第一步产生的 beam
            # [B, L]
            init_log_probs, initial_cache = _decode_step(
                module,
                sos_tokens,
                src_len,
                spectra_mask,
                enc_out.cache,
                dtype,
            )
            cache = repeat_cache_for_beam(
                initial_cache,
                beamsearch_config.num_beams
            )
            # 将第一步产生的数据写入 state 中
            init_state(
                init_log_probs,
                state,
                meta,
                cache,
                precursors
            )
            # ------- 生成 -----------------
            spectra_mask = einops.repeat(
                spectra_mask,
                "B L -> (B S) L",
                S=beamsearch_config.num_beams
            )
            for step in range(2, beamsearch_config.max_len):
                # 取上一步 token
                last_tokens = einops.rearrange(state.current.tokens[:, :, step-1], "B S -> (B S) 1")
                log_probs, cache = _decode_step(
                    module,
                    last_tokens,
                    src_len,
                    spectra_mask,
                    state.current.cache,
                    dtype,
                )

                update_state(
                    step,
                    state,
                    meta,
                    cache,
                    log_probs[state.beam_flag.active],
                    precursors
                )

                if is_done(state.beam_flag):
                    break
            
            results.append(
                _finalize_results(
                    state,
                    tokenizer,
                    gd_peptide_tokens
                )
            )
    
    return np.concatenate(results, axis=0)