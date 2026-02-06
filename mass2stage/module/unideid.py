from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import torch.distributed.nn as dist_nn

from mass2stage.common.module import BaseModule, pipeline
from mass2stage.model.spectrum import SpectrumEncoder
from mass2stage.model.components import LMHead, WordEmbeddings, Encoder, FloatEncoder
from mass2stage.config.config import Config
import mass2stage.config.train as train_configs
import mass2stage.config.model as model_configs
import mass2stage.config.data as data_configs
import mass2stage.config.tokenizer as tokenizer_configs
from mass2stage.data.dataloaders import DeNovoDataLoaderModule
from .registry import fn_registry

class MixIn:
    def dist_all_gather(self, data: torch.Tensor):
        if not dist.is_available() or not dist.is_initialized():
            return data

        return torch.cat(dist_nn.all_gather(data), dim=0)

    def anchor_dot_contrast(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        logits_exp: torch.Tensor
    ):
        batch_size = a.shape[0]
        device = a.device
        logits = torch.matmul(a, b.T)
        logits = logits * logits_exp

        rank = self.global_rank
        targets: torch.LongTensor = torch.arange(
            batch_size,
            dtype=torch.long,
            device=device
        ) + rank * batch_size
        loss = F.cross_entropy(logits, targets, label_smoothing=0.05)
        acc = (logits.argmax(dim=-1) == targets).float().mean()
        return loss, logits, acc
        # logits = torch.matmul(a, b.T)
        # logits = logits * logits_exp
        # logits_row_max = torch.max(logits, dim=1, keepdim=True).values
        # sim = logits - logits_row_max.detach()
        # logits = logits - logits_row_max.detach()
        # exp_logits = logits.exp()
        # log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True))
        # mean_log_prob = - (mask * log_prob).sum(dim=1) / mask.sum(dim=1)
        # cols = torch.argmax(logits, dim=1)
        # rows = torch.arange(a.shape[0])
        # top1_acc = mask[rows, cols].float().mean()
        # return mean_log_prob.mean(), sim, top1_acc

    def sim_qtc(
        self,
        spectrum_features: torch.Tensor,
        peptide_features: torch.Tensor,
        logits_scale: nn.Parameter
    ):
        # [batch * gpu_num, hidden_size]
        gathered_spectrum_features: torch.Tensor = self.dist_all_gather(spectrum_features)
        # [batch * gpu_num, hidden_size]
        gathered_peptide_features: torch.Tensor = self.dist_all_gather(peptide_features)
        # print("spectrum dtype", spectrum_features.dtype)
        # print("peptide dtype", peptide_features.dtype)
        loss_q2t, sim_q2t, q2t_acc = self.anchor_dot_contrast(
            spectrum_features,
            gathered_peptide_features,
            logits_scale.exp()
        )

        loss_t2q, sim_t2q, t2q_acc = self.anchor_dot_contrast(
            peptide_features,
            gathered_spectrum_features,
            logits_scale.exp()
        )

        loss_qtc = (loss_q2t + loss_t2q) / 2
        top1_acc = (q2t_acc + t2q_acc) / 2

        return loss_qtc, sim_q2t, sim_t2q, top1_acc
    
    def sampling_negative(
        self,
        weight: torch.Tensor,
        **kwargs
    ):
        neg_data = defaultdict(list)
        neg_idx = torch.multinomial(weight, 1).squeeze(-1)
        for key, tensor in kwargs.items():
            neg_data[key] = tensor[neg_idx]

        return neg_data

class UniDeID(BaseModule, MixIn):
    def __init__(self, config: dict):
        super().__init__(config)
        self.config = config
    
    def init_model(self):
        self.spectrum_encoder = SpectrumEncoder(**self.model_config["spectrum"])
        self.mz_rope = FloatEncoder(
            self.model_config["share"]["hidden_size"] // self.model_config["share"]["n_head"],
            scale=1,
            lambda_min=self.model_config["spectrum"]["lambda_min"],
            lambda_max=self.model_config["spectrum"]["lambda_max"]
        )
        self.mlp = nn.Linear(
            self.model_config["spectrum"]["hidden_size"],
            self.model_config["peptide"]["hidden_size"]
        )
        self.word_embedding = WordEmbeddings(**self.model_config["peptide"])
        self.encoder = Encoder(**self.model_config["share"])
        # self.score_head = LMHead(self.model_config["peptide"]["hidden_size"],2)
        self.denovo_head = LMHead(
            self.model_config["peptide"]["hidden_size"],
            self.model_config["peptide"]["vocab_size"]
        )
        # self.logits_scale = nn.Parameter(torch.ones([]) * np.log(1 / self.model_config["logits_scale"]))
    
    def full_accuracy(self, logits: torch.FloatTensor, targets: torch.LongTensor, mask: torch.BoolTensor):
        preds = logits.argmax(dim=-1)
        correct = (preds == targets) | (~mask)
        correct = correct.all(dim=-1).float()
        return correct.mean()

    def encoder_peptide(
        self,
        peptide_hidden_states: torch.LongTensor,
        cache_return_config: model_configs.EncoderOutputConfig
    ):
        return self.encoder.decode(
            peptide_hidden_states,
            cache_return_config=cache_return_config
        )
    
    def encode_aligned_spectrum(
        self,
        mz: torch.FloatTensor,
        hidden_states: torch.FloatTensor,
        spectrum_mask: torch.BoolTensor,
        cache_return_config: model_configs.EncoderOutputConfig
    ):
        pos_emb = self.spectrum_encoder.rope.get_cos_sin_emb(mz)
        output: model_configs.EncoderOutput = self.encoder.encode(
            hidden_states,
            pos_emb,
            spectrum_mask,
            cache_return_config
        )
        return output

    def encode_spectrum(
        self,
        mz: torch.FloatTensor,
        intensity: torch.FloatTensor,
        spectrum_mask: torch.BoolTensor,
    ):
        hidden_states = self.spectrum_encoder(mz, intensity, spectrum_mask)
        return model_configs.EncoderOutput(
            last_hidden_states=hidden_states,
            hidden_states=[]
        )

    def mean_pooling(self, spectrum_hidden_states: torch.FloatTensor, spectrum_mask: torch.BoolTensor):
        # [B, L, 1]
        mask_float = spectrum_mask.to(spectrum_hidden_states.device).unsqueeze(-1)
        sum_hidden = (spectrum_hidden_states * mask_float).sum(dim=1)
        meaning_num = mask_float.sum(dim=1).clamp(min=1)
        spectrum_features = sum_hidden / meaning_num
        return spectrum_features

    def spectrum_peptide_contrastive(
        self,
        spectra: torch.FloatTensor,
        spectra_mask: torch.BoolTensor,
        peptide_token: torch.LongTensor,
        peptide_mask: torch.BoolTensor,
    ):
        mz = spectra[..., 0]
        intensity = spectra[..., 1]
        spectrum_outputs = self.encode_spectrum(
            mz,
            intensity,
            spectra_mask
        )
        # print("spectrum outputs dtype", spectrum_outputs.last_hidden_states.dtype)
        spectrum_repr = self.mean_pooling(
            spectrum_outputs.last_hidden_states,
            spectra_mask
        )
        # print("spectrum repr dtype", spectrum_repr.dtype)
        spectrum_repr = F.normalize(spectrum_repr, dim=-1)
        rows = torch.arange(peptide_mask.shape[0])
        cols = torch.sum(peptide_mask, dim=1) - 1
        hidden_states = self.word_embedding(peptide_token)
        peptide_outputs = self.encoder_peptide(
            hidden_states,
            model_configs.EncoderOutputConfig(
                return_hidden_states=False,
                return_cache=False
            )
        )
        peptide_repr = peptide_outputs.last_hidden_states[rows, cols]
        peptide_repr = F.normalize(peptide_repr, dim=-1)
        loss_spc, sim_s2p, _, accuracy_spc = self.sim_qtc(spectrum_repr, peptide_repr, self.logits_scale)
        return loss_spc, sim_s2p, accuracy_spc, spectrum_outputs.last_hidden_states

    def spectrum_peptide_matching(
        self,
        mz: torch.FloatTensor,
        spectra_hidden_states: torch.FloatTensor,
        spectra_mask: torch.BoolTensor,
        peptide_token: torch.LongTensor,
        peptide_mask: torch.BoolTensor,
        sim_s2p: torch.FloatTensor,
    ):
        batch_size = sim_s2p.shape[0]
        device = spectra_hidden_states.device
        rank = self.global_rank
        sub_sim_matirx = sim_s2p[:, rank * batch_size:(rank + 1) * batch_size]
        with torch.no_grad():
            sub_sim_matirx.fill_diagonal_(-10000)
            weights_s2p = F.softmax(sub_sim_matirx, dim=-1)
        
        neg_data = self.sampling_negative(
            weights_s2p,
            **{
                "peptide_token": peptide_token,
                "peptide_mask": peptide_mask
            }
        )
        pos_data = {
            "spectra_hidden_states": spectra_hidden_states,
            "spectra_mask": spectra_mask,
            "peptide_token": peptide_token,
            "peptide_mask": peptide_mask
        }
        order_map = {
            "spectra_hidden_states": ["pos", "pos"],
            "spectra_mask": ["pos", "pos"],
            "peptide_token": ["pos", "neg"],
            "peptide_mask": ["pos", "neg"]
        }
        all_inputs: dict[str, torch.Tensor] = {}
        for key in pos_data.keys():
            seq = []
            for o in order_map[key]:
                if o == "pos":
                    seq.append(pos_data[key])
                else:
                    seq.append(neg_data[key])
            
            all_inputs[key] = torch.concat(seq, dim=0)
        
        # [2 * batch_size, ...]
        all_precursor_positions = torch.zeros(2 * batch_size, 1, device=device)
        all_mz_positions = torch.concat([mz[:, 1:], mz[:, 1:]], dim=0)
        mz_positions = torch.concat([all_precursor_positions, all_mz_positions], dim=1)
        mz_pos_emb = self.spectrum_encoder.rope.get_cos_sin_emb(mz_positions)
        all_spectrum_hidden_states = self.mlp(all_inputs["spectra_hidden_states"])
        all_peptide_hidden_states = self.word_embedding(all_inputs["peptide_token"])
        peptide_positions = torch.arange(all_inputs["peptide_token"].shape[1], device=device).unsqueeze(0)
        peptide_positions = peptide_positions.repeat(2 * batch_size, 1)
        peptide_pos_emb = self.encoder.rope.get_cos_sin_emb(peptide_positions)
        concated_hidden_states = torch.concat([all_spectrum_hidden_states, all_peptide_hidden_states], dim=1)
        concated_pos_emb = (
            torch.concat([mz_pos_emb[0], peptide_pos_emb[0]], dim=1),
            torch.concat([mz_pos_emb[1], peptide_pos_emb[1]], dim=1)
        )
        concated_mask = torch.concat([all_inputs["spectra_mask"], all_inputs["peptide_mask"]], dim=1)
        spm_outputs = self.encoder.encode(
            concated_hidden_states,
            concated_pos_emb,
            concated_mask,
            model_configs.EncoderOutputConfig(
                return_cache=False,
                return_hidden_states=False
            )
        )
        spm_pooling_hiddens_tates = self.mean_pooling(
            spm_outputs.last_hidden_states,
            concated_mask
        )
        predicted = self.score_head(spm_pooling_hiddens_tates)
        predicted_targets = torch.argmax(predicted, dim=-1)
        targets = torch.zeros((2 * batch_size, ), device=device, dtype=torch.long)
        targets[:batch_size] = 1
        loss_spm = F.cross_entropy(predicted, targets)
        accuracy_spm = (predicted_targets == targets).float().mean()
        return loss_spm, accuracy_spm
    
    def spectrum_peptide_generation(
        self,
        mz: torch.FloatTensor,
        spectra_hidden_states: torch.FloatTensor,
        spectra_mask: torch.BoolTensor,
        peptide_token: torch.LongTensor,
        peptide_mask: torch.BoolTensor
    ):
        spectra_hidden_states = self.mlp(spectra_hidden_states)
        spectra_outputs = self.encode_aligned_spectrum(
            mz,
            spectra_hidden_states,
            spectra_mask,
            model_configs.EncoderOutputConfig(
                return_cache=True,
                return_hidden_states=False
            )
        )
        hidden_states = self.word_embedding(peptide_token[:, :-1])
        decoder_outputs = self.encoder.decode(
            hidden_states,
            spectra_outputs.cache.past_length,
            spectra_mask,
            spectra_outputs.cache,
            model_configs.EncoderOutputConfig(
                return_cache=False,
                return_hidden_states=False
            )
        )
        logits: torch.Tensor = self.denovo_head(decoder_outputs.last_hidden_states)
        loss_spg = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            peptide_token[:, 1:].reshape(-1),
            ignore_index=self.model_config["peptide"]["pad_token_id"],
            label_smoothing=0.05
        )
        accuracy_spg = self.full_accuracy(logits, peptide_token[:, 1:], peptide_mask[:, 1:])
        return loss_spg, accuracy_spg

    def forward(
        self,
        spectra: torch.FloatTensor,
        precursors: torch.FloatTensor,
        spectra_mask: torch.BoolTensor,
        peptide_token: torch.LongTensor,
        peptide_mask: torch.BoolTensor,
    ):
        # mz = spectra[..., 0]
        # loss_spc, sim_s2p, accuracy_spc, spectra_hidden_states = self.spectrum_peptide_contrastive(
        #     spectra,
        #     spectra_mask,
        #     peptide_token,
        #     peptide_mask
        # )
        # spectrum peptide matching
        # loss_spm, accuracy_spm = self.spectrum_peptide_matching(
        #     mz,
        #     spectra_hidden_states,
        #     spectra_mask,
        #     peptide_token,
        #     peptide_mask,
        #     sim_s2p
        # )
        # denovo spg
        mz = spectra[..., 0]
        intensity = spectra[..., 1]
        spectrum_outputs = self.encode_spectrum(
            mz,
            intensity,
            spectra_mask
        )
        spectra_hidden_states = spectrum_outputs.last_hidden_states
        loss_spg, accuracy_spg = self.spectrum_peptide_generation(
            mz,
            spectra_hidden_states,
            spectra_mask,
            peptide_token,
            peptide_mask
        )
        return loss_spg, accuracy_spg
        # return loss_spc, loss_spg, accuracy_spc, accuracy_spg
        # return loss_spc, loss_spm, loss_spg, accuracy_spc, accuracy_spm, accuracy_spg
    
    def common_step(self, batch, batch_idx, train: bool=True):
        spectra, precursors, spectra_mask, peptide_tokens, peptide_mask = batch
        # loss_spc, loss_spm, loss_spg, accuracy_spc, accuracy_spm, accuracy_spg = self.forward(
        #     spectra,
        #     precursors,
        #     spectra_mask,
        #     peptide_tokens,
        #     peptide_mask,
        # )
        loss_spg, accuracy_spg = self.forward(
            spectra,
            precursors,
            spectra_mask,
            peptide_tokens,
            peptide_mask,
        )
        # loss_spc, loss_spg, accuracy_spc, accuracy_spg = self.forward(
        #     spectra,
        #     precursors,
        #     spectra_mask,
        #     peptide_tokens,
        #     peptide_mask,
        # )
        kwargs = {
            "on_epoch": True,
            "on_step": True if train else False,
            "sync_dist": True
        }
        prefix = "train_" if train else "val_"
        self.log(f"{prefix}loss_spg", loss_spg, prog_bar=train, **kwargs)
        self.log(f"{prefix}accuracy_spg", accuracy_spg, prog_bar=train, **kwargs)
        # self.log(f"{prefix}loss_spc", loss_spc, prog_bar=train, **kwargs)
        # self.log(f"{prefix}accuracy_spc", accuracy_spc, prog_bar=train, **kwargs)
        # self.log(f"{prefix}loss_spm", loss_spm, prog_bar=train, **kwargs)
        # self.log(f"{prefix}accuracy_spm", accuracy_spm, prog_bar=train, **kwargs)
        return loss_spg
        # return 0.5 * loss_spc + loss_spg
        # return loss_spc + loss_spm + loss_spg
    
    # def inference_batch(self, src_len: int, cache: model_configs.Cache, spectra_mask: torch.BoolTensor, peptide_token: torch.LongTensor):
    #     hidden_states = self.word_embedding(peptide_token)
    #     decoder_outputs = self.encoder.decode(
    #         hidden_states,
    #         src_len,
    #         spectra_mask,
    #         cache,
    #         model_configs.EncoderOutputConfig(
    #             return_cache=False,
    #             return_hidden_states=False
    #         )
    #     )
    #     logits: torch.Tensor = self.head(decoder_outputs.last_hidden_states)
    #     return logits

@fn_registry("train")
def train(config_path: str):
    import time
    start = time.time()
    config = Config(config_path)
    trainer_config = train_configs.TrainerConfig(**config["trainer"])
    checkpoint_path = trainer_config.checkpoint_path
    mode = trainer_config.mode
    if checkpoint_path is not None:
        module = UniDeID.load_from_checkpoint(
            trainer_config.checkpoint_path,
            map_location="cpu"
        )
        config = module.config
        trainer_config = module.trainer_config
        if trainer_config.checkpoint_path is None:
            trainer_config.checkpoint_path = checkpoint_path
            trainer_config.mode = mode
    else:
        module = UniDeID(config.dict())
    
    data_module = DeNovoDataLoaderModule(
        data_configs.DataConfig(**config["data"]),
        tokenizer_configs.SpectrumTokenizerConfig(
            **config["tokenizer"]["spectrum"]
        ),
        tokenizer_configs.PTMTokenizerConfig(
            **config["tokenizer"]["peptide"]
        )
    )
    end = time.time()
    print(f"prepare the data and model modules consume {end - start :.2f} s")
    pipeline(
        module,
        trainer_config,
        data_module,
        "train"
    )