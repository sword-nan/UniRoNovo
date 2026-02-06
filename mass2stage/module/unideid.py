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
        self.word_embedding = WordEmbeddings(**self.model_config["peptide"])
        self.decoder = Encoder(
            **self.model_config["share"],
            is_causal=True,
            mem_hidden_size=self.model_config["spectrum"]["hidden_size"]
        )
        self.denovo_head = LMHead(
            self.model_config["peptide"]["hidden_size"],
            self.model_config["peptide"]["vocab_size"]
        )
    
    def full_accuracy(self, logits: torch.FloatTensor, targets: torch.LongTensor, mask: torch.BoolTensor):
        preds = logits.argmax(dim=-1)
        correct = (preds == targets) | (~mask)
        correct = correct.all(dim=-1).float()
        return correct.mean()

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
    
    def spectrum_peptide_generation(
        self,
        spectra_hidden_states: torch.FloatTensor,
        spectra_mask: torch.BoolTensor,
        peptide_token: torch.LongTensor,
        peptide_mask: torch.BoolTensor
    ):
        hidden_states = self.word_embedding(peptide_token[:, :-1])
        decoder_outputs: model_configs.EncoderOutput = self.decoder(
            hidden_states=hidden_states,
            mem_hidden_states=spectra_hidden_states,
            mem_attention_mask=spectra_mask,
            cache_return_config=model_configs.EncoderOutputConfig(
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
        mz = spectra[..., 0]
        intensity = spectra[..., 1]
        spectrum_outputs = self.encode_spectrum(
            mz,
            intensity,
            spectra_mask
        )
        # denovo spg
        loss_spg, accuracy_spg = self.spectrum_peptide_generation(
            spectrum_outputs.last_hidden_states,
            spectra_mask,
            peptide_token,
            peptide_mask
        )
        return loss_spg, accuracy_spg
    
    def common_step(self, batch, batch_idx, train: bool=True):
        spectra, precursors, spectra_mask, peptide_tokens, peptide_mask = batch
        loss_spg, accuracy_spg = self.forward(
            spectra,
            precursors,
            spectra_mask,
            peptide_tokens,
            peptide_mask,
        )
        kwargs = {
            "on_epoch": True,
            "on_step": True if train else False,
            "sync_dist": True
        }
        prefix = "train_" if train else "val_"
        self.log(f"{prefix}loss_spg", loss_spg, prog_bar=train, **kwargs)
        self.log(f"{prefix}accuracy_spg", accuracy_spg, prog_bar=train, **kwargs)
        return loss_spg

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