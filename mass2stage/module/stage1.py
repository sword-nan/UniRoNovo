from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.distributed.nn as dist_nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from mass2stage.common.module import BaseModule, pipeline
from mass2stage.model.spectrum import SpectrumEncoder
from mass2stage.model.components import Encoder, WordEmbeddings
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

        world_size = dist.get_world_size()
        # 多 gpu 当 data 维度不一致时会发生死锁
        # 需要保证都 padding 和 truncate 到最大长度
        gathered_data = [torch.empty_like(data) for _ in range(world_size)]
        dist.all_gather(gathered_data, data)
        return torch.cat(gathered_data, dim=0)

    def dist_nn_all_gather(self, data: torch.Tensor):
        return torch.concat(dist_nn.all_gather(data), dim=0)

    def gather_all_inputs(self, **kwargs):
        return {k: self.dist_all_gather(v) for k, v in kwargs.items()}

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
        loss = F.cross_entropy(logits, targets, label_smoothing=0.1)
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
        batch_size: int,
        weight: torch.Tensor,
        **kwargs
    ):
        neg_data = defaultdict(list)
        for b in range(batch_size):
            neg_idx = torch.multinomial(weight[b], 1).item()
            for key, tensor in kwargs.items():
                neg_data[key].append(tensor[neg_idx])

        for key, tensor_list in neg_data.items():
            neg_data[key] = torch.stack(tensor_list, dim=0)
        
        return neg_data

class Stage1(BaseModule, MixIn):
    def __init__(self, config: dict):
        super().__init__(config)
        self.config = config
    
    def init_model(self):
        self.spectrum_encoder = SpectrumEncoder(**self.model_config["spectrum"])
        # self.mlp = nn.Linear(
        #     self.model_config["spectrum"]["hidden_size"],
        #     self.model_config["peptide"]["hidden_size"]
        # )
        self.word_embedding = WordEmbeddings(**self.model_config["peptide"])
        self.encoder = Encoder(**self.model_config["share"])
        # self.match_head = nn.Linear(self.model_config["share"]["hidden_size"], 2)
        # np.log 一定要在 parameter 里面，否则计算图被截断
        self.logits_scale = nn.Parameter(torch.ones([]) * np.log(1 / self.model_config["logits_scale"]))

    def encode_spectrum(
        self,
        mz: torch.FloatTensor,
        intensity: torch.FloatTensor,
        spectrum_mask: torch.BoolTensor,
        cache_return_config: model_configs.EncoderOutputConfig
    ):
        hidden_states = self.spectrum_encoder(mz, intensity, spectrum_mask)
        # hidden_states = self.mlp(hidden_states)
        # output: model_configs.EncoderOutput = self.encoder.encode(
        #     hidden_states,
        #     spectrum_mask,
        #     cache_return_config
        # )
        return model_configs.EncoderOutput(
            last_hidden_states=hidden_states,
            hidden_states=[]
        )

    def encoder_peptide(
        self, 
        peptide_token: torch.LongTensor,
        cache_return_config: model_configs.EncoderOutputConfig
    ):
        token_hidden_states = self.word_embedding(peptide_token)
        return self.encoder.decode(
            token_hidden_states,
            cache_return_config=cache_return_config
        )

    def forward(
        self,
        spectra: torch.FloatTensor,
        precursors: torch.FloatTensor,
        spectra_mask: torch.FloatTensor,
        peptide_token: torch.LongTensor,
        peptide_mask: torch.BoolTensor,
    ):
        # device = spectra.device
        # batch_size = spectra.shape[0]
        mz = spectra[:, :, 0]
        intensity = spectra[:, :, 1]
        # clip
        spectrum_output = self.encode_spectrum(
            mz,
            intensity,
            spectra_mask,
            model_configs.EncoderOutputConfig(
                return_hidden_states=False,
                return_cache=False
            )
        )
        spectrum_repr = spectrum_output.last_hidden_states[:, 0]
        spectrum_repr = F.normalize(spectrum_repr, dim=-1)

        cols = torch.sum(peptide_mask, dim=1) - 1
        rows = torch.arange(peptide_mask.shape[0])
        peptide_output = self.encoder_peptide(
            peptide_token,
            model_configs.EncoderOutputConfig(
                return_hidden_states=False,
                return_cache=False
            )
        )
        peptide_repr = peptide_output.last_hidden_states[rows, cols]
        peptide_repr = F.normalize(peptide_repr, dim=-1)
        loss_qtc, sim_q2t, sim_t2q, qtc_acc = self.sim_qtc(
            spectrum_features=spectrum_repr,
            peptide_features=peptide_repr,
            logits_scale=self.logits_scale
        )
        return loss_qtc, qtc_acc
        """
        hard negtive classfication
        gathered = self.gather_all_inputs(
            mz=mz,
            intensity=intensity,
            spectrum_mask=spectra_mask,
            peptide=peptide_token,
            peptide_mask=peptide_mask
        )

        rank = self.global_rank
        with torch.no_grad():
            sim_q2t[:, rank * batch_size:(rank + 1) * batch_size].fill_diagonal_(-10000)
            sim_t2q[:, rank * batch_size:(rank + 1) * batch_size].fill_diagonal_(-10000)
            weights_q2t = F.softmax(sim_q2t, dim=-1)
            weights_t2q = F.softmax(sim_t2q, dim=-1)
        
        neg_spectrum_data = self.sampling_negative(
            batch_size,
            weights_q2t,
            **{
                "mz": gathered["mz"],
                "intensity": gathered["intensity"],
                "spectrum_mask": gathered["spectrum_mask"]
            }
        )
        neg_peptide_data = self.sampling_negative(
            batch_size,
            weights_t2q,
            **{
                "peptide": gathered["peptide"],
                "peptide_mask": gathered["peptide_mask"]
            }
        )

        neg = dict(**neg_spectrum_data, **neg_peptide_data)
        pos = dict(
            mz=mz,
            intensity=intensity,
            spectrum_mask=spectra_mask,
            peptide=peptide_token,
            peptide_mask=peptide_mask
        )
        order_map = {
            "mz": ["pos", "pos", "neg"],
            "intensity": ["pos", "pos", "neg"],
            "spectrum_mask": ["pos", "pos", "neg"],
            "peptide": ["pos", "neg", "neg"],
            "peptide_mask": ["pos", "neg", "neg"]
        }
        all_inputs: dict[str, torch.Tensor] = {}
        for k in pos.keys():
            seq = []
            for o in order_map.get(k, ["pos", "pos", "neg"]):
                seq.append(pos[k] if o == "pos" else neg[k])
            all_inputs[k] = torch.cat(seq, dim=0)

        spectrum_output = self.encode_spectrum(
            all_inputs["mz"],
            all_inputs["intensity"],
            all_inputs["spectrum_mask"],
            model_configs.EncoderOutputConfig(
                return_hidden_states=False,
                return_cache=True
            )
        )
        hidden_states = self.word_embedding(all_inputs["peptide"])
        output = self.encoder.decode(
            hidden_states,
            spectrum_output.cache.past_length,
            all_inputs["spectrum_mask"],
            spectrum_output.cache,
            model_configs.EncoderOutputConfig(
                return_hidden_states=False,
                return_cache=False
            )
        )

        cols = torch.sum(all_inputs["peptide_mask"], dim=1) - 1
        rows = torch.arange(all_inputs["peptide"].shape[0])
        hidden_states = output.last_hidden_states[rows, cols]
        labels = torch.zeros(batch_size * 2, dtype=torch.long, device=device)
        labels[:batch_size] = 1
        logits = self.match_head(hidden_states)
        qtm_acc = (torch.argmax(logits, dim=1) == labels).float().mean()
        loss_qtm = F.cross_entropy(logits, labels)
        """

    """
    def common_step(self, batch, batch_idx, train: bool=True):
        spectra, precursors, spectra_mask, peptide_tokens, peptide_mask = batch
        loss_qtc, loss_qtm, qtc_acc, qtm_acc = self.forward(
            spectra,
            precursors,
            spectra_mask,
            peptide_tokens,
            peptide_mask
        )
        # top1_acc = (qtc_acc + qtm_acc) / 2
        kwargs = {
            "on_epoch": True,
            "on_step": True if train else False,
            "sync_dist": True
        }
        prefix = "train_" if train else "val_"
        self.log(f"{prefix}loss_qtc", loss_qtc, prog_bar=train, **kwargs)
        self.log(f"{prefix}loss_qtm", loss_qtm, prog_bar=train, **kwargs)
        self.log(f"{prefix}qtc_acc", qtc_acc, prog_bar=train, **kwargs)
        self.log(f"{prefix}qtm_acc", qtm_acc, prog_bar=train, **kwargs)
        self.log(f"{prefix}{self.trainer_config.evaluate_metric_name}", qtc_acc, **kwargs)
        return loss_qtc + loss_qtm
    """

    def common_step(self, batch, batch_idx, train: bool=True):
        spectra, precursors, spectra_mask, peptide_tokens, peptide_mask = batch
        loss_qtc, qtc_acc = self.forward(
            spectra,
            precursors,
            spectra_mask,
            peptide_tokens,
            peptide_mask
        )
        kwargs = {
            "on_epoch": True,
            "on_step": True if train else False,
            "sync_dist": True
        }
        prefix = "train_" if train else "val_"
        self.log(f"{prefix}loss_qtc", loss_qtc, prog_bar=train, **kwargs)
        self.log(f"{prefix}qtc_acc", qtc_acc, prog_bar=train, **kwargs)
        self.log(f"{prefix}{self.trainer_config.evaluate_metric_name}", qtc_acc, **kwargs)
        return loss_qtc

@fn_registry("train")
def train(config_path: str):
    import time
    start = time.time()
    config = Config(config_path)
    trainer_config = train_configs.TrainerConfig(**config["trainer"])
    checkpoint_path = trainer_config.checkpoint_path
    if checkpoint_path is not None:
        module = Stage1.load_from_checkpoint(
            trainer_config.checkpoint_path,
            map_location="cpu"
        )
        config = module.config
        trainer_config = module.trainer_config
        if trainer_config.checkpoint_path is None:
            trainer_config.checkpoint_path = checkpoint_path
    else:
        module = Stage1(config.dict())
    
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