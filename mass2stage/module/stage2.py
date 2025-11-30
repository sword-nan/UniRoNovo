from pathlib import Path

import torch
import torch.nn.functional as F

from mass2stage.common.module import BaseModule, pipeline
from mass2stage.module.stage1 import Stage1
from mass2stage.model.components import LMHead
from mass2stage.config.config import Config
import mass2stage.config.train as train_configs
import mass2stage.config.model as model_configs
import mass2stage.config.data as data_configs
import mass2stage.config.tokenizer as tokenizer_configs
from mass2stage.data.dataloaders import DeNovoDataLoaderModule
from .registry import fn_registry

class Stage2(BaseModule):
    def __init__(self, config: dict):
        super().__init__(config)
        self.config = config

    def init_model(self):
        if "stage1_ckpt_path" not in self.config or not Path(self.config["stage1_ckpt_path"]).exists():
            stage1_model = Stage1(self.config)
        else:
            stage1_model = Stage1.load_from_checkpoint(
                self.config["stage1_ckpt_path"],
                map_location="cpu"
            )
        
        self.spectrum_encoder = stage1_model.spectrum_encoder
        self.encoder = stage1_model.encoder
        self.word_embedding = stage1_model.word_embedding
        self.head = LMHead(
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
        cache_return_config: model_configs.EncoderOutputConfig
    ):
        batch_size = mz.shape[0]
        device = mz.device
        hidden_states = self.spectrum_encoder(mz, intensity, spectrum_mask)
        precursor_positions = torch.zeros(batch_size, 1, device=device)
        positions = torch.concat([precursor_positions, mz[:, 1:]], dim=1)
        pos_emb = self.spectrum_encoder.rope.get_cos_sin_emb(positions)
        output: model_configs.EncoderOutput = self.encoder.encode(
            hidden_states,
            pos_emb,
            spectrum_mask,
            cache_return_config
        )
        return output

    def forward(
        self,
        spectra: torch.FloatTensor,
        precursors: torch.FloatTensor,
        spectra_mask: torch.FloatTensor,
        peptide_token: torch.LongTensor,
        peptide_mask: torch.BoolTensor,
    ):
        mz = spectra[..., 0]
        intensity = spectra[..., 1]
        spectrum_outputs = self.encode_spectrum(
            mz,
            intensity,
            spectra_mask,
            model_configs.EncoderOutputConfig(
                return_cache=True,
                return_hidden_states=False
            )
        )
        hidden_states = self.word_embedding(peptide_token[:, :-1])
        decoder_outputs = self.encoder.decode(
            hidden_states,
            spectrum_outputs.cache.past_length,
            spectra_mask,
            spectrum_outputs.cache,
            model_configs.EncoderOutputConfig(
                return_cache=False,
                return_hidden_states=False
            )
        )
        logits: torch.Tensor = self.head(decoder_outputs.last_hidden_states)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            peptide_token[:, 1:].reshape(-1),
            ignore_index=self.model_config["peptide"]["pad_token_id"],
            label_smoothing=0.05
        )
        accuracy = self.full_accuracy(logits, peptide_token[:, 1:], peptide_mask[:, 1:])
        return loss, accuracy
    
    def common_step(self, batch, batch_idx, train: bool=True):
        spectra, precursors, spectra_mask, peptide_tokens, peptide_mask = batch
        loss, accuracy = self.forward(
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
        self.log(f"{prefix}loss", loss, prog_bar=train, **kwargs)
        self.log(f"{prefix}accuracy", accuracy, prog_bar=train, **kwargs)

        return loss
    
    def inference_batch(self, src_len: int, cache: model_configs.Cache, spectra_mask: torch.BoolTensor, peptide_token: torch.LongTensor):
        hidden_states = self.word_embedding(peptide_token)
        decoder_outputs = self.encoder.decode(
            hidden_states,
            src_len,
            spectra_mask,
            cache,
            model_configs.EncoderOutputConfig(
                return_cache=False,
                return_hidden_states=False
            )
        )
        logits: torch.Tensor = self.head(decoder_outputs.last_hidden_states)
        return logits

@fn_registry("train")
def train(config_path: str):
    import time
    start = time.time()
    config = Config(config_path)
    trainer_config = train_configs.TrainerConfig(**config["trainer"])
    checkpoint_path = trainer_config.checkpoint_path
    mode = trainer_config.mode
    if checkpoint_path is not None:
        module = Stage2.load_from_checkpoint(
            trainer_config.checkpoint_path,
            map_location="cpu"
        )
        config = module.config
        trainer_config = module.trainer_config
        if trainer_config.checkpoint_path is None:
            trainer_config.checkpoint_path = checkpoint_path
            trainer_config.mode = mode
    else:
        module = Stage2(config.dict())
    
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
    
@fn_registry("predict")
def predict(config_path: str):
    import time
    start = time.time()
    config = Config(config_path)
    module = Stage2.load_from_checkpoint(
        config["predict"]["ckpt_path"],
        map_location="cpu"
    )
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
        None,
        data_module,
        "predict",
        config["predict"]["output_path"]
    )