from dataclasses import asdict
from pathlib import Path
from typing import List, Tuple, Callable, Any

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from pytorch_lightning import LightningDataModule

from mass2stage.config import data as data_configs
from mass2stage.config import tokenizer as tokenizer_configs
from mass2stage.tokenizer.spectrum import SpectrumTokenizer
from mass2stage.tokenizer.peptide import PTMPeptideTokenizer 
from mass2stage.data.datasets import DeNovoStream, SpectrumStream
from mass2stage.tokenizer.peptide import SPECIAL_TOKENS, PAD, PROTON

def prepare_spectra(spectra, precursor_mzs, precursor_charges):
    spectra = pad_sequence(spectra, batch_first=True)
    mask = torch.sum(spectra, dim=-1).bool()
    precursor_mzs = torch.tensor(precursor_mzs)
    precursor_charges = torch.tensor(precursor_charges)
    precursor_masses = (precursor_mzs - PROTON) * precursor_charges
    precursors = torch.vstack([precursor_masses, precursor_charges, precursor_mzs]).T.float()
    return spectra, precursors, mask

def spectra_embedding_collate_fn(batch: List[Tuple[torch.Tensor, float, int]]):
    spectra, precursor_mzs, precursor_charges = list(zip(*batch))
    spectra, precursors, mask = prepare_spectra(spectra, precursor_mzs, precursor_charges)
    return spectra, precursors, mask

def denovo_collate_fn(
    batch: List[Tuple[torch.Tensor, float, int, torch.LongTensor]],
) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    spectra, precursor_mzs, precursor_charges, peptide_tokens = list(zip(*batch))
    spectra, precursors, spectra_mask = prepare_spectra(
        spectra,
        precursor_mzs,
        precursor_charges
    )
    peptide_tokens = pad_sequence(peptide_tokens, batch_first=True, padding_value=SPECIAL_TOKENS[PAD])
    peptide_mask = peptide_tokens != SPECIAL_TOKENS[PAD]
    return spectra, precursors, spectra_mask, peptide_tokens, peptide_mask

class BaseDataModule(LightningDataModule):
    allow_zero_length_dataloader_with_multiple_devices = False
    _log_hyperparams=True
    custom_collatefn: Callable[[tuple[Any, ...]], torch.Tensor]=None
    train_dataset: Dataset=None
    val_dataset: Dataset=None
    test_dataset: Dataset=None
    data_config: data_configs.DataConfig=None
    
    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.data_config.train_batch_size,
            collate_fn=self.custom_collatefn,
            num_workers=self.data_config.n_workers,
            shuffle=True,
            pin_memory=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.data_config.val_batch_size,
            collate_fn=self.custom_collatefn,
            num_workers=self.data_config.n_workers,
            shuffle=True, # clip multiple anchors in one batch
            pin_memory=True,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.data_config.test_batch_size,
            collate_fn=self.custom_collatefn,
            num_workers=self.data_config.n_workers,
            shuffle=False,
            pin_memory=True,
        )

class SpectraDataLoaderModule(BaseDataModule):
    def __init__(
        self,
        data_config: data_configs.DataConfig,
        spectrum_tokenizer_config: tokenizer_configs.SpectrumTokenizerConfig
    ):
        self.spectrum_tokenizer = SpectrumTokenizer(**asdict(spectrum_tokenizer_config))
        self.data_config = data_config
        self.custom_collatefn = spectra_embedding_collate_fn
        
        if self.data_config.train_path != "" and Path(self.data_config.train_path).exists():
            self.train_dataset = SpectrumStream(
                h5_path=self.data_config.train_path,
                spectrum_tokenizer=self.spectrum_tokenizer
            )
        if self.data_config.val_path != "" and Path(self.data_config.val_path).exists():
            self.val_dataset = SpectrumStream(
                h5_path=self.data_config.val_path,
                spectrum_tokenizer=self.spectrum_tokenizer
            )
        if self.data_config.test_path != "" and Path(self.data_config.test_path).exists():
            self.test_dataset = SpectrumStream(
                h5_path=self.data_config.test_path,
                spectrum_tokenizer=self.spectrum_tokenizer
            )

class DeNovoDataLoaderModule(BaseDataModule):
    def __init__(
        self,
        data_config: data_configs.DataConfig,
        spectrum_tokenizer_config: tokenizer_configs.SpectrumTokenizerConfig,
        peptide_tokenizer_config: tokenizer_configs.PTMTokenizerConfig
    ):
        self.data_config = data_config
        self.spectrum_tokenizer = SpectrumTokenizer(**asdict(spectrum_tokenizer_config))
        self.peptide_tokenizer = PTMPeptideTokenizer(**asdict(peptide_tokenizer_config))
        if self.data_config.train_path != "" and Path(self.data_config.train_path).exists():
            self.train_dataset = DeNovoStream(
                h5_path=self.data_config.train_path,
                spectrum_tokenizer=self.spectrum_tokenizer,
                peptide_tokenizer=self.peptide_tokenizer
            )
        
        if self.data_config.val_path != "" and Path(self.data_config.val_path).exists():
            self.val_dataset = DeNovoStream(
                h5_path=self.data_config.val_path,
                spectrum_tokenizer=self.spectrum_tokenizer,
                peptide_tokenizer=self.peptide_tokenizer
            )
        
        if self.data_config.test_path != "" and Path(self.data_config.test_path).exists():
            self.test_dataset = DeNovoStream(
                h5_path=self.data_config.test_path,
                spectrum_tokenizer=self.spectrum_tokenizer,
                peptide_tokenizer=self.peptide_tokenizer
            )
        self.custom_collatefn = denovo_collate_fn