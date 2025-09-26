import h5py
from pathlib import Path
from typing import Union

from torch.utils.data import Dataset

from mass2stage.tokenizer.peptide import PTMPeptideTokenizer
from mass2stage.tokenizer.spectrum import SpectrumTokenizer

class SpectrumStream(Dataset):
    def __init__(self, h5_path: Union[str, Path], spectrum_tokenizer: SpectrumTokenizer):
        super().__init__()
        self.h5_path = h5_path
        # 多进程模式下，不能一直获取 h5 文件的句柄，无法 pickle 化
        # 更改为懒获取模式
        file_handle = h5py.File(h5_path, "r")
        dataset_handle = file_handle["0"]
        self._n_spectra = dataset_handle.attrs["n_spectra"]
        self._raw_path = dataset_handle.attrs["path"]
        self._n_peaks = dataset_handle.attrs["n_peaks"]
        file_handle.close()

        self.stream_handle = None
        self.spectrum_tokenizer = spectrum_tokenizer

    def __len__(self):
        return self._n_spectra
    
    @property
    def n_spectra(self):
        return self._n_spectra

    @property
    def raw_path(self):
        return self._raw_path
    
    @property
    def n_peaks(self):
        return self._n_peaks
    
    def __getitem__(self, idx: int):
        # fork 的进程重新获取句柄
        if self.stream_handle is None:
            self.stream_handle = h5py.File(self.h5_path, "r")["0"]
        
        start_offset = self.stream_handle["metadata"][idx]["offset"]
        precursor_mz = self.stream_handle["metadata"][idx]["precursor_mz"]
        precursor_charge = self.stream_handle["metadata"][idx]["precursor_charge"]
        if idx == self.n_spectra - 1:
            stop_offset = self.n_peaks
        else:
            stop_offset = self.stream_handle["metadata"][idx + 1]["offset"]

        peaks = self.stream_handle["spectra"][start_offset:stop_offset]
        mz_array = peaks["mz_array"]
        int_array = peaks["intensity_array"]
        spectrum = self.spectrum_tokenizer.tokenize(
            mz_array,
            int_array,
            precursor_mz,
            precursor_charge,
        )
        return spectrum, precursor_mz, precursor_charge

class DeNovoStream(SpectrumStream):
    def __init__(
        self,
        h5_path: Union[str, Path],
        spectrum_tokenizer: SpectrumTokenizer,
        peptide_tokenizer: PTMPeptideTokenizer,
    ):
        super().__init__(h5_path, spectrum_tokenizer)
        self.peptide_tokenizer = peptide_tokenizer
    
    def __getitem__(self, idx: int):
        spectrum, precursor_mz, precursor_charge = super().__getitem__(idx)
        peptide = self.stream_handle["annotations"][idx].decode()
        peptide_tokens = self.peptide_tokenizer.tokenize(peptide)
        return spectrum, precursor_mz, precursor_charge, peptide_tokens