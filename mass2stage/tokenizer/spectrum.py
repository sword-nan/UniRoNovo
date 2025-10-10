import torch
import numpy as np
import numpy.typing as npt
import spectrum_utils.spectrum as sus

class SpectrumTokenizer:
    def __init__(
        self,
        n_top_peaks: int = 150,
        min_mz: float = 140.0,
        max_mz: float = 2500.0,
        min_intensity: float = 0.1,
        remove_precursor_tol: float = 2.0,
        padding: bool=True
    ):
        self.n_top_peaks = n_top_peaks
        self.min_mz = min_mz
        self.max_mz = max_mz
        self.min_intensity = min_intensity
        self.remove_precursor_tol = remove_precursor_tol
        self.padding = padding

    def tokenize(
        self,
        mz_array: npt.NDArray,
        int_array: npt.NDArray,
        precursor_mz: float,
        precursor_charge: int
    ):
        spectrum = sus.MsmsSpectrum(
            "",
            precursor_mz,
            precursor_charge,
            mz_array.astype(np.float64),
            int_array.astype(np.float32),
        )
        try:
            spectrum.set_mz_range(self.min_mz, self.max_mz)
            if len(spectrum.mz) == 0:
                raise ValueError
            
            # 去除同位素峰
            spectrum.remove_precursor_peak(self.remove_precursor_tol, "Da")
            if len(spectrum.mz) == 0:
                raise ValueError
            
            spectrum.filter_intensity(self.min_intensity, self.n_top_peaks)
            if len(spectrum.mz) == 0:
                raise ValueError
        
            spectrum.scale_intensity("root", 1)
            intensities = spectrum.intensity / np.linalg.norm(spectrum.intensity)
            mz, intensities = spectrum.mz, spectrum.intensity
            if self.padding and len(mz) < self.n_top_peaks:
                mz = np.pad(mz, (0, self.n_top_peaks - len(mz)), 'constant')
                intensities = np.pad(intensities, (0, self.n_top_peaks - len(intensities)), 'constant')
            
            mz = np.concatenate([[precursor_mz], mz], axis=0)
            intensities = np.concatenate([[2.0], intensities], axis=0)
            return torch.tensor(np.array([mz, intensities])).T.float()
        
        except ValueError:
            # Replace invalid spectra by a dummy spectrum.
            return torch.tensor([[0, 1]]).float()