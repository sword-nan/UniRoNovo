import sys
sys.path.append("..")
from pathlib import Path

import torch
import numpy as np

from mass2stage.data.dataloaders import DeNovoDataLoaderModule
from mass2stage.module.stage2 import Stage2
import mass2stage.config.data as data_configs
import mass2stage.config.tokenizer as tokenizer_configs
from mass2stage.module.generate import beam_search_direct

module = Stage2.load_from_checkpoint(
    "../outputs/checkpoints/checkpoints_step=121368_val_accuracy=0.7972.ckpt",
    map_location="cpu"
)
max_len = 80
beam_size = 10
dtype = torch.float32
device = "cuda:0"
module = module.to(device, dtype=dtype)
module.eval()

v2_dir_path = Path("/ai/share/workspace/pengxiong/data/Mass/v2")
result_dir_path = Path("./v2")
result_dir_path.mkdir(parents=True, exist_ok=True)
result_dir_path.expanduser().resolve()
# for species_path in v2_dir_path.glob("*"):
for path in v2_dir_path.glob("*.hdf5"):
    desc = path.stem.split("_")[0]
    print(f"start to predict the {desc} species")
    data_module = DeNovoDataLoaderModule(
    data_configs.DataConfig(
            train_path=path.expanduser().resolve(),
            val_path=path.expanduser().resolve(),
            test_path=path.expanduser().resolve(),
            train_batch_size=256,
            val_batch_size=256,
            test_batch_size=200,
            n_workers=16
        ),
    tokenizer_configs.SpectrumTokenizerConfig(
            n_top_peaks=300,
            min_mz=50.0,
            max_mz=4500.0,
            min_intensity=0.01,
            remove_precursor_tol=2.0,
            padding=False
        ),
    tokenizer_configs.PTMTokenizerConfig(
            max_len=max_len,
            reverse=True,
            residues="massivekb",
            padding=False
        )
    )
    result = beam_search_direct(
        module,
        data_module,
        max_len,
        device,
        dtype,
        desc,
        True,
        beam_size,
    )
    np.save(result_dir_path / f"beam{beam_size}_{desc}.npy", result)

v1_dir_path = Path("/ai/share/workspace/pengxiong/data/Mass/v1")
result_dir_path = Path("./v1")
result_dir_path.mkdir(parents=True, exist_ok=True)
result_dir_path.expanduser().resolve()
for species_path in v1_dir_path.glob("*"):
    for path in species_path.glob("test_set*.hdf5"):
        desc = path.stem.split("_")[-1]
        print(f"start to predict the {desc} species")
        data_module = DeNovoDataLoaderModule(
        data_configs.DataConfig(
                train_path=path.expanduser().resolve(),
                val_path=path.expanduser().resolve(),
                test_path=path.expanduser().resolve(),
                train_batch_size=256,
                val_batch_size=256,
                test_batch_size=200,
                n_workers=16
            ),
        tokenizer_configs.SpectrumTokenizerConfig(
                n_top_peaks=300,
                min_mz=50.0,
                max_mz=4500.0,
                min_intensity=0.01,
                remove_precursor_tol=2.0,
                padding=False
            ),
        tokenizer_configs.PTMTokenizerConfig(
                max_len=max_len,
                reverse=True,
                residues="massivekb",
                padding=False
            )
        )
        result = beam_search_direct(
            module,
            data_module,
            max_len,
            device,
            dtype,
            desc,
            True,
            beam_size,
        )
        np.save(result_dir_path / f"beam{beam_size}_{desc}.npy", result)