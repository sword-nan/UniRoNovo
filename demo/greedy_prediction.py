import sys
sys.path.append("..")
from pathlib import Path
from typing import Sequence, Literal

import click
import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
from mass2stage.tokenizer.peptide import SOS
import mass2stage.config.model as model_configs

from mass2stage.module.stage2 import Stage2
import mass2stage.config.data as data_configs
import mass2stage.config.tokenizer as tokenizer_configs
from mass2stage.data.dataloaders import DeNovoDataLoaderModule

def predict(
    module: Stage2,
    data_module: DeNovoDataLoaderModule,
    max_len: int,
    device: str,
    dtype: torch.dtype,
    desc: str,
    gradscaling_enabled: bool=True
):
    result_dtype = np.dtype([
        ("ground_truth", "U80"),
        ("prediction", "U80"),
        ("score", np.float32)
    ])
    tokenizer = data_module.peptide_tokenizer
    start_end_token = tokenizer.vocab2idx[SOS]
    batch: Sequence[torch.Tensor]
    predictions = []
    ground_truths = []
    scores = []
    for batch in tqdm(data_module.test_dataloader(), desc=desc, dynamic_ncols=True):
        spectra, precursors, spectra_mask, gd_peptide_tokens, _ = batch
        batch_size = spectra.shape[0]
        spectra, precursors, spectra_mask = spectra.to(device, dtype=dtype), precursors.to(device, dtype=dtype), spectra_mask.to(device)
        batch_predicted_tokens = [start_end_token] * spectra.size(0)
        batch_predicted_tokens = torch.tensor(batch_predicted_tokens).unsqueeze(1)
        batch_scores = torch.zeros(batch_size)
        valid_count = torch.zeros(batch_size)
        mz, intensity = spectra[..., 0], spectra[..., 1]
        with torch.no_grad():
            with torch.autocast("cuda", dtype=torch.float16, enabled=gradscaling_enabled):
                finished = torch.zeros(batch_size, dtype=torch.bool)
                spectrum_outputs = module.encode_spectrum(
                    mz,
                    intensity,
                    spectra_mask,
                    model_configs.EncoderOutputConfig(
                        return_cache=True,
                        return_hidden_states=False
                    )
                )
                cache = spectrum_outputs.cache
                src_len = spectrum_outputs.cache.past_length
                for _ in range(max_len + 1):
                    peptide_tokens = batch_predicted_tokens[:, [-1]].to(device)
                    hidden_states = module.word_embedding(peptide_tokens).to(dtype)
                    decoder_outputs = module.encoder.decode(
                        hidden_states,
                        src_len,
                        spectra_mask,
                        cache,
                        model_configs.EncoderOutputConfig(
                            return_cache=True,
                            return_hidden_states=False
                        )
                    )
                    # 前面可能还有 prompt
                    # [batch, seq, hidden_size]
                    logits: torch.Tensor = module.head(decoder_outputs.last_hidden_states)
                    logits = logits[:, -1, :].float().cpu()
                    log_probs = F.log_softmax(logits, dim=-1)
                    next_tokens = log_probs.argmax(dim=-1)
                    score_mask = ~finished
                    chosen_log_probs = log_probs[torch.arange(batch_size), next_tokens]
                    batch_scores += chosen_log_probs * score_mask
                    valid_count += score_mask.float()
                    newly_finished = (next_tokens == start_end_token)
                    # 更新完成状态
                    finished = finished | newly_finished
                    cache = decoder_outputs.cache
                    batch_predicted_tokens = torch.cat([batch_predicted_tokens, next_tokens.unsqueeze(1)], dim=1)
                    if finished.all():
                        break
            
            seq = tokenizer.detokenize_by_array(batch_predicted_tokens.numpy())
            predictions.extend(seq)
            ground_truths.extend(tokenizer.detokenize_by_array(gd_peptide_tokens.numpy()))
            scores.extend(batch_scores.numpy() / valid_count.numpy())
        
    result = np.array(
        [
            (gt, pred, score)
            for gt, pred, score in zip(ground_truths, predictions, scores)
        ],
        dtype=result_dtype
    )
    return result

def __v1(
    module: torch.nn.Module,
    device: torch.device,
):
    max_len = 80
    dtype = torch.float32
    module = module.to(device, dtype=dtype)
    module.eval()

    # v1
    v1_dir_path = Path("/data1/xp/data/Mass/v1")
    result_dir_path = Path("./v1")
    result_dir_path.mkdir(parents=True, exist_ok=True)
    result_dir_path.expanduser().resolve()
    for species_path in v1_dir_path.glob("*"):
        for path in species_path.glob("test*.hdf5"):
            desc = path.stem.split("_")[-1]
            if (result_dir_path / f"{desc}.npy").exists():
                continue
            print(f"start to predict the {desc} species")
            data_module = DeNovoDataLoaderModule(
                data_configs.DataConfig(
                    train_path=path.expanduser().resolve(),
                    val_path=path.expanduser().resolve(),
                    test_path=path.expanduser().resolve(),
                    train_batch_size=5,
                    val_batch_size=5,
                    test_batch_size=50,
                    n_workers=16
                ),
                tokenizer_configs.SpectrumTokenizerConfig(
                    n_top_peaks=150,
                    min_mz=50.0,
                    max_mz=2500.0,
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
            result = predict(module, data_module, max_len, device, dtype, desc, True)
            np.save(result_dir_path / f"{desc}.npy", result)

def __v2(module: torch.nn.Module, device: torch.device):
    max_len = 80
    dtype = torch.float32
    module = module.to(device, dtype=dtype)
    module.eval()
    
    v2_dir_path = Path("/data1/xp/data/Mass/v2")
    result_dir_path = Path("./v2")
    result_dir_path.mkdir(parents=True, exist_ok=True)
    result_dir_path.expanduser().resolve()
    for path in v2_dir_path.glob("*.hdf5"):
        desc = path.stem.split("_")[0]
        if (result_dir_path / f"{desc}.npy").exists():
            continue
        print(f"start to predict the {desc} species")
        data_module = DeNovoDataLoaderModule(
            data_configs.DataConfig(
                train_path=path.expanduser().resolve(),
                val_path=path.expanduser().resolve(),
                test_path=path.expanduser().resolve(),
                train_batch_size=5,
                val_batch_size=5,
                test_batch_size=50,
                n_workers=16
            ),
            tokenizer_configs.SpectrumTokenizerConfig(
                n_top_peaks=150,
                min_mz=50.0,
                max_mz=2500.0,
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
        result = predict(module, data_module, max_len, device, dtype, desc, True)
        np.save(result_dir_path / f"{desc}.npy", result)

@click.command()
@click.option(
    "--dataset",
    default="v1",
    type=click.Choice(["v1", "v2"]),
    help="The dataset to predict, v1 or v2."
)
@click.option(
    "--ckpt",
    type=click.Path(exists=True),
    help="The checkpoint path to load the model."
)
@click.option("--device", help="The cuda/cpu device to run the process.")
def main(dataset: Literal["v1", "v2"], device: str, ckpt: str):
    if device != "cpu" and not device.startswith("cuda"):
        raise ValueError(f"The device must be started with cuda if you want to use the gpu device")
    
    module = Stage2.load_from_checkpoint(
        ckpt,
        map_location="cpu"
    )
    if dataset == "v1":
        __v1(module, device)
    
    if dataset == "v2":
        __v2(module, device)

if __name__ == "__main__":
    main()
