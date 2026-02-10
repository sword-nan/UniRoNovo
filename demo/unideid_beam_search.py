import time
from typing import Optional
from pathlib import Path
from dataclasses import asdict

import click
import loguru
import numpy as np

from mass2stage.data.dataloaders import DeNovoDataLoaderModule
from mass2stage.module.unideid import UniDeID
from mass2stage.config.config import Config
import mass2stage.config.data as data_configs
import mass2stage.config.tokenizer as tokenizer_configs
from mass2stage.config.predict import BeamSearchConfig
from mass2stage.module.generate import beam_search_direct

# 24GB 显存最大容纳量
N = 2000

def init_module(ckpt_path: str, device: str):
    module = UniDeID.load_from_checkpoint(ckpt_path, map_location="cpu")
    module = module.to(device)
    module.eval()
    return module

def predict(config: Config, device: str, save_dir: str | Path):
    if isinstance(save_dir, str):
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
    
    logger = loguru.logger
    logger.add(save_dir / f"{config['name']}.log")

    logger.info(f"Start to predict {config['name']} datasets.")
    beamsearch_config = BeamSearchConfig(**config["beam_search"])

    save_path = save_dir / f"{config['name']}_{beamsearch_config.num_beams}.npy"
    if save_path.exists():
        logger.info(f"{save_path} already exists.")
        return

    data_module = DeNovoDataLoaderModule(
        data_configs.DataConfig(**config["data"]),
        tokenizer_configs.SpectrumTokenizerConfig(**config["tokenizer"]["spectrum"]),
        tokenizer_configs.PTMTokenizerConfig(**config["tokenizer"]["peptide"]),
    )

    logger.info(f"Loading the checkpoint {config['ckpt_path']} to {device}.")
    module = init_module(config["ckpt_path"], device)
    logger.info(f"Start to predict {config['name']} datasets with beam search.")
    logger.info(f"Beam search config: {asdict(beamsearch_config)}")
    start = time.time()
    results = beam_search_direct(
        module,
        data_module,
        device,
        config["name"],
        beamsearch_config
    )
    end = time.time()
    logger.info(f"Finish to predict {config['name']} datasets with beam {beamsearch_config.num_beams} search cost {end - start:.4f} seconds.")
    np.save(save_path, results)

@click.command()
@click.option("--config_path", "-c", type=click.Path(exists=True), help="The config path.")
@click.option("--device", "-d", help="The cuda/cpu device to run the process.")
@click.option("--save_dir", "-s", type=click.Path(), help="The directory to save the results.")
@click.option("--n_beams", "-b", type=int, default=None, help="The number of beams to search.")
@click.option("--ckpt", "-k", type=click.Path(exists=True), default=None, help="The checkpoint path.")
def main(config_path: str, device: str, save_dir: str, n_beams: Optional[int]=None, ckpt: Optional[str]=None):
    if device != "cpu" and not device.startswith("cuda"):
        raise ValueError(f"The device must be started with cuda if you want to use the gpu device")
    
    save_dir = Path(save_dir).resolve().absolute()
    if ckpt is not None:
        ckpt = Path(ckpt).resolve().absolute()
    
    config = Config(config_path)

    if ckpt is not None:
        config["ckpt_path"] = str(ckpt)
    
    if n_beams is not None:
        config["beam_search"]["num_beams"] = n_beams
        config["data"]["test_batch_size"] = N // n_beams

    predict(config, device, save_dir)

if __name__ == "__main__":
    main()