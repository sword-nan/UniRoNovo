import importlib
import time
from typing import Literal

import click

from mass2stage.module.registry import fn_registry

def lazy_import_module(module: str):
    if module.startswith("stage1"):
        importlib.import_module("mass2stage.module.stage1")
    elif module.startswith("stage2"):
        importlib.import_module("mass2stage.module.stage2")
    elif module.startswith("unideid"):
        importlib.import_module("mass2stage.module.unideid")
    else:
        raise ValueError(f"Unknown Module {module}")

@click.command("Run a specified module with a given operation and configuration.")
@click.option(
    "--module",
    type=str,
    help="Name of the module to run, e.g., 'stage1', 'stage2'."
)
@click.option(
    "--operation",
    type=click.Choice(["train", "eval", "inference"]),
    help="Operation to execute: train (training), eval (evaluation), or inference (prediction)."
)
@click.option(
    "--config",
    type=click.Path(exists=True),
    help="Path to the configuration file. Must be a valid, readable YAML/JSON file."
)
def main(module: str, operation: Literal["train", "eval", "inference"], config: str):
    start = time.time()
    lazy_import_module(module)
    end = time.time()
    print(f"importing the module consumes {end - start :.2f} seconds.")
    fn_registry[operation](config)

if __name__ == "__main__":
    main()