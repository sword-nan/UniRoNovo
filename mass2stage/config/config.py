import logging
from typing import Any
from pprint import pformat
from jinja2 import Template

import yaml

logger = logging.getLogger(__name__)

class Config:
    def __init__(self, path: str):
        with open(path, "r") as f:
            template: Template = Template(f.read())
            self.config = yaml.safe_load(template.render())
            self._convert_optim_beta_type()

    def log_config(self):
        logger.info("\n" + pformat(self.config, width=500))

    def __getitem__(self, name: str) -> Any:
        return self.config[name]
    
    def __setitem__(self, name: str, value: Any):
        self.config[name] = value

    def __repr__(self):
        return repr(self.config)

    def dict(self):
        return self.config.copy()

    def _convert_optim_beta_type(self):
        if "optimizer" in self.config and "betas" in self.config["optimizer"]:
            self.config["optimizer"]["betas"] = tuple(self.config["optimizer"]["betas"])