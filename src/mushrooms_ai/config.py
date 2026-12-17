"""Strict, typed configuration loaded from YAML.

Every config section subclasses `StrictModel`, so a config file fails loudly at load
time on a typo'd key (`extra="forbid"`), a wrong type (`strict=True`, no silent
"3" -> 3 coercion), or a later mutation (`frozen=True`).
"""

import json
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict


class StrictModel(BaseModel):
    """Base for every config section."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        validate_default=True,
    )


class Config(StrictModel):
    """Root config.

    Defaults live here, in the models, not in a shared YAML file: each file in `configs/`
    holds only what that experiment changes. Nested sections are filled from partial
    mappings, so `optim: {lr: 3.0e-4}` overrides `lr` and keeps every other optimiser
    default. Declare sections with a factory default so a file may omit them entirely:

        optim: OptimConfig = Field(default_factory=OptimConfig)
    """


def load_yaml[M: StrictModel](model: type[M], path: Path) -> M:
    """Load a YAML file and validate it as `model`. An empty file means "all defaults"."""
    data: object = yaml.safe_load(path.read_text(encoding="utf-8"))
    if data is None:
        return model()
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping, got {type(data).__name__}")
    # Validate in JSON mode: still strict, but accepts the forms YAML can express
    # (str -> Path, list -> tuple), which Python-mode strict validation rejects.
    return model.model_validate_json(json.dumps(data))


def load_config(path: Path) -> Config:
    """Load the root config from a YAML file."""
    return load_yaml(Config, path)
