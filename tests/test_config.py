from pathlib import Path

import pytest
from pydantic import Field, ValidationError

from mushrooms_ai.config import StrictModel, load_config, load_yaml

CONFIGS_DIR = Path(__file__).resolve().parents[1] / "configs"


class _Section(StrictModel):
    lr: float = 1e-3
    epochs: int = 10
    data_dir: Path = Path("data")
    image_size: tuple[int, int] = (224, 224)


class _Optim(StrictModel):
    lr: float = 1e-3
    weight_decay: float = 0.05


class _Root(StrictModel):
    optim: _Optim = Field(default_factory=_Optim)
    epochs: int = 10


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "cfg.yaml"
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize("path", sorted(CONFIGS_DIR.glob("*.yaml")), ids=lambda p: p.name)
def test_repo_configs_load(path: Path) -> None:
    load_config(path)


def test_empty_file_gives_defaults(tmp_path: Path) -> None:
    assert load_yaml(_Section, _write(tmp_path, "")) == _Section()


def test_yaml_forms_are_accepted(tmp_path: Path) -> None:
    cfg = load_yaml(_Section, _write(tmp_path, "data_dir: /tmp/x\nimage_size: [256, 256]\n"))
    assert cfg.data_dir == Path("/tmp/x")
    assert cfg.image_size == (256, 256)


def test_unknown_key_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        load_yaml(_Section, _write(tmp_path, "epoch: 5\n"))


def test_wrong_type_is_not_coerced(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        load_yaml(_Section, _write(tmp_path, 'epochs: "5"\n'))


def test_yaml_sci_notation_without_dot_is_caught(tmp_path: Path) -> None:
    # PyYAML reads `1e-4` as a *string*; strict mode turns that silent bug into an error.
    with pytest.raises(ValidationError):
        load_yaml(_Section, _write(tmp_path, "lr: 1e-4\n"))


def test_config_is_frozen() -> None:
    cfg = _Section()
    with pytest.raises(ValidationError):
        cfg.epochs = 3  # pyrefly: ignore[read-only]


def test_non_mapping_top_level_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="must be a mapping"):
        load_yaml(_Section, _write(tmp_path, "- a\n- b\n"))


def test_partial_nested_section_keeps_other_defaults(tmp_path: Path) -> None:
    cfg = load_yaml(_Root, _write(tmp_path, "optim:\n  lr: 3.0e-4\n"))
    assert cfg.optim.lr == 3e-4
    assert cfg.optim.weight_decay == 0.05
    assert cfg.epochs == 10


def test_omitted_section_gets_defaults(tmp_path: Path) -> None:
    assert load_yaml(_Root, _write(tmp_path, "epochs: 3\n")).optim == _Optim()


def test_unknown_key_in_nested_section_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="optim.lrr"):
        load_yaml(_Root, _write(tmp_path, "optim:\n  lrr: 3.0e-4\n"))
