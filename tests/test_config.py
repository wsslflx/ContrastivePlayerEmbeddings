from __future__ import annotations

import pydantic
import pytest

from women_player_embedding.config import Config, dump_config, load_config


def test_defaults_validate() -> None:
    cfg = Config()
    assert len(cfg.data.competitions) == 5
    assert cfg.data.raw_dir.parts[-2:] == ("raw", "statsbomb")


def test_unknown_key_fails(tmp_path) -> None:
    p = tmp_path / "bad.yaml"
    p.write_text("train:\n  learning_rate: 0.1\n")  # typo of `lr`
    with pytest.raises(pydantic.ValidationError):
        load_config(p)


def test_frozen() -> None:
    cfg = Config()
    with pytest.raises(pydantic.ValidationError):
        cfg.train.lr = 1.0  # ty: ignore[invalid-assignment]


def test_yaml_roundtrip(tmp_path) -> None:
    cfg = Config(run_name="roundtrip")
    p = tmp_path / "cfg.yaml"
    dump_config(cfg, p)
    assert load_config(p) == cfg


def test_env_override(monkeypatch) -> None:
    monkeypatch.setenv("WPE_TRAIN__LR", "0.5")
    assert Config().train.lr == 0.5


def test_repo_default_config_loads() -> None:
    load_config("configs/default.yaml")


def test_env_overrides_yaml(tmp_path, monkeypatch) -> None:
    p = tmp_path / "cfg.yaml"
    p.write_text("run_name: from-yaml\ntrain:\n  lr: 0.1\n  seed: 7\n")
    monkeypatch.setenv("WPE_RUN_NAME", "from-env")
    monkeypatch.setenv("WPE_TRAIN__LR", "0.5")
    cfg = load_config(p)
    assert cfg.run_name == "from-env"
    assert cfg.train.lr == 0.5
    assert cfg.train.seed == 7  # untouched YAML value in the same section survives
