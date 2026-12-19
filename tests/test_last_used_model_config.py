from pathlib import Path

from kon.config import get_config, reset_config, set_last_used_model


def test_last_used_model_defaults_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    reset_config()
    assert get_config().llm.last_used_model == ""


def test_set_last_used_model_persists(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    reset_config()
    set_last_used_model("model-x")
    assert get_config().llm.last_used_model == "model-x"
    reset_config()
    assert get_config().llm.last_used_model == "model-x"
