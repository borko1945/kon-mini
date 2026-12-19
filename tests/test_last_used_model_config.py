from pathlib import Path

from kon.config import clear_last_used_model, get_config, reset_config, set_last_used_model


def test_set_last_used_model_persists_provider(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    reset_config()
    set_last_used_model("model-x", "local")
    assert get_config().llm.last_used_provider == "local"
    assert get_config().llm.last_used_model == "model-x"
    reset_config()
    assert get_config().llm.last_used_model == "model-x"
    assert get_config().llm.last_used_provider == "local"


def test_clear_last_used_model_empties_both(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    reset_config()
    set_last_used_model("model-x", "local")
    clear_last_used_model()
    assert get_config().llm.last_used_provider == ""
    assert get_config().llm.last_used_model == ""
    reset_config()
    assert get_config().llm.last_used_model == ""
    assert get_config().llm.last_used_provider == ""


def test_provider_config_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    reset_config()
    cfg = get_config()
    assert cfg.llm.providers == []
    assert not hasattr(cfg.llm, "default_base_url")
    assert not hasattr(cfg.llm, "auth")
