"""Tests for injectable config functionality."""

from contextvars import copy_context

import pytest

from kon import (
    Config,
    config,
    get_config,
    reload_config,
    reset_config,
    set_config,
    set_permissions_mode,
)


def test_config_proxy_delegates_to_get_config():
    """Test that the module-level config proxy delegates to get_config()."""
    cfg = get_config()
    assert config.llm.default_thinking_level == cfg.llm.default_thinking_level
    assert config.ui.colors.dim == cfg.ui.colors.dim


def test_set_config_injects_custom_config():
    """Test that set_config() allows injecting a custom config."""
    original_model = config.llm.default_thinking_level

    custom_data = {"llm": {"default_thinking_level": "high"}}
    custom_config = Config(custom_data)
    set_config(custom_config)

    try:
        assert config.llm.default_thinking_level == "high"
        assert get_config().llm.default_thinking_level == "high"
    finally:
        reset_config()

    assert config.llm.default_thinking_level == original_model


def test_reset_config_clears_cache():
    """Test that reset_config() clears the cached config."""
    original_model = config.llm.default_thinking_level

    custom_data = {"llm": {"default_thinking_level": "medium"}}
    set_config(Config(custom_data))

    assert config.llm.default_thinking_level == "medium"

    reset_config()

    assert config.llm.default_thinking_level == original_model


def test_reload_config_reloads_from_file():
    """Test that reload_config() reloads the config from file."""
    custom_data = {"llm": {"default_thinking_level": "low"}}
    set_config(Config(custom_data))

    assert config.llm.default_thinking_level == "low"

    reloaded = reload_config()

    assert reloaded.llm.default_thinking_level != "will-be-replaced"
    assert config.llm.default_thinking_level == reloaded.llm.default_thinking_level


def test_set_permissions_mode_updates_existing_context(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    reset_config()

    try:
        get_config().permissions.mode = "prompt"
        worker_context = copy_context()
        worker_config = worker_context.run(get_config)

        set_permissions_mode("auto")

        assert worker_config.permissions.mode == "auto"
        assert worker_context.run(get_config).permissions.mode == "auto"
        assert config.permissions.mode == "auto"
    finally:
        reset_config()


def test_config_injection_for_testing():
    """Test a common testing pattern: inject config, run test, restore."""
    original_dim = config.ui.colors.dim

    test_config = Config({"ui": {"theme": "tokyo-night"}})
    set_config(test_config)

    try:
        assert config.ui.colors.dim == "#828bb8"
    finally:
        reset_config()

    assert config.ui.colors.dim == original_dim


@pytest.fixture
def custom_config():
    """Fixture that provides a custom config and resets after test."""
    test_data = {"llm": {"default_thinking_level": "high"}, "ui": {"theme": "catppuccin-latte"}}
    test_config = Config(test_data)
    set_config(test_config)
    yield test_config
    reset_config()


def test_config_with_fixture(custom_config):
    """Test using a pytest fixture for config injection."""
    assert config.llm.default_thinking_level == "high"
    assert config.llm.default_thinking_level == "high"
    assert config.ui.colors.accent == "#1e66f5"
