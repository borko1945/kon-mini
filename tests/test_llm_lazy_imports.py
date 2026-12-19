import subprocess
import sys

import pytest

from kon.llm import BaseProvider
from kon.llm.base import ProviderConfig
from kon.runtime import create_provider


def _modules_loaded_after(import_target: str) -> set[str]:
    code = f"import {import_target}\nimport sys\nprint('\\n'.join(sys.modules))"
    out = subprocess.check_output([sys.executable, "-c", code], text=True)
    return set(out.splitlines())


def _module_loaded(loaded: set[str], module_name: str) -> bool:
    return any(name == module_name or name.startswith(f"{module_name}.") for name in loaded)


@pytest.mark.parametrize(
    "import_target", ["kon.llm", "kon.ui.app", "kon.cli", "kon.headless", "kon.runtime"]
)
def test_import_does_not_load_provider_sdks(import_target):
    loaded = _modules_loaded_after(import_target)
    assert not _module_loaded(loaded, "openai")


@pytest.mark.parametrize("import_target", ["kon.cli", "kon.headless"])
def test_import_does_not_load_textual(import_target):
    loaded = _modules_loaded_after(import_target)
    assert not _module_loaded(loaded, "textual")


def test_create_provider_returns_chat_completions_provider(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    provider = create_provider(ProviderConfig(model="some-model"))
    assert provider.__class__.__name__ == "OpenAICompletionsProvider"
    assert isinstance(provider, BaseProvider)
