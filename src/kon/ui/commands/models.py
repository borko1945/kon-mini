"""/model command - listing and switching models."""

from __future__ import annotations

from ...config import get_config
from ...llm import Model
from ..chat import ChatLog
from ..floating_list import ListItem
from ..selection_mode import SelectionMode
from ..widgets import InfoBar
from .base import CommandSupport


class ModelCommands(CommandSupport):
    def _handle_model_command(self, args: str) -> None:
        hidden = {entry.strip() for entry in get_config().ui.hidden_models if entry.strip()}
        models = self._runtime.list_models()
        # Filter out hidden models, but always keep the currently active model
        # so its selection state is visible in the picker.
        if hidden:
            models = [m for m in models if m.id not in hidden or m.id == self._runtime.model]
        if not models:
            self.notify("No models configured", title="Models", timeout=3, severity="warning")
            return

        models.sort(key=lambda m: m.id)

        items: list[ListItem] = []
        for m in models:
            # All discovered models share one endpoint, so the caption
            # only carries per-model capability information.
            caption = "[no-vision]" if not m.supports_images else ""
            label = f"{m.id} ✓" if m.id == self._runtime.model else m.id
            items.append(ListItem(value=m, label=label, description=caption))

        self._show_selection_picker(items, SelectionMode.MODEL)

    def _select_model(self, model: Model) -> None:
        chat = self.query_one("#chat-log", ChatLog)
        info_bar = self.query_one("#info-bar", InfoBar)

        try:
            self._runtime.switch_model(model)
        except ValueError as e:
            chat.add_info_message(str(e), error=True)
            return
        self._sync_runtime_state()

        info_bar.set_model(model.id, model.context_window)

        chat.add_info_message(f"Model changed to {model.id}")
