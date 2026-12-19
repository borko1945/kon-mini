import pytest
from textual.app import App, ComposeResult
from textual.widgets import Label, TextArea

from kon.ui import prompt_history as ph
from kon.ui.input import InputBox


class SearchApp(App):
    def compose(self) -> ComposeResult:
        yield InputBox()


@pytest.mark.asyncio
async def test_ctrl_r_search(tmp_path, monkeypatch):
    monkeypatch.setattr(ph, "_history_path", lambda: tmp_path / "h.jsonl")
    app = SearchApp()
    async with app.run_test() as pilot:
        box = app.query_one(InputBox)
        box._add_to_history("fix login bug")
        box._add_to_history("fix logout")
        box._set_textarea_text("my draft")
        await pilot.press("ctrl+r", "f", "i", "x")
        assert box.query_one("#input-textarea", TextArea).text == "fix logout"
        assert str(box.query_one("#input-prefix", Label).content) == "(reverse-i-search)`fix`': "
        await pilot.press("ctrl+r")
        assert box.query_one("#input-textarea", TextArea).text == "fix login bug"
        await pilot.press("enter")  # accept, not submit
        assert box.query_one("#input-textarea", TextArea).text == "fix login bug"
        await pilot.press("ctrl+r", "z", "z")  # no match: preview kept, query shown
        assert box.query_one("#input-textarea", TextArea).text == "fix login bug"
        await pilot.press("escape")  # draft is the accepted text
        assert box.query_one("#input-textarea", TextArea).text == "fix login bug"
