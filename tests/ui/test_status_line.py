from typing import Any, cast

from rich.style import Style

from kon.ui.widgets import StatusLine


class _FakeLabel:
    def __init__(self) -> None:
        self.content = None
        self.layout_values: list[bool] = []

    def update(self, content="", *, layout: bool = True) -> None:
        self.content = content
        self.layout_values.append(layout)


def test_status_line_interrupt_hint_bolds_esc():
    status = StatusLine()
    status._status = "running"

    rendered = status._render_spinner()

    assert rendered.plain.endswith(" Working... (esc to interrupt)")
    esc_span = next(
        span for span in rendered.spans if rendered.plain[span.start : span.end] == "esc"
    )
    esc_style = (
        esc_span.style if isinstance(esc_span.style, Style) else Style.parse(str(esc_span.style))
    )
    assert esc_style.bold is True


def test_status_line_renders_waiting_for_model_message():
    status = StatusLine()
    status._status = "waiting"

    rendered = status._render_spinner()

    assert rendered.plain.endswith(" Sent — waiting for model... (esc to interrupt)")


def test_status_line_formats_without_turn_tps(monkeypatch):
    status = StatusLine()
    status._start_time = 100.0
    status._tool_calls = 1

    monkeypatch.setattr("kon.ui.widgets.time.time", lambda: 104.0)

    rendered = status._format_complete_status()
    assert rendered.plain == "4s • 1x"


def test_exit_hint_updates_layout() -> None:
    status = StatusLine()
    label = _FakeLabel()
    status._hint_label = cast(Any, label)

    status.show_exit_hint()

    assert cast(Any, label.content).plain == "ctrl+c again to exit"
    assert label.layout_values == [True]


def test_delete_session_hint_updates_layout() -> None:
    status = StatusLine()
    label = _FakeLabel()
    status._hint_label = cast(Any, label)

    status.show_delete_session_hint()

    assert cast(Any, label.content).plain == "ctrl+d again to delete session"
    assert label.layout_values == [True]


def test_status_line_shows_elapsed_seconds_for_waiting_and_working(monkeypatch):
    monkeypatch.setattr("kon.ui.widgets.time.time", lambda: 107.9)
    for status_name, label in [
        ("waiting", "Sent \u2014 waiting for model..."),
        ("running", "Working..."),
    ]:
        status = StatusLine()
        status._status = status_name
        status._start_time = 100.0
        rendered = status._render_spinner()
        assert f"{label} \u2022 7s (esc to interrupt)" in rendered.plain


def test_format_elapsed_uses_minutes_at_60_seconds_and_never_60_seconds():
    assert StatusLine._format_elapsed(0) == "0s"
    assert StatusLine._format_elapsed(59) == "59s"
    assert StatusLine._format_elapsed(60) == "1m 0s"
    assert StatusLine._format_elapsed(119) == "1m 59s"
    assert StatusLine._format_elapsed(125) == "2m 5s"


def test_complete_status_shows_minutes_for_long_turns(monkeypatch):
    status = StatusLine()
    status._start_time = 100.0
    status._tool_calls = 2
    monkeypatch.setattr("kon.ui.widgets.time.time", lambda: 165.9)
    assert status._format_complete_status().plain == "1m 5s \u2022 2x"
