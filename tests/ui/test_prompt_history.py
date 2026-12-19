from __future__ import annotations

import json

import pytest

from kon.ui import prompt_history as ph
from kon.ui.prompt_history import MAX_HISTORY_ENTRIES, PromptHistory


@pytest.fixture(autouse=True)
def _isolate_history(tmp_path, monkeypatch):
    history_file = tmp_path / "prompt-history.jsonl"
    monkeypatch.setattr(ph, "_history_path", lambda: history_file)
    return history_file


def test_append_and_navigate():
    h = PromptHistory()
    h.append("hello")
    h.append("world")

    assert h.navigate(-1, "") == "world"
    assert h.navigate(-1, "world") == "hello"
    assert h.navigate(1, "hello") == "world"
    assert h.navigate(1, "world") == ""


def test_navigate_empty():
    h = PromptHistory()
    assert h.navigate(-1, "") is None


def test_navigate_preserves_draft():
    h = PromptHistory()
    h.append("old")

    result = h.navigate(-1, "my draft")
    assert result == "old"
    result = h.navigate(1, "old")
    assert result == "my draft"


def test_navigate_bounds():
    h = PromptHistory()
    h.append("only")

    assert h.navigate(-1, "") == "only"
    assert h.navigate(-1, "only") is None
    h._reset_index()
    assert h.navigate(1, "") is None


def test_dedup_consecutive():
    h = PromptHistory()
    h.append("same")
    h.append("same")
    assert len(h._entries) == 1


def test_persistence(tmp_path):
    h1 = PromptHistory()
    h1.append("first")
    h1.append("second")

    h2 = PromptHistory()
    assert h2._entries == ["first", "second"]


def test_max_entries_trim(tmp_path):
    h = PromptHistory()
    for i in range(MAX_HISTORY_ENTRIES + 10):
        h.append(f"entry-{i}")

    assert len(h._entries) == MAX_HISTORY_ENTRIES
    assert h._entries[0] == "entry-10"
    assert h._entries[-1] == f"entry-{MAX_HISTORY_ENTRIES + 9}"

    h2 = PromptHistory()
    assert len(h2._entries) == MAX_HISTORY_ENTRIES


def test_corrupt_lines_ignored(tmp_path):
    path = ph._history_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps("good")
        + "\n"
        + "not valid json\n"
        + json.dumps(42)
        + "\n"
        + json.dumps("also good")
        + "\n",
        encoding="utf-8",
    )

    h = PromptHistory()
    assert h._entries == ["good", "also good"]


def test_reverse_search_newest_first_and_advance():
    h = PromptHistory()
    h.append("fix login bug")
    h.append("fix logout")
    h.append("add feature")
    h.begin_search("draft")
    assert h.update_search("fix") == "fix logout"
    assert h.next_search_match() == "fix login bug"
    assert h.next_search_match() == "fix login bug"  # stays at oldest
    assert h.accept_search() == "fix login bug"


def test_reverse_search_case_insensitive_and_cancel_restores_draft():
    h = PromptHistory()
    h.append("Hello World")
    h.begin_search("my draft")
    assert h.update_search("hello") == "Hello World"
    assert h.cancel_search() == "my draft"
    assert not h.is_searching


def test_reverse_search_no_match_keeps_draft_on_accept():
    h = PromptHistory()
    h.append("hello")
    h.begin_search("draft")
    assert h.update_search("zzz") is None
    assert h.accept_search() == "draft"


def test_reverse_search_shortening_query_recomputes():
    h = PromptHistory()
    h.append("apple")
    h.append("apply")
    h.begin_search("")
    query = "appl"
    assert h.update_search(query) == "apply"
    assert h.update_search(query[:-1]) == "apply"  # "app": newest match still "apply"
    assert h.update_search("appz") is None


def test_handle_search_key_is_single_entry_point():
    h = PromptHistory()
    h.append("fix login bug")
    h.append("fix logout")
    assert h.handle_search_key("f", "f", "") == (False, None)
    assert h.handle_search_key("ctrl+r", None, "draft") == (True, None)
    assert h.handle_search_key("f", "f", "") == (True, "fix logout")
    assert h.handle_search_key("i", "i", "") == (True, "fix logout")
    assert h.handle_search_key("x", "x", "") == (True, "fix logout")
    assert h.handle_search_key("ctrl+r", None, "") == (True, "fix login bug")
    assert h.handle_search_key("backspace", None, "") == (True, "fix logout")
    assert h.handle_search_key("up", None, "") == (True, None)  # swallowed
    assert h.handle_search_key("enter", None, "") == (False, None)  # binding handles it
    assert h.handle_search_key("escape", None, "") == (False, None)
