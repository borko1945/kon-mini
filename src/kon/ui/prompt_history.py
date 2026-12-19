from __future__ import annotations

import json
from pathlib import Path

from kon import get_config_dir

MAX_HISTORY_ENTRIES = 50


def _history_path() -> Path:
    return get_config_dir() / "prompt-history.jsonl"


class PromptHistory:
    def __init__(self) -> None:
        self._entries: list[str] = []
        self._index: int = 0
        self._draft: str = ""
        self._searching = False
        self._search_query = ""
        self._search_matches: list[str] = []
        self._search_pos = -1
        self._load()

    def _load(self) -> None:
        path = _history_path()
        if not path.exists():
            return
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            return
        lines: list[str] = []
        for line in text.strip().split("\n"):
            if not line:
                continue
            try:
                entry = json.loads(line)
            except (json.JSONDecodeError, ValueError):
                continue
            if isinstance(entry, str) and entry:
                lines.append(entry)
        self._entries = lines[-MAX_HISTORY_ENTRIES:]
        if len(lines) > MAX_HISTORY_ENTRIES:
            self._rewrite()

    def _rewrite(self) -> None:
        path = _history_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            content = "\n".join(json.dumps(e) for e in self._entries) + "\n"
            path.write_text(content, encoding="utf-8")
        except OSError:
            pass

    def _append_to_file(self, entry: str) -> None:
        path = _history_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        except OSError:
            pass

    def append(self, text: str) -> None:
        if not text:
            return
        if self._entries and self._entries[-1] == text:
            self._reset_index()
            return
        self._entries.append(text)
        trimmed = len(self._entries) > MAX_HISTORY_ENTRIES
        if trimmed:
            self._entries = self._entries[-MAX_HISTORY_ENTRIES:]
            self._rewrite()
        else:
            self._append_to_file(text)
        self._reset_index()

    @property
    def is_browsing(self) -> bool:
        return self._index != 0

    def _reset_index(self) -> None:
        self._index = 0
        self._draft = ""

    @property
    def is_searching(self) -> bool:
        return self._searching

    @property
    def search_query(self) -> str:
        return self._search_query

    @property
    def search_match(self) -> str | None:
        if 0 <= self._search_pos < len(self._search_matches):
            return self._search_matches[self._search_pos]
        return None

    def begin_search(self, current_text: str) -> None:
        self._searching = True
        self._search_query = ""
        self._search_matches = []
        self._search_pos = -1
        self._draft = current_text

    def handle_search_key(
        self, key: str, character: str | None, current_text: str
    ) -> tuple[bool, str | None]:
        # The one place search keys are interpreted. Returns (handled, text to
        # show); text is None when the current textarea content should stay.
        if not self._searching:
            if key != "ctrl+r":
                return False, None
            self.begin_search(current_text)
            return True, None
        if key in ("enter", "escape"):
            return False, None  # handled by the InputBox submit/cancel bindings
        if key == "ctrl+r":
            return True, self.next_search_match()
        if key == "backspace":
            return True, self.update_search(self._search_query[:-1])
        if character and len(character) == 1 and character.isprintable():
            return True, self.update_search(self._search_query + character)
        return True, None  # swallow other keys (up/down/tab/...) while searching

    def update_search(self, query: str) -> str | None:
        self._search_query = query
        needle = query.lower()
        self._search_matches = (
            [e for e in reversed(self._entries) if needle in e.lower()] if needle else []
        )
        self._search_pos = 0 if self._search_matches else -1
        return self.search_match

    def next_search_match(self) -> str | None:
        if self._search_pos < len(self._search_matches) - 1:
            self._search_pos += 1
        return self.search_match

    def accept_search(self) -> str:
        result = self.search_match or self._draft
        self._end_search()
        return result

    def cancel_search(self) -> str:
        result = self._draft
        self._end_search()
        return result

    def _end_search(self) -> None:
        self._searching = False
        self._search_query = ""
        self._search_matches = []
        self._search_pos = -1
        self._reset_index()

    def navigate(self, direction: int, current_text: str) -> str | None:
        if not self._entries:
            return None

        if self._index == 0:
            self._draft = current_text

        new_index = self._index + direction

        if new_index > 0 or abs(new_index) > len(self._entries):
            return None

        self._index = new_index

        if self._index == 0:
            return self._draft

        return self._entries[self._index]
