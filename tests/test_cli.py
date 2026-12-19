import sys

import pytest

from kon.cli import build_parser, main


def test_prompt_flag_takes_value():
    assert build_parser().parse_args(["-p", "hi"]).prompt == "hi"


def test_bare_prompt_flag_means_stdin():
    assert build_parser().parse_args(["-p"]).prompt == "-"


def test_no_provider_flag():
    args = build_parser().parse_args([])
    assert not hasattr(args, "provider")


def test_removed_startup_flags_are_rejected():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--model", "x"])
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--api-key", "x"])
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--base-url", "x"])
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--auth-mode", "none"])


@pytest.mark.parametrize("flag", [["-c"], ["-r", "abc123"]])
def test_resume_flags_rejected_with_prompt(monkeypatch, flag):
    monkeypatch.setattr(sys, "argv", ["kon", "-p", "x", *flag])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
