from kon.cli import build_parser


def test_cli_auth_flag_accepts_valid_values() -> None:
    args = build_parser().parse_args(["--auth-mode", "none"])

    assert args.auth_mode == "none"


def test_cli_auth_flag_defaults_to_none_when_omitted() -> None:
    args = build_parser().parse_args([])

    assert args.auth_mode is None
    assert args.insecure_skip_verify is False


def test_insecure_skip_verify_flag_sets_true() -> None:
    args = build_parser().parse_args(["--insecure-skip-verify"])

    assert args.insecure_skip_verify is True
