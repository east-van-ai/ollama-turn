"""The version line and plain help."""

import pytest

from ollama_turn import args
from ollama_turn.cli import EXIT_ARGPARSE, EXIT_OK


@pytest.mark.parametrize("tokens", [("version",), ("--version",)])
def test_version_both_ways(run, tokens):
    """`version` and `--version` print the same line from installed metadata."""
    code, out, _err = run(*tokens)
    assert code == EXIT_OK
    assert out == f"{args.version_line()}\n"
    assert out.startswith("ollama-turn 0.")


def test_version_on_a_command_is_unknown(run):
    """`--version` lives on the root parser alone."""
    code, _out, _err = run("models", "--version")
    assert code == EXIT_ARGPARSE


@pytest.mark.parametrize("tokens", [(), ("--help",), ("chat",), ("models",)])
def test_help_has_no_colour(run, monkeypatch, tokens):
    """With FORCE_COLOR=1, no page carries an escape code."""
    monkeypatch.setenv("FORCE_COLOR", "1")
    code, out, _err = run(*tokens)
    assert code == EXIT_OK
    assert "\x1b[" not in out


@pytest.mark.parametrize("tokens", [(), ("chat",), ("models",)])
def test_help_has_no_backtick(run, tokens):
    """A page quotes command words in single quotes, never Markdown backticks."""
    code, out, _err = run(*tokens)
    assert code == EXIT_OK
    assert "`" not in out
