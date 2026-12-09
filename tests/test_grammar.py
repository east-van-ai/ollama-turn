"""The accepted command line, pinned.

A command line that drifts from the documented grammar still parses. It just
means something else, so nothing fails on its own when the shape moves. That
is what this file is for.
"""

import pytest

from ollama_turn import args, cli, cli_chat, cli_models
from ollama_turn.cli import EXIT_ARGPARSE, EXIT_ERROR, EXIT_OK

#: Every command with the add_* function that builds its subparser.
SUBPARSERS = {
    "chat": (cli_chat, args.add_chat),
    "models": (cli_models, args.add_models),
}


@pytest.fixture
def unreached(monkeypatch):
    """Make every command's action fail the test if it is ever reached."""

    def reached(*arguments):
        raise AssertionError("the action ran")

    for word, command in cli.COMMANDS.items():
        if word != "version":
            monkeypatch.setitem(cli.COMMANDS, word, command._replace(action=reached))


def test_bare_tool_prints_banner_then_help(run):
    """Bare ollama-turn prints the banner, then the root --help."""
    code, out, err = run()
    assert code == EXIT_OK
    assert out.startswith("# ===")
    assert out.rstrip().endswith(args.build_parser().format_help().rstrip())
    assert err == ""


def test_bare_models_prints_its_page_then_the_listing(run, unreached, ollama):
    """Bare models prints its docstring and its help, then what Ollama has."""
    ollama.models = ["granite4:3b"]
    code, out, err = run("models")
    assert code == EXIT_OK
    assert out.startswith("        ollama-turn -- models\n")
    help_text = args.command_help(args.add_models).rstrip()
    assert out.endswith(
        f"{help_text}\n\non this machine:\n"
        "  NAME         PARAMS  CONTEXT  CAPABILITIES\n"
        "  granite4:3b       -        -  -\n"
    )
    assert err == ""


@pytest.mark.parametrize("word", sorted(SUBPARSERS))
def test_command_help_starts_with_usage(run, word):
    """`ollama-turn COMMAND --help` opens on the row's own usage line."""
    module, _add = SUBPARSERS[word]
    code, out, _err = run(word, "--help")
    assert code == EXIT_OK
    assert out.startswith(f"usage: {module.USAGE}\n")


def test_bare_chat_prints_its_page(run, unreached):
    """Bare chat prints its docstring, then its help, and nothing else."""
    code, out, err = run("chat")
    assert code == EXIT_OK
    assert out.startswith("        ollama-turn -- chat\n")
    assert out.endswith(args.command_help(args.add_chat).rstrip() + "\n")
    assert err == ""


def test_root_usage_joins_every_command():
    """The root usage lists each command's USAGE, so it cannot drift from them."""
    usage = args.build_parser().format_usage()
    assert cli_chat.USAGE in usage
    assert cli_models.USAGE in usage
    assert "ollama-turn version" in usage


@pytest.mark.parametrize(
    "tokens, message, usage",
    [
        (("chat", "--json"), "chat needs MODEL", cli_chat.USAGE),
        (("chat", "m", "x"), "chat takes nothing after MODEL: 'x'", cli_chat.USAGE),
        (
            ("chat", "m", "--json", "x"),
            "chat takes nothing after MODEL: 'x'",
            cli_chat.USAGE,
        ),
        (
            ("chat", "m", "x", "--json"),
            "chat takes nothing after MODEL: 'x'",
            cli_chat.USAGE,
        ),
        (("models", "x"), "models takes nothing after it: 'x'", cli_models.USAGE),
        (
            ("models", "--json", "x"),
            "models takes nothing after it: 'x'",
            cli_models.USAGE,
        ),
        (
            ("models", "x", "--json"),
            "models takes nothing after it: 'x'",
            cli_models.USAGE,
        ),
        (
            ("models", "--names", "x"),
            "models takes nothing after it: 'x'",
            cli_models.USAGE,
        ),
        (
            ("version", "x"),
            "version takes nothing after it: 'x'",
            "ollama-turn version",
        ),
    ],
)
def test_slot_errors(run, unreached, tokens, message, usage):
    """A missing or stray argument names itself and prints the row's usage."""
    code, out, err = run(*tokens)
    assert code == EXIT_ERROR
    assert out == ""
    assert err == f"ollama-turn: {message}\nUsage: {usage}\n"


@pytest.mark.parametrize(
    "tokens",
    [
        ("nope",),
        ("chat", "m", "--nope"),
        ("chat", "--nope"),
        ("chat", "m", "--js"),
        ("models", "--nope"),
        ("models", "--js"),
        ("version", "--json"),
        ("search",),
        ("--nope",),
    ],
)
def test_unknown_command_or_flag_is_argparse(run, unreached, tokens):
    """An unknown command or flag is argparse's own error, exit 2."""
    code, _out, err = run(*tokens)
    assert code == EXIT_ARGPARSE
    prefixes = ("ollama-turn: error:", f"ollama-turn {tokens[0]}: error:")
    assert err.splitlines()[-1].startswith(prefixes)


@pytest.mark.parametrize(
    "tokens",
    [
        ("chat", "m", "--content"),
        ("chat", "--content"),
        ("chat", "--content", "m"),
    ],
)
def test_content_without_json_is_a_usage_error(run, unreached, tokens):
    """--content alone would do nothing, so it is argparse's error, exit 2."""
    code, out, err = run(*tokens)
    assert code == EXIT_ARGPARSE
    assert out == ""
    assert err == (
        f"usage: {cli_chat.USAGE}\nollama-turn chat: error: --content needs --json\n"
    )


@pytest.mark.parametrize(
    "tokens", [("models", "--names", "--json"), ("models", "--json", "--names")]
)
def test_names_with_json_is_a_usage_error(run, unreached, tokens):
    """--names and --json ask for different outputs, so the pair is exit 2."""
    code, out, err = run(*tokens)
    assert code == EXIT_ARGPARSE
    assert out == ""
    assert err == (
        f"usage: {cli_models.USAGE}\n"
        "ollama-turn models: error: --names and --json ask for different outputs\n"
    )


def test_no_flag_abbreviates(run):
    """`--vers` is not `--version`: abbreviation is off from the first commit."""
    code, _out, _err = run("--vers")
    assert code == EXIT_ARGPARSE
