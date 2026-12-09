"""The command line's vocabulary: the parser, the subparsers, and the version line."""

import argparse
from importlib import metadata

from . import cli_chat, cli_models

PROG = "ollama-turn"

# argparse colours help on a terminal. ollama-turn's help stays plain.
MONOCHROME = {"color": False}


def leading_paths(tokens):
    """Return the tokens ahead of the first flag."""
    paths = []
    for token in tokens:
        if token.startswith("-"):
            break
        paths.append(token)
    return paths


def installed_version():
    """Return the version of the installed ollama-turn distribution."""
    try:
        return metadata.version("ollama-turn")
    except metadata.PackageNotFoundError:
        return "unknown (not installed)"


def version_line():
    """Return the program name and the installed version on one line."""
    return f"{PROG} {installed_version()}"


def add_chat(subparsers):
    """Add the `chat` subparser and return it.

    MODEL is optional to argparse, so a missing one is ollama-turn's own
    `chat needs MODEL`, exit 1.
    """
    chat = subparsers.add_parser(
        "chat", help=cli_chat.HELP, usage=cli_chat.USAGE, allow_abbrev=False
    )
    group = chat.add_argument_group("arguments")
    group.add_argument("model", nargs="?", metavar="MODEL", help=cli_chat.MODEL_HELP)
    chat.add_argument("--json", action="store_true", help=cli_chat.JSON_HELP)
    chat.add_argument("--content", action="store_true", help=cli_chat.CONTENT_HELP)
    return chat


def add_models(subparsers):
    """Add the `models` subparser and return it."""
    models = subparsers.add_parser(
        "models", help=cli_models.HELP, usage=cli_models.USAGE, allow_abbrev=False
    )
    models.add_argument("--json", action="store_true", help=cli_models.JSON_HELP)
    models.add_argument("--names", action="store_true", help=cli_models.NAMES_HELP)
    return models


def build_parser():
    """Build the parser for every command.

    `--version` stays on the top-level parser alone, so asking a command for
    the version is an unknown flag and exits 2.
    """
    parser = argparse.ArgumentParser(
        prog=PROG,
        usage="\n       ".join([cli_chat.USAGE, cli_models.USAGE, f"{PROG} version"]),
        allow_abbrev=False,
        **MONOCHROME,
    )
    parser.add_argument(
        "--version",
        action="version",
        version=version_line(),
        help="print the installed version and exit",
    )
    # Without prog=, a command's own error names the root's whole usage block.
    subparsers = parser.add_subparsers(
        dest="command", metavar="COMMAND", required=True, prog=PROG
    )
    add_chat(subparsers)
    add_models(subparsers)
    subparsers.add_parser(
        "version", help="print the installed version and exit", allow_abbrev=False
    )
    return parser


def command_parser(add_command):
    """Return one command's own parser, standing alone, for its help and its errors."""
    subparsers = argparse.ArgumentParser(prog=PROG, **MONOCHROME).add_subparsers()
    return add_command(subparsers)


def command_help(add_command):
    """Return one command's own `--help` text, as argparse prints it."""
    return command_parser(add_command).format_help()
