"""
# ==============================================
# East Van AI -- AI for the rest of us!
# https://github.com/east-van-ai/ollama-turn
# contact: east-van-ai@proton.me
# license: MIT
# ==============================================

        ollama-turn

Run one turn with a local model through Ollama: pipe a prompt into
'ollama-turn chat MODEL' and the reply comes back. See the models Ollama
has pulled with 'ollama-turn models'.

Run a command with nothing after it for its own page.

piped input:
    'chat' reads its prompt from stdin: a pipe, a here-string, or a
    redirect. The other commands read none.

exit codes:
    0:     success, and documentation
    1:     ollama-turn's own error: Ollama unreachable or refusing, stdin
           missing or unreadable, or a stray argument
    2:     an unknown command, an unknown option, a bad value,
           --content without --json, or --names with --json
"""

import sys
from collections import namedtuple

from . import args, cli_chat, cli_models, errors

# 2 never returns through main(): argparse's error() and the --version action
# call sys.exit() themselves. It exists to be asserted against.
EXIT_OK = 0
EXIT_ERROR = 1
EXIT_ARGPARSE = 2

Command = namedtuple("Command", "bare usage slots action")
"""A command word's answer to being typed alone, its usage line, the slots it
reads, and the action a full invocation runs.

`bare` returns the text for the bare word; `action` runs the command. For
`version`, both read from `version_line`, since running the command answers
the bare word. `models` alone prints its page, and so does its action, unless
--json asks for Ollama's own reply.
"""


def command_page(module, add_command):
    """Return a command's answer to its bare word: its docstring, then its --help."""
    doc = module.__doc__.strip("\n")  # not strip(): the title's indent is layout
    return f"{doc}\n\n{args.command_help(add_command).rstrip()}"


def models_page():
    """Return the `models` page: its docstring and help, then the listing."""
    page = command_page(cli_models, args.add_models)
    return f"{page}\n\n{cli_models.on_this_machine()}"


COMMANDS = {
    "chat": Command(
        lambda: command_page(cli_chat, args.add_chat),
        cli_chat.USAGE,
        cli_chat.SLOTS,
        lambda paths, parsed: cli_chat.run(*paths, parsed),
    ),
    "models": Command(
        models_page,
        cli_models.USAGE,
        cli_models.SLOTS,
        lambda paths, parsed: cli_models.run(parsed, models_page),
    ),
    "version": Command(
        args.version_line,
        "ollama-turn version",
        (),
        lambda paths, parsed: print(args.version_line()),
    ),
}


def usage_error(usage, message):
    """Report a command line ollama-turn could not read, with the matching usage."""
    sys.stdout.flush()
    print(f"ollama-turn: {message}", file=sys.stderr)
    print(f"Usage: {usage}", file=sys.stderr)
    return EXIT_ERROR


def readiness_error(message):
    """Report what the run needed and did not find, with no usage line."""
    sys.stdout.flush()
    print(f"ollama-turn: {message}", file=sys.stderr)
    return EXIT_ERROR


def runtime_error(message):
    """Report a run that stopped partway, naming what was written."""
    sys.stdout.flush()
    print(f"ollama-turn: {message}", file=sys.stderr)
    return EXIT_ERROR


def guarded(call):
    """Run a command's call and turn what it raises into a reported exit code."""
    try:
        call()
    except errors.ReadinessError as failure:
        return readiness_error(str(failure))
    except errors.RuntimeFailure as failure:
        return runtime_error(str(failure))
    return EXIT_OK


def main(argv=None):
    """Parse arguments, run the matching command, return an exit code."""
    tokens = list(sys.argv[1:] if argv is None else argv)

    if not tokens:
        print(f"{__doc__.strip()}\n\n{args.build_parser().format_help().rstrip()}")
        return EXIT_OK

    # A command word and nothing else is a question, and its own page answers.
    if len(tokens) == 1 and tokens[0] in COMMANDS:
        return guarded(lambda: print(COMMANDS[tokens[0]].bare()))

    parser = args.build_parser()
    parsed, extras = parser.parse_known_args(tokens)

    if any(extra.startswith("-") for extra in extras):
        parser.parse_args(tokens)  # argparse names the flag better, exit 2

    # argparse has no "requires", so these pairings are checked here, in its voice.
    if parsed.command == "chat" and parsed.content and not parsed.json:
        args.command_parser(args.add_chat).error("--content needs --json")
    if parsed.command == "models" and parsed.names and parsed.json:
        args.command_parser(args.add_models).error(
            "--names and --json ask for different outputs"
        )

    paths = args.leading_paths(tokens[1:])

    command = COMMANDS[parsed.command]

    if len(paths) < len(command.slots):
        needed = " and ".join(command.slots)
        if len(command.slots) > 1:
            needed = f"both {needed}"
        return usage_error(command.usage, f"{parsed.command} needs {needed}")

    # A word past the slots is a stray, and so is one argparse left over after a flag.
    strays = paths[len(command.slots) :] or extras
    if strays:
        last = command.slots[-1] if command.slots else "it"
        return usage_error(
            command.usage,
            f"{parsed.command} takes nothing after {last}: {strays[0]!r}",
        )

    return guarded(lambda: command.action(paths, parsed))


if __name__ == "__main__":
    sys.exit(main())
