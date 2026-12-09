"""
        ollama-turn -- models

https://github.com/east-van-ai/ollama-turn

See the models Ollama has pulled on this machine. Typed alone, 'models'
prints this page, then the models under "on this machine:", sorted.

--json:
    For a program, not a person. Prints Ollama's own /api/tags reply
    as it came: Ollama's order, each model's whole entry. When Ollama
    cannot be reached or refuses, prints nothing, writes one line to
    stderr, and exits nonzero.

--names:
    For a program, not a person. Prints the names of the models
    Ollama has pulled, one per line, in the order this page lists
    them, and nothing else. Nothing pulled prints nothing. When
    Ollama cannot be reached or refuses, prints nothing, writes one
    line to stderr, and exits nonzero. Not with --json.

environment:
    OLLAMA_HOST:   where Ollama listens (default: http://localhost:11434,
                   Ollama's own). Ollama's own command reads it too.

columns:
    NAME:          the model, as chat MODEL takes it
    PARAMS:        the parameter count
    CONTEXT:       the most the model was trained for, in tokens. Ollama
                   loads it with a far smaller window unless a request
                   sets options.num_ctx.
    CAPABILITIES:  what Ollama will run it for: completion for chat,
                   tools for tool calls, embedding for vectors

    A dash in any column means Ollama did not say.
"""

import sys

from . import ollama
from .errors import ReadinessError

HELP = "see Ollama's models"
JSON_HELP = "print Ollama's /api/tags reply as it came, for programs"
NAMES_HELP = "print the pulled models' names, one per line, for programs"
USAGE = "ollama-turn models [--json | --names]"
SLOTS = ()

HEADING = "on this machine:"
NONE_YET = "none yet. Pull one: ollama pull MODEL"
HEADER = ("NAME", "PARAMS", "CONTEXT", "CAPABILITIES")
MISSING = "-"


def columns(model):
    """Return one model's four cells, as text, from its `/api/tags` entry."""
    details = model.get("details") or {}
    context = details.get("context_length")
    return (
        model["name"],
        details.get("parameter_size") or MISSING,
        MISSING if context is None else str(context),
        ", ".join(model.get("capabilities") or []) or MISSING,
    )


def table(models):
    """Return the header and one line per model, two spaces in, columns aligned.

    The name pads to the longest name. PARAMS and CONTEXT align right, so
    the digits line up. CAPABILITIES is last and never padded.
    """
    rows = [HEADER, *(columns(model) for model in models)]
    widths = [max(len(row[i]) for row in rows) for i in range(3)]
    return [
        f"  {name:<{widths[0]}}  {params:>{widths[1]}}  "
        f"{context:>{widths[2]}}  {capabilities}"
        for name, params, context, capabilities in rows
    ]


def on_this_machine():
    """Return the page's listing: the models Ollama has pulled.

    The page is documentation and never fails, so Ollama down or nothing
    pulled each become a line in the listing.
    """
    try:
        models = ollama.list_models()
    except ReadinessError as state:
        return f"{HEADING}\n  {state}"
    if not models:
        return f"{HEADING}\n  {NONE_YET}"
    return "\n".join([HEADING, *table(models)])


def run(parsed, page):
    """Print the models page, Ollama's own reply under --json, or the names under --names.

    PAGE returns the page text. A failure under --json or --names is raised,
    not printed, so it exits 1.
    """
    if parsed.names:
        sys.stdout.write(
            "".join(f"{model['name']}\n" for model in ollama.list_models())
        )
    else:
        print(ollama.tags() if parsed.json else page())
