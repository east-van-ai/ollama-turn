"""
        ollama-turn -- chat

https://github.com/east-van-ai/ollama-turn

Send one turn to MODEL and print the reply. The whole of stdin is one
user message, and the reply text goes to stdout. Typed alone, 'chat'
prints this page.

--json:
    For a program, not a person. stdin is the body Ollama's /api/chat
    takes, as one JSON object: messages, and optionally tools, format,
    and options. ollama-turn fills in model from MODEL and sets stream
    to false, so a request carrying either is refused. stdout is
    Ollama's whole reply as it came, done_reason and timings included.
    Every other key goes to Ollama as it is, and Ollama judges it.

--content:
    With --json, print the reply's text alone, not Ollama's whole
    reply. Ollama's reply is one message, always from the assistant,
    and this is that message's content: message.content. It prints as
    Ollama sent it, with no newline added, so an empty content prints
    nothing and still exits 0. A reply with no message.content is a
    failure. Only with --json.

stdin:
    A pipe, a here-string, or a redirect. A terminal and /dev/null hold
    no prompt. Empty stdin is refused, and so is text that is not UTF-8.

temperature:
    0, so the same prompt gets the same answer. Under --json, a
    temperature in options wins, and the rest of options is kept.

replies:
    A reply cut off at the length limit, or empty, still exits 0. It is
    printed as Ollama sent it. Judging it is the caller's job. On any
    failure, stdout is empty, one line goes to stderr, and the exit code
    is nonzero. Check for nonzero, not for 1.

environment:
    OLLAMA_HOST:   where Ollama listens (default: http://localhost:11434,
                   Ollama's own). Ollama's own command reads it too.
"""

import json
import os
import stat
import sys

from . import ollama
from .errors import ReadinessError

HELP = "send one turn to a model"
MODEL_HELP = "the model to run, as 'ollama-turn models' names it"
JSON_HELP = "read an /api/chat body and print Ollama's whole reply, for programs"
CONTENT_HELP = "with --json, print only the reply's message.content"
USAGE = "ollama-turn chat MODEL [--json [--content]]"
SLOTS = ("MODEL",)

TEMPERATURE = 0


def piped():
    """Return True when stdin holds content: a pipe, a regular file, or a socket.

    A terminal and /dev/null are character devices and hold none, and so
    does a stdin that cannot be asked.
    """
    try:
        if sys.stdin is None or sys.stdin.isatty():
            return False
        mode = os.fstat(sys.stdin.fileno()).st_mode
    except OSError, ValueError:
        return False
    return stat.S_ISFIFO(mode) or stat.S_ISREG(mode) or stat.S_ISSOCK(mode)


def read_stdin():
    """Return the whole of stdin as text, refusing it unpiped, empty, or not UTF-8."""
    if not piped():
        raise ReadinessError("chat needs a prompt piped in on stdin")
    data = sys.stdin.buffer.read()
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as error:
        line = data.count(b"\n", 0, error.start) + 1
        raise ReadinessError(f"stdin is not UTF-8 text (line {line})") from None
    if not text.strip():
        raise ReadinessError("stdin is empty")
    return text


def plain_body(model, prompt):
    """Return the `/api/chat` body for one user message at temperature 0."""
    return {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": TEMPERATURE},
    }


def json_body(model, text):
    """Return the `/api/chat` body for a JSON request read from stdin.

    The request must be an object with no `model` or `stream`. Temperature 0
    is merged into an `options` object that lacks one, and a missing or null
    `options` becomes that alone. Any other `options` goes to Ollama
    untouched, for Ollama to refuse.
    """
    try:
        request = json.loads(text)
    except ValueError as error:
        raise ReadinessError(
            f"stdin is not JSON: {error.msg} (line {error.lineno} column {error.colno})"
        ) from None
    if not isinstance(request, dict):
        raise ReadinessError("stdin is not a JSON object")
    if "model" in request:
        raise ReadinessError("the request sets 'model'. chat MODEL fills it in.")
    if "stream" in request:
        raise ReadinessError("the request sets 'stream'. ollama-turn sets it to false.")
    options = request.get("options")
    if options is None:
        options = {}
    if isinstance(options, dict):
        request["options"] = {"temperature": TEMPERATURE, **options}
    return {"model": model, **request, "stream": False}


def reply_content(reply):
    """Return a reply's message.content as Ollama sent it, refusing a reply without one."""
    try:
        content = json.loads(reply)["message"]["content"]
    except KeyError, TypeError:
        content = None
    if not isinstance(content, str):
        raise ReadinessError(
            f"Ollama at {ollama.base_url()} sent a reply with no message"
        )
    return content


def reply_text(reply):
    """Return the content of a plain reply, ending in exactly one newline."""
    content = reply_content(reply)
    return content if content.endswith("\n") else f"{content}\n"


def run(model, parsed):
    """Send stdin to MODEL as one turn and print the reply.

    With --json, stdin is the request body and the reply prints whole, or
    only its message.content under --content. Everything is checked before
    the first write, so a failure leaves stdout empty.
    """
    text = read_stdin()
    if parsed.json and parsed.content:
        sys.stdout.write(reply_content(ollama.chat(json_body(model, text))))
    elif parsed.json:
        print(ollama.chat(json_body(model, text)))
    else:
        sys.stdout.write(reply_text(ollama.chat(plain_body(model, text))))
