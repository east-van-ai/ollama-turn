"""Shared fixtures: running ollama-turn, and a stand-in Ollama."""

import json
import os
import socket
import sys
import threading
import time
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from ollama_turn import cli


@pytest.fixture
def run(capsys):
    """Return a function that runs ollama-turn on a list of tokens.

    It returns the exit code, stdout, and stderr. Codes arrive both as
    returns from `main` and as `SystemExit` from argparse, so it catches both.
    """

    def invoke(*tokens):
        """Run ollama-turn with these tokens and return (code, out, err)."""
        try:
            code = cli.main(list(tokens))
        except SystemExit as exit_:
            code = exit_.code
        out, err = capsys.readouterr()
        return code, out, err

    return invoke


def closed_port():
    """Return a local port nothing listens on."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    """Point Ollama at a closed port."""
    monkeypatch.setenv("OLLAMA_HOST", f"http://127.0.0.1:{closed_port()}")


def chat_reply(body, content):
    """Return a non-streamed `/api/chat` reply shaped as Ollama sends it."""
    return {
        "model": body.get("model"),
        "created_at": "2026-12-09T07:04:34.729452Z",
        "message": {"role": "assistant", "content": content},
        "done": True,
        "done_reason": "stop",
        "eval_count": 3,
    }


class FakeOllama:
    """A real HTTP server answering /api/tags and /api/chat from what the test sets.

    `models` lists each model as a bare name or as a whole `/api/tags`
    entry. A bare name is sent as `{"name": ...}`, as an older Ollama
    sends it. `failure`, when set, is a `(status,
    message)` pair either endpoint answers instead, as Ollama reports an error.
    `raw`, when set, is the text a 200 answers with, sent as UTF-8 untouched.
    `content` is the assistant text a chat reply carries, and `delay` the
    seconds a chat waits before answering. `chats` collects each chat body
    received, decoded.
    """

    def __init__(self):
        """Start the server on a free port, in a daemon thread."""
        self.models = []
        self.failure = None
        self.raw = None
        self.content = "Hello."
        self.delay = 0
        self.chats = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            """Answer from the FakeOllama that owns this server."""

            def log_message(self, *arguments):
                """Keep the test output quiet."""

            def answer(self, status, payload):
                """Send a JSON reply, or text already encoded as the test wrote it."""
                text = payload if isinstance(payload, str) else json.dumps(payload)
                body = text.encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                """Answer the model list, or the failure the test set."""
                if fake.failure:
                    self.answer(fake.failure[0], {"error": fake.failure[1]})
                elif fake.raw is not None:
                    self.answer(200, fake.raw)
                else:
                    models = [
                        {"name": m} if isinstance(m, str) else m for m in fake.models
                    ]
                    self.answer(200, {"models": models})

            def do_POST(self):
                """Record the chat body, then answer it as the test set."""
                length = int(self.headers["Content-Length"])
                fake.chats.append(json.loads(self.rfile.read(length)))
                time.sleep(fake.delay)
                if fake.failure:
                    self.answer(fake.failure[0], {"error": fake.failure[1]})
                elif fake.raw is not None:
                    self.answer(200, fake.raw)
                else:
                    self.answer(200, chat_reply(fake.chats[-1], fake.content))

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.host = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(
            target=self.server.serve_forever, args=(0.05,), daemon=True
        ).start()


@pytest.fixture
def ollama(monkeypatch):
    """Start a stand-in Ollama and point OLLAMA_HOST at it."""
    fake = FakeOllama()
    monkeypatch.setenv("OLLAMA_HOST", fake.host)
    yield fake
    fake.server.shutdown()
    fake.server.server_close()


@pytest.fixture
def stdin(monkeypatch, tmp_path):
    """Return a function that makes stdin a regular file holding these bytes.

    pytest's own stdin cannot be read or asked its file type, so a test
    that pipes a prompt swaps in a real file.
    """
    with ExitStack() as opened:

        def feed(data):
            """Point sys.stdin at a file holding DATA, bytes or text."""
            path = tmp_path / "stdin"
            path.write_bytes(data if isinstance(data, bytes) else data.encode())
            handle = opened.enter_context(open(path, encoding="utf-8"))
            monkeypatch.setattr(sys, "stdin", handle)

        yield feed


@pytest.fixture
def pipe(monkeypatch):
    """Return a function that makes stdin a real pipe holding these bytes."""
    with ExitStack() as opened:

        def feed(data):
            """Write DATA into a pipe, close its write end, and point stdin at it."""
            read_fd, write_fd = os.pipe()
            os.write(write_fd, data)
            os.close(write_fd)
            handle = opened.enter_context(os.fdopen(read_fd, encoding="utf-8"))
            monkeypatch.setattr(sys, "stdin", handle)

        yield feed
