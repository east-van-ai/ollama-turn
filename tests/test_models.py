"""`models` against a stand-in Ollama: the page's listing, and where Ollama is."""

import socket
import time

import pytest

from ollama_turn import ollama as ollama_api
from ollama_turn.cli import EXIT_ERROR, EXIT_OK


def listing(out):
    """Return what the page prints from its `on this machine:` heading on."""
    _head, found, tail = out.rpartition("\non this machine:\n")
    assert found, out
    return tail


# The page's listing, every state exit 0.


def entry(name, params, context, capabilities):
    """Return a model entry shaped as Ollama's `/api/tags` sends it."""
    return {
        "name": name,
        "details": {
            "parameter_size": params,
            "context_length": context,
            "embedding_length": 3072,
        },
        "capabilities": capabilities,
    }


def test_page_lists_sorted_in_columns(run, ollama):
    """The listing is a header, then one aligned line per model, sorted by name."""
    ollama.models = [
        entry("phi4-mini:3.8b", "3.8B", 131072, ["completion", "tools"]),
        entry("all-minilm:latest", "23M", 512, ["embedding"]),
        entry("granite4:3b", "3.4B", 131072, ["completion", "tools"]),
    ]
    code, out, err = run("models")
    assert code == EXIT_OK
    assert listing(out) == (
        "  NAME               PARAMS  CONTEXT  CAPABILITIES\n"
        "  all-minilm:latest     23M      512  embedding\n"
        "  granite4:3b          3.4B   131072  completion, tools\n"
        "  phi4-mini:3.8b       3.8B   131072  completion, tools\n"
    )
    assert err == ""


def test_page_missing_fields_print_a_dash(run, ollama):
    """An entry with nothing but a name, as an older Ollama sends, fills with dashes."""
    ollama.models = ["granite4:3b"]
    code, out, _err = run("models")
    assert code == EXIT_OK
    assert listing(out) == (
        "  NAME         PARAMS  CONTEXT  CAPABILITIES\n"
        "  granite4:3b       -        -  -\n"
    )


def test_page_nothing_pulled(run, ollama):
    """An Ollama with nothing pulled is a line in the page."""
    code, out, _err = run("models")
    assert code == EXIT_OK
    assert listing(out) == "  none yet. Pull one: ollama pull MODEL\n"


def test_page_ollama_down(run):
    """With Ollama down, the page still prints, the address in the listing's spot."""
    code, out, err = run("models")
    assert code == EXIT_OK
    assert listing(out) == (
        f"  cannot reach Ollama at {ollama_api.base_url()}. Is it running? "
        "OLLAMA_HOST sets the address.\n"
    )
    assert out.startswith("        ollama-turn -- models\n")
    assert err == ""


def test_page_http_error(run, ollama):
    """An HTTP error from the model list is a line naming the status."""
    ollama.failure = (500, "something broke")
    code, out, _err = run("models")
    assert code == EXIT_OK
    assert listing(out) == (
        f"  Ollama at {ollama.host} refused the model list: 500 something broke\n"
    )


def test_page_does_not_wait_on_a_silent_ollama(run, monkeypatch):
    """A server that accepts and never answers holds the page for the timeout only."""
    silent = socket.socket()
    silent.bind(("127.0.0.1", 0))
    silent.listen(1)
    monkeypatch.setenv("OLLAMA_HOST", f"http://127.0.0.1:{silent.getsockname()[1]}")
    monkeypatch.setattr(ollama_api, "LIST_TIMEOUT", 0.2)
    started = time.monotonic()
    try:
        code, out, _err = run("models")
    finally:
        silent.close()
    assert time.monotonic() - started < 2
    assert code == EXIT_OK
    assert listing(out).startswith("  cannot reach Ollama at")


def test_list_timeout_is_three_seconds():
    """The model list waits 3 seconds at most."""
    assert ollama_api.LIST_TIMEOUT == 3


# --json: Ollama's own reply, or exit 1.


def unreachable():
    """Return the stderr line for an Ollama that cannot be reached."""
    return (
        f"ollama-turn: cannot reach Ollama at {ollama_api.base_url()}. "
        "Is it running? OLLAMA_HOST sets the address.\n"
    )


def test_json_prints_the_reply_as_sent(run, ollama):
    """--json prints Ollama's bytes untouched, in its order, plus one newline."""
    ollama.raw = (
        '{"models":[{"name":"zeta:1b","details":{"family":"café"}},'
        '{"name":"alpha:1b"}]}'
    )
    code, out, err = run("models", "--json")
    assert code == EXIT_OK
    assert out == ollama.raw + "\n"
    assert err == ""


def test_json_nothing_pulled(run, ollama):
    """An Ollama with nothing pulled is an empty list, exit 0."""
    code, out, err = run("models", "--json")
    assert code == EXIT_OK
    assert out == '{"models": []}\n'
    assert err == ""


def test_json_ollama_down(run):
    """With Ollama down, --json prints nothing and exits 1 with one line."""
    code, out, err = run("models", "--json")
    assert code == EXIT_ERROR
    assert out == ""
    assert err == unreachable()


def test_json_http_error(run, ollama):
    """An HTTP error under --json names the status and Ollama's message."""
    ollama.failure = (500, "something broke")
    code, out, err = run("models", "--json")
    assert code == EXIT_ERROR
    assert out == ""
    assert err == (
        f"ollama-turn: Ollama at {ollama.host} refused the model list: "
        "500 something broke\n"
    )


def test_json_reply_not_json(run, ollama):
    """A 200 that is not JSON reads as no Ollama there."""
    ollama.raw = "<html>not Ollama</html>"
    code, out, err = run("models", "--json")
    assert code == EXIT_ERROR
    assert out == ""
    assert err == unreachable()


def test_json_does_not_wait_on_a_silent_ollama(run, monkeypatch):
    """A server that never answers fails --json within the timeout."""
    silent = socket.socket()
    silent.bind(("127.0.0.1", 0))
    silent.listen(1)
    monkeypatch.setenv("OLLAMA_HOST", f"http://127.0.0.1:{silent.getsockname()[1]}")
    monkeypatch.setattr(ollama_api, "LIST_TIMEOUT", 0.2)
    started = time.monotonic()
    try:
        code, out, err = run("models", "--json")
    finally:
        silent.close()
    assert time.monotonic() - started < 2
    assert code == EXIT_ERROR
    assert out == ""
    assert err == unreachable()


def test_page_labels_json_and_environment_before_columns(run):
    """--json and OLLAMA_HOST each sit under a label, and columns: comes last."""
    _code, out, _err = run("models")
    lines = out.splitlines()
    assert "--json:" in lines
    assert "environment:" in lines
    assert any(line.startswith("    OLLAMA_HOST:") for line in lines)
    assert lines.index("--json:") < lines.index("columns:")
    assert lines.index("environment:") < lines.index("columns:")


# Where Ollama is.


@pytest.mark.parametrize(
    "value, url",
    [
        (None, "http://localhost:11434"),
        ("", "http://localhost:11434"),
        ("127.0.0.1", "http://127.0.0.1:11434"),
        ("myhost:9000", "http://myhost:9000"),
        ("http://myhost", "http://myhost:80"),
        ("https://myhost", "https://myhost:443"),
        ("https://myhost:8443/", "https://myhost:8443"),
        ("[::1]", "http://[::1]:11434"),
        ("[::1]:9000", "http://[::1]:9000"),
    ],
)
def test_ollama_host(monkeypatch, value, url):
    """OLLAMA_HOST is filled in as Ollama's own CLI fills it."""
    if value is None:
        monkeypatch.delenv("OLLAMA_HOST")
    else:
        monkeypatch.setenv("OLLAMA_HOST", value)
    assert ollama_api.base_url() == url
