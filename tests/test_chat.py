"""`chat` against a stand-in Ollama: stdin, the body sent, and the reply printed."""

import json
import sys

import pytest

from ollama_turn import ollama as ollama_api
from ollama_turn.cli import EXIT_ERROR, EXIT_OK

MODEL = "granite4:3b"


def refused(run, line, *tokens):
    """Run chat, and assert exit 1 with nothing on stdout and LINE on stderr."""
    code, out, err = run("chat", MODEL, *tokens)
    assert code == EXIT_ERROR
    assert out == ""
    assert err == f"ollama-turn: {line}\n"


# Plain: one user message in, the reply text out.


def test_plain_sends_one_message_at_temperature_zero(run, ollama, stdin):
    """The body is the model, stdin as one user message, no stream, temperature 0."""
    stdin("What is a heading?\n")
    code, out, err = run("chat", MODEL)
    assert code == EXIT_OK
    assert out == "Hello.\n"
    assert err == ""
    assert ollama.chats == [
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": "What is a heading?\n"}],
            "stream": False,
            "options": {"temperature": 0},
        }
    ]


def test_plain_reads_a_real_pipe(run, ollama, pipe):
    """A pipe counts as stdin, as a redirect does."""
    pipe(b"hi")
    code, out, _err = run("chat", MODEL)
    assert code == EXIT_OK
    assert out == "Hello.\n"
    assert ollama.chats[0]["messages"][0]["content"] == "hi"


def test_plain_adds_no_second_newline(run, ollama, stdin):
    """A reply already ending in a newline prints as it came."""
    ollama.content = "two\nlines\n"
    stdin("hi")
    _code, out, _err = run("chat", MODEL)
    assert out == "two\nlines\n"


def test_plain_empty_reply_still_exits_zero(run, ollama, stdin):
    """An empty reply is the caller's to judge: one newline, exit 0."""
    ollama.content = ""
    stdin("hi")
    code, out, err = run("chat", MODEL)
    assert code == EXIT_OK
    assert out == "\n"
    assert err == ""


def test_plain_keeps_non_ascii(run, ollama, stdin):
    """Text outside ASCII survives both ways."""
    ollama.content = "Bonjour, ça va? 日本語"
    stdin("Dis bonjour, ça va?")
    _code, out, _err = run("chat", MODEL)
    assert out == "Bonjour, ça va? 日本語\n"
    assert ollama.chats[0]["messages"][0]["content"] == "Dis bonjour, ça va?"


def test_plain_reply_with_no_message(run, ollama, stdin):
    """A 200 that is JSON but carries no message.content is refused."""
    ollama.raw = '{"done": true}'
    stdin("hi")
    refused(run, f"Ollama at {ollama_api.base_url()} sent a reply with no message")


# --json: Ollama's body in, Ollama's whole reply out.

MESSAGES = [{"role": "user", "content": "hi"}]


def sent(run, ollama, stdin, request):
    """Run chat --json on REQUEST and return the body Ollama received."""
    stdin(json.dumps(request))
    code, _out, err = run("chat", MODEL, "--json")
    assert code == EXIT_OK, err
    return ollama.chats[-1]


def test_json_fills_model_and_stream(run, ollama, stdin):
    """The body is the request, plus model from MODEL, stream false, temperature 0."""
    assert sent(run, ollama, stdin, {"messages": MESSAGES}) == {
        "model": MODEL,
        "messages": MESSAGES,
        "options": {"temperature": 0},
        "stream": False,
    }


def test_json_passes_tools_and_format_through(run, ollama, stdin):
    """Keys ollama-turn does not own reach Ollama as they were written."""
    tools = [{"type": "function", "function": {"name": "read_lines"}}]
    schema = {"type": "object", "properties": {"start": {"type": "integer"}}}
    body = sent(
        run,
        ollama,
        stdin,
        {"messages": MESSAGES, "tools": tools, "format": schema, "think": False},
    )
    assert body["tools"] == tools
    assert body["format"] == schema
    assert body["think"] is False


@pytest.mark.parametrize(
    "options, expected",
    [
        ({"num_ctx": 8192}, {"temperature": 0, "num_ctx": 8192}),
        ({"temperature": 0.7}, {"temperature": 0.7}),
        (None, {"temperature": 0}),
        ("x", "x"),
        ([], []),
    ],
)
def test_json_merges_temperature(run, ollama, stdin, options, expected):
    """Temperature 0 joins an options object, never replaces it or a set value."""
    body = sent(run, ollama, stdin, {"messages": MESSAGES, "options": options})
    assert body["options"] == expected


def test_json_prints_the_reply_as_it_came(run, ollama, stdin):
    """stdout is Ollama's body byte for byte, plus one newline."""
    ollama.raw = (
        '{"message":{"role":"assistant","content":"ça"},"done_reason":"length"}'
    )
    stdin(json.dumps({"messages": MESSAGES}))
    code, out, err = run("chat", MODEL, "--json")
    assert code == EXIT_OK
    assert out == ollama.raw + "\n"
    assert err == ""


def test_json_no_messages_is_ollamas_to_judge(run, ollama, stdin):
    """A request with no messages still goes to Ollama, whatever it answers."""
    assert sent(run, ollama, stdin, {}) == {
        "model": MODEL,
        "options": {"temperature": 0},
        "stream": False,
    }


@pytest.mark.parametrize(
    "data, line",
    [
        ("hello", "stdin is not JSON: Expecting value (line 1 column 1)"),
        ('{"messages": [}', "stdin is not JSON: Expecting value (line 1 column 15)"),
        ("[1, 2]", "stdin is not a JSON object"),
        ('"hi"', "stdin is not a JSON object"),
        (
            '{"model": "x", "messages": []}',
            "the request sets 'model'. chat MODEL fills it in.",
        ),
        (
            '{"stream": false, "messages": []}',
            "the request sets 'stream'. ollama-turn sets it to false.",
        ),
    ],
)
def test_json_refusals(run, ollama, stdin, data, line):
    """What ollama-turn parses itself it refuses itself, before calling Ollama."""
    stdin(data)
    refused(run, line, "--json")
    assert ollama.chats == []


def test_json_ollama_refusal(run, ollama, stdin):
    """Ollama's 400 on a body it cannot read is the detail."""
    ollama.failure = (400, "json: cannot unmarshal string into Go struct field")
    stdin(json.dumps({"messages": "x"}))
    refused(
        run,
        f"Ollama at {ollama_api.base_url()} refused the chat: "
        "400 json: cannot unmarshal string into Go struct field",
        "--json",
    )


def test_json_reply_not_json(run, ollama, stdin):
    """A 200 that is not JSON is refused under --json too, never printed."""
    ollama.raw = "not json"
    stdin(json.dumps({"messages": MESSAGES}))
    refused(
        run,
        f"Ollama at {ollama_api.base_url()} sent a reply that is not JSON",
        "--json",
    )


# --json --content: Ollama's body in, message.content alone out.


def content_of(run, stdin, *flags):
    """Run chat --json with FLAGS on one message and return (code, out, err)."""
    stdin(json.dumps({"messages": MESSAGES}))
    return run("chat", MODEL, "--json", *flags)


@pytest.mark.parametrize(
    "content",
    ["Hello.", "two\nlines\n", "Bonjour, ça va? 日本語", '{"a": "b"}'],
)
def test_content_prints_message_content_as_sent(run, ollama, stdin, content):
    """stdout is message.content byte for byte, with no newline added."""
    ollama.content = content
    code, out, err = content_of(run, stdin, "--content")
    assert code == EXIT_OK
    assert out == content
    assert err == ""


@pytest.mark.parametrize("flags", [("--content",), ()])
def test_content_sends_the_same_body_as_json(run, ollama, stdin, flags):
    """--content changes only what prints, never what goes to Ollama."""
    content_of(run, stdin, *flags)
    assert ollama.chats == [
        {
            "model": MODEL,
            "messages": MESSAGES,
            "options": {"temperature": 0},
            "stream": False,
        }
    ]


def test_content_flag_order_is_free(run, ollama, stdin):
    """--content may come before --json."""
    stdin(json.dumps({"messages": MESSAGES}))
    code, out, _err = run("chat", MODEL, "--content", "--json")
    assert code == EXIT_OK
    assert out == "Hello."


def test_content_empty_prints_nothing(run, ollama, stdin):
    """An empty content is the caller's to judge: nothing on stdout, exit 0."""
    ollama.content = ""
    code, out, err = content_of(run, stdin, "--content")
    assert code == EXIT_OK
    assert out == ""
    assert err == ""


def test_content_tool_call_prints_nothing(run, ollama, stdin):
    """A tool call with no text prints nothing and exits 0."""
    ollama.raw = json.dumps(
        {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"function": {"name": "f", "arguments": {}}}],
            },
            "done_reason": "stop",
        }
    )
    code, out, err = content_of(run, stdin, "--content")
    assert code == EXIT_OK
    assert out == ""
    assert err == ""


@pytest.mark.parametrize(
    "raw",
    [
        '{"done": true}',
        '{"message": {"role": "assistant"}}',
        '{"message": {"role": "assistant", "content": null}}',
        '{"message": {"role": "assistant", "content": 3}}',
        '{"message": "hi"}',
        "[1]",
    ],
)
def test_content_reply_with_no_content(run, ollama, stdin, raw):
    """A reply without a string message.content is refused, stdout empty."""
    ollama.raw = raw
    stdin(json.dumps({"messages": MESSAGES}))
    refused(
        run,
        f"Ollama at {ollama_api.base_url()} sent a reply with no message",
        "--json",
        "--content",
    )


# stdin, refused before Ollama is called.


def test_devnull_is_not_a_prompt(run, ollama, monkeypatch):
    """/dev/null is a character device, so nothing was piped in."""
    with open("/dev/null", encoding="utf-8") as devnull:
        monkeypatch.setattr(sys, "stdin", devnull)
        refused(run, "chat needs a prompt piped in on stdin")
    assert ollama.chats == []


def test_unusable_stdin_is_not_a_prompt(run, ollama):
    """pytest's own stdin cannot be asked its file type, so it holds no prompt."""
    refused(run, "chat needs a prompt piped in on stdin")
    assert ollama.chats == []


@pytest.mark.parametrize("data", [b"", b"  \n\t\n"])
def test_empty_stdin_is_refused(run, ollama, stdin, data):
    """Zero bytes, or whitespace alone, is no prompt."""
    stdin(data)
    refused(run, "stdin is empty")
    assert ollama.chats == []


def test_bad_utf8_names_the_line(run, ollama, stdin):
    """Bytes that are not UTF-8 are refused, with the line they sit on."""
    stdin(b"one\ntwo\nthr\xffee\n")
    refused(run, "stdin is not UTF-8 text (line 3)")
    assert ollama.chats == []


# Ollama's side: every failure is exit 1, stdout empty, one line.


def test_ollama_down(run, stdin):
    """Nothing listening is the unreachable line, with the one hint."""
    stdin("hi")
    refused(
        run,
        f"cannot reach Ollama at {ollama_api.base_url()}. Is it running? "
        "OLLAMA_HOST sets the address.",
    )


def test_missing_model_is_ollamas_404(run, ollama, stdin):
    """Ollama's own refusal is the detail."""
    ollama.failure = (404, "model 'nope:1b' not found")
    stdin("hi")
    refused(
        run,
        f"Ollama at {ollama_api.base_url()} refused the chat: "
        "404 model 'nope:1b' not found",
    )


def test_reply_not_json(run, ollama, stdin):
    """A 200 whose body is not JSON is named as such."""
    ollama.raw = "<html>proxy</html>"
    stdin("hi")
    refused(run, f"Ollama at {ollama_api.base_url()} sent a reply that is not JSON")


def test_slow_ollama_times_out(run, ollama, stdin, monkeypatch):
    """An Ollama that never answers in time is the timeout line, not unreachable."""
    monkeypatch.setattr(ollama_api, "CHAT_TIMEOUT", 0.2)
    ollama.delay = 1
    stdin("hi")
    refused(run, f"Ollama at {ollama_api.base_url()} sent no reply within 0.2 seconds")


def test_bare_chat_ignores_piped_stdin(run, ollama, stdin):
    """Bare 'chat' is its page even with a prompt waiting, and Ollama is not called."""
    stdin("hi")
    code, out, _err = run("chat")
    assert code == EXIT_OK
    assert out.startswith("        ollama-turn -- chat\n")
    assert ollama.chats == []
