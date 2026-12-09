"""Ollama's HTTP API, on the standard library."""

import json
import os
import urllib.error
import urllib.request

from .errors import ReadinessError

DEFAULT_HOST = "http://localhost:11434"

# /api/tags answers at once, even while a model loads, and the models page waits on it.
LIST_TIMEOUT = 3

# A cold load of a large model can take minutes before the first token.
CHAT_TIMEOUT = 600


def base_url():
    """Return Ollama's address from OLLAMA_HOST, filled in as Ollama's own CLI does.

    No scheme means http and port 11434. An explicit http:// or https:// with no
    port means 80 or 443.
    """
    value = os.environ.get("OLLAMA_HOST", "").strip().rstrip("/")
    if not value:
        return DEFAULT_HOST
    scheme, found, rest = value.partition("://")
    if not found:
        scheme, rest, port = "http", value, "11434"
    else:
        port = "443" if scheme == "https" else "80"
    hostport, slash, path = rest.partition("/")
    # A colon after the closing bracket of an IPv6 literal is a port.
    if ":" not in hostport.rsplit("]", 1)[-1]:
        hostport = f"{hostport}:{port}"
    return f"{scheme}://{hostport}{slash}{path}"


def fetch(path, timeout, body=None):
    """Send one request to Ollama and return the reply body as text.

    A BODY is sent as JSON. Raises the standard library's own errors, which
    each caller classifies. A body that is not UTF-8 raises ValueError.
    """
    data = None if body is None else json.dumps(body).encode()
    headers = {} if body is None else {"Content-Type": "application/json"}
    req = urllib.request.Request(base_url() + path, data, headers)
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return response.read().decode()


def http_detail(error):
    """Return an HTTP error's status and the start of Ollama's own message."""
    try:
        text = json.loads(error.read().decode()).get("error", "")
    except ValueError, AttributeError, OSError:
        text = ""
    return f"{error.code} {text}".strip()


def unreachable():
    """Return the line for an Ollama that answers nothing, with the one hint."""
    return (
        f"cannot reach Ollama at {base_url()}. Is it running? "
        "OLLAMA_HOST sets the address."
    )


def tags():
    """Return Ollama's `/api/tags` reply as the text it sent.

    The text is checked to parse as JSON, and is otherwise untouched. Every
    failure here is a readiness error: nothing has run yet.
    """
    try:
        text = fetch("/api/tags", LIST_TIMEOUT)
        json.loads(text)
    except urllib.error.HTTPError as error:
        raise ReadinessError(
            f"Ollama at {base_url()} refused the model list: {http_detail(error)}"
        )
    except OSError, ValueError:
        raise ReadinessError(unreachable())
    return text


def list_models():
    """Return Ollama's entries for the models it has pulled, sorted by name.

    Each entry is a dict as `/api/tags` sends it. A reply whose shape holds
    no names is a readiness error: the reply must be an object, `models` a
    list when present, and each entry an object with a string `name`.
    """
    reply = json.loads(tags())
    models = reply.get("models", []) if isinstance(reply, dict) else None
    if not isinstance(models, list) or not all(
        isinstance(model, dict) and isinstance(model.get("name"), str)
        for model in models
    ):
        raise ReadinessError(f"Ollama at {base_url()} sent a model list without names")
    return sorted(models, key=lambda model: model["name"])


def chat(body):
    """Send one `/api/chat` BODY and return Ollama's reply as the text it sent.

    The text is checked to parse as JSON, and is otherwise untouched. stdout
    is written only after this returns, so every failure here is a readiness
    error.
    """
    try:
        text = fetch("/api/chat", CHAT_TIMEOUT, body)
    except urllib.error.HTTPError as error:
        raise ReadinessError(
            f"Ollama at {base_url()} refused the chat: {http_detail(error)}"
        )
    except TimeoutError:
        raise ReadinessError(no_reply())
    except urllib.error.URLError as error:
        if isinstance(error.reason, TimeoutError):
            raise ReadinessError(no_reply())
        raise ReadinessError(unreachable())
    except ValueError:
        raise ReadinessError(not_json())
    except OSError as error:
        raise ReadinessError(f"lost Ollama at {base_url()} mid-reply: {error}")
    try:
        json.loads(text)
    except ValueError:
        raise ReadinessError(not_json())
    return text


def no_reply():
    """Return the line for a chat that outlived CHAT_TIMEOUT."""
    return f"Ollama at {base_url()} sent no reply within {CHAT_TIMEOUT} seconds"


def not_json():
    """Return the line for a reply that is not JSON, or not UTF-8."""
    return f"Ollama at {base_url()} sent a reply that is not JSON"
