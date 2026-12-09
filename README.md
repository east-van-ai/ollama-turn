# ollama-turn

![CI](https://github.com/east-van-ai/ollama-turn/actions/workflows/ci.yaml/badge.svg)

One turn with a local model. ollama-turn sends one request to Ollama and
prints the reply. The conversation, the tools, and the loop stay with
whoever runs it.

It is built to be run by other programs. A tool that needs a model runs
`ollama-turn` as a command on PATH. The Ollama client lives in one place,
and the caller takes on no Python dependency.

ollama-turn writes nothing. It reads stdin, talks to Ollama, and prints.
It is not an Ollama project. It speaks Ollama's HTTP API, and its JSON is
Ollama's own.

## Install

Ollama runs on this machine, or somewhere `OLLAMA_HOST` points to.

```bash
uv tool install git+https://github.com/east-van-ai/ollama-turn
```

## Three words

Each command word names the Ollama endpoint it calls.

- `models` asks `/api/tags` what is pulled.
- `chat MODEL` sends one turn to `/api/chat`.
- `version` prints the installed version.

Typed alone, a word prints its own page. Bare `ollama-turn` prints the
whole tool's.

## What is pulled

Bare `models` prints its page, then the models on this machine, with what
each one can do:

```bash
ollama-turn models | tail -8
```

```text
on this machine:
  NAME                                          PARAMS  CONTEXT  CAPABILITIES
  all-minilm:latest                                23M      512  embedding
  granite4:3b                                     3.4B   131072  completion, tools
  hf.co/CohereLabs/tiny-aya-global-GGUF:Q4_K_M   3.35B   500000  completion
  llama3.2:latest                                 3.2B   131072  completion, tools
  phi4-mini:3.8b                                  3.8B   131072  completion, tools
  qwen3:4b-instruct-2507-q4_K_M                   4.0B   262144  completion, tools
```

CONTEXT is the most a model was trained for. Ollama loads it with a far
smaller window unless the request asks for more.

A program wants the list, not the page. `models --json` prints Ollama's own
answer, and fails when Ollama cannot be reached. A script that only wants
the names takes `models --names`: one per line, in the page's order.

```bash
ollama-turn models --names | grep -x granite4:3b
```

## One turn, in plain text

Pipe a prompt in. The whole of stdin is one message, and the reply text
comes back.

```bash
echo 'In one sentence, what is a Markdown heading?' |
    ollama-turn chat granite4:3b | fmt -w 72
```

```text
A Markdown heading is a way to structure and organize text in Markdown
by using a series of hash symbols (#) followed by a space and the title
of the heading, with the number of hash symbols indicating the level of
the heading.
```

The temperature is 0, so the same prompt gets the same answer.

## One turn, in JSON

`--json` turns both sides to JSON. The request is the body Ollama's
`/api/chat` takes, less `model` and `stream`, which ollama-turn fills in.
The reply is Ollama's whole response, as it came back.

A schema in `format` holds the reply to a shape. Here a model picks a line
range from an outline. With `req.json`:

```json
{
  "messages": [{
    "role": "user",
    "content": "Outline:\nL1-L4 # Intro\nL5-L19 # Install\nL20-L60 # Usage\n\nWhich range says how to install?"
  }],
  "format": {
    "type": "object",
    "properties": {"start": {"type": "integer"}, "end": {"type": "integer"}},
    "required": ["start", "end"]
  }
}
```

The reply is one line of JSON. `json.tool` lays it out:

```bash
ollama-turn chat granite4:3b --json < req.json | python3 -m json.tool
```

```json
{
    "model": "granite4:3b",
    "created_at": "2026-12-09T04:06:26.015337Z",
    "message": {
        "role": "assistant",
        "content": "{\n  \"start\": 5,\n  \"end\": 19\n}"
    },
    "done": true,
    "done_reason": "stop",
    "total_duration": 902340792,
    "load_duration": 5128375,
    "prompt_eval_count": 60,
    "prompt_eval_cached_count": 48,
    "prompt_eval_duration": 225266000,
    "eval_count": 17,
    "eval_duration": 658836000
}
```

The pick is in `message.content`. `done_reason` says whether the reply was
cut off, and the timings say what the turn cost.

A caller that wants only the pick adds `--content`. stdout is then
`message.content` alone, exactly as the model wrote it:

```bash
ollama-turn chat granite4:3b --json --content < req.json
```

```json
{
  "start": 5,
  "end": 19
}
```

Tools work the same way. Put `tools` in the request, and a reply that
wants one carries `message.tool_calls`. The caller runs the tool, adds the
result to `messages`, and sends the next turn. ollama-turn never runs a
tool and never loops. A caller drives a model through a whole task this
way, one tool call at a time.

A pipe, a here-string, and a redirect all count as stdin. An empty stdin
is refused, and so is text that is not UTF-8.

## Where Ollama is

ollama-turn finds Ollama at `http://localhost:11434`. If Ollama runs
somewhere else, set `OLLAMA_HOST`, the same variable Ollama's own command
reads. A missing scheme or port is filled in the way Ollama fills it.

```bash
OLLAMA_HOST=gpu-box ollama-turn models
```

## More documentation

Each command word typed alone prints its own page.

- [Design](docs/DESIGN.md): the boundary, the decisions, and the reasons
- [Changelog](CHANGELOG.md): project history and releases

## Use of AI

Code and documentation are written in collaboration with remote and local AI; design
decisions, code review, semantic and auditory review, and final judgement stay human.

---

**East Van AI** · AI for the rest of us! · Vancouver, BC, Canada

[github.com/east-van-ai](https://github.com/east-van-ai) · <east-van-ai@proton.me>

Copyright (c) 2026 Go Nakamaru
