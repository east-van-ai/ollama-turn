# ollama-turn design

ollama-turn runs one turn with a local model through Ollama. One request
goes in, one reply comes out. The conversation, the tools, and the loop
stay with the caller.

## The model

Tools that work with a local model need the same Ollama client. One kind
has a model answer once, held to a schema. Another drives a model through
a task, one tool call at a time, in a loop it runs itself. Both shapes are
a single non-streamed `/api/chat` request. ollama-turn is that request, as
a command on PATH. A caller runs it like any other command, with no Python
dependency between them.

ollama-turn is not an Ollama project. It speaks Ollama's HTTP API, and
its JSON is Ollama's own.

## Boundaries

- **One turn per call.** ollama-turn never runs a tool and never loops.
  A reply asking for a tool carries `message.tool_calls`, and the caller
  decides what happens next. Running tools here would pull each caller's
  tools, and their safety, into a shared program.
- **It writes nothing to disk.** No settings file, no remembered model.
  `MODEL` is always typed, since each caller owns its model choice. A
  remembered default would let a caller that dropped the argument run
  some other model instead of failing.
- **No runtime dependencies.** Ollama's API is reached through `urllib`
  in the standard library.

## Command words

Each command word names the Ollama endpoint it calls. `models` is
`/api/tags`, and `chat` is `/api/chat`. A later `embed` would be
`/api/embed`. The name says which part of Ollama's documentation applies.

The `models` page is one `/api/tags` request, never `/api/show` per
model. A field an older Ollama leaves out prints a dash.

A command word typed alone is documentation, so it never fails. The
`models` page reports Ollama down, or nothing pulled, as a line in the
page. So does a reply with no names in it, such as a list where Ollama
sends an object.

## Two forms

`chat MODEL` reads plain text. The whole of stdin is one user message,
and the reply text goes to stdout. That covers a person at a shell, and
a script that only wants words back.

`chat MODEL --json` passes Ollama's own JSON through, both ways. stdin
is the `/api/chat` body, less `model` and `stream`. stdout is Ollama's
whole reply, `done_reason` and timings included. A caller needs
`done_reason` to see a cut-off reply, `tool_calls` to run a tool, and
the counts to see what a turn cost. A wrapped or trimmed reply would
hide one of them.

`chat MODEL --json --content` keeps `--json`'s request and prints only
the reply's `message.content`. Ollama's `/api/chat` reply is one
message, always from the assistant, so the content is the payload. A
caller that sends a schema or tools but wants only the text reads stdout
as it reads the plain form. It never learns Ollama's reply shape, and
keeps three channels: the exit code, stdout, and one stderr line.
ollama-turn already knows Ollama's shapes, so the unpacking lives here,
once. Each caller unpacking it would repeat the same code and its
failure handling. A shared Python module would break what the command
boundary gives: a caller that imports nothing and runs on an older
Python.

The flag names what the caller gets, and the page names where it lives.
`--content` without `--json` is a usage error. The plain form already
prints only the content, and a flag that does nothing is a mistake.

`models --json` follows the same rule: Ollama's `/api/tags` reply as it
came, in Ollama's order.

`models --names` does for the model list what `--content` does for a
reply. It prints the pulled names, one per line, in the order the page
lists them, so a caller neither reads `/api/tags` nor sorts it. The
page and `--names` take the names from one sorted list, so the two
cannot drift. Plain lines, not JSON: an Ollama name holds no space or
newline, and a shell reads lines with no parser. The flag stands alone
rather than riding `--json`. `models` has no input side, so `--json`
there only describes the output, and `--json --names` would read as
JSON that is not JSON. The two together are a usage error.

**The flag picks the form. stdin is never sniffed.** A plain prompt may
start with `{`, and guessing would turn it into a request.

**"As it came" means the bytes.** A reply is checked to parse as JSON,
then printed as received, plus one newline. Parsing and dumping it again
would change how non-ASCII text is escaped. Pretty-printing is one pipe
away, through `python3 -m json.tool` or `jq`.

## What ollama-turn checks, and what Ollama checks

ollama-turn refuses only what it has to parse itself. Under `--json`,
that is stdin that is not JSON, not an object, or that carries `model`
or `stream`. ollama-turn owns those two keys. `model` comes from the
argument, and `stream` is always false, since the reply is one document.

Every other key goes to Ollama untouched. Ollama validates its own body,
and its message is better than a copy of its rules would be. A copy
would also refuse the next key Ollama adds. Ollama 0.33.3, probed:

| Request | Ollama's answer |
| --- | --- |
| `options` or `messages` of the wrong type | 400, Go's unmarshal message |
| an unknown key | ignored |
| no `messages` at all | 200, empty content, `done_reason` "load" |
| a model that cannot chat | 400, "does not support chat" |
| a model not pulled | 404, "model 'NAME' not found" |

## Temperature

Temperature is 0 unless the request sets `options.temperature`. Callers
rely on it: the same prompt gets the same answer, so a score measured
against a model can be measured again.

It is merged, never replacing the caller's `options`. A request that
sets only `num_ctx` keeps it and gains temperature 0. A missing or null
`options` becomes temperature 0 alone. An `options` that is not an
object goes to Ollama as written, and Ollama refuses it.

## stdin

stdin must be piped, hold more than whitespace, and be strict UTF-8.

Piped means a pipe, a regular file, or a socket, judged by the file type
of stdin. A terminal and `/dev/null` are both character devices, and
neither holds a prompt. A check on "not a terminal" alone would read
`/dev/null` as an empty prompt. That is what cron, CI, and any process
with no stdin hand a program.

Whitespace alone counts as empty. A blank prompt is always a mistake,
and under `--json` it would only fail later as bad JSON.

Text that is not UTF-8 is refused with the line it sits on. A guessed
decoding would hand the model different text than the caller meant.

## Replies

A useless reply still exits 0. A reply cut off at the length limit, or
empty, is printed as Ollama sent it. Judging a reply, and checking it
against a schema, is the caller's job. Only the caller knows what it
asked for.

The plain form prints `message.content` with one trailing newline,
unless the content already ends in one.

`--content` adds no newline. Its output is a program's payload, and an
added byte would change what the model wrote. So an empty content, as in
a tool call with no text, prints nothing and exits 0. A reply with no
`message.content`, or one that is not a string, is a failure: there is
nothing to print as sent.

## Where Ollama is

Ollama is at `http://localhost:11434`. To use another address, set
`OLLAMA_HOST`, the variable Ollama's own command reads. A missing scheme
or port is filled in as Ollama fills it: no scheme means http and port
11434, and an explicit scheme with no port means 80 or 443.

A chat waits up to 600 seconds. A cold load of a large model can take
minutes before the first token. The model list waits 3 seconds, since
`/api/tags` answers at once, even while a model loads.

## Failure

Every failure is one line on stderr, `ollama-turn: MESSAGE`, with stdout
left empty. The reply is printed only once it is whole, so a failure
never leaves half a reply behind.

- **0:** the reply is on stdout, or a page was printed.
- **1:** ollama-turn's own error. Ollama is unreachable, refuses, stays
  silent past the timeout, or sends a reply that holds no answer. stdin
  is missing, empty, not UTF-8, or not a request. An argument is missing
  or stray.
- **2:** argparse's own. An unknown command, an unknown option, a bad
  value, `--content` without `--json`, or `--names` with `--json`.

An HTTP refusal carries Ollama's own detail, so a missing model reads
as Ollama's 404. The hint "Is it running? OLLAMA_HOST sets the address."
appears on the unreachable line alone.

**No exit code says which stage failed.** The same failure is readiness
in one caller and runtime in another. A model missing at startup means
a one-shot caller is not set up. Ollama dying mid-loop means a looping
caller lost its turn. Each caller judges the stage itself. The pages tell
callers to check for nonzero, never for 1, so a code can be split later
without breaking them.

## Use of AI

Both the use of AI and its disclosure are deliberate. Code and documentation in
this project are written in collaboration with Artificial Intelligence (AI). The
division of labour: the AI explores, challenges assumptions and edge cases, and
drafts; the human initiates, drafts the designs, explores alongside the AI,
reviews every change, and decides what gets committed.

---

**East Van AI** · AI for the rest of us! · Vancouver, BC, Canada

[github.com/east-van-ai](https://github.com/east-van-ai) · <east-van-ai@proton.me>

Copyright (c) 2026 Go Nakamaru
