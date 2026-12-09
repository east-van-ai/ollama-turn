# Changelog

## [Unreleased]

## [0.1.0] - 2026-12-09

### Added

- `chat MODEL` sends stdin as one user message to Ollama's `/api/chat` at temperature
  0 and prints the reply text.
- `chat MODEL --json` reads an `/api/chat` body less `model` and `stream`, merges in
  temperature 0 unless set, and prints Ollama's whole reply as it came.
- Bare `models` prints its page, then the models Ollama has pulled, sorted, with
  each one's parameter count, maximum context, and capabilities.
- `models --json` prints Ollama's `/api/tags` reply as it came, and exits 1 when
  Ollama cannot be reached or refuses.
- `version` and `--version` print the installed version.
