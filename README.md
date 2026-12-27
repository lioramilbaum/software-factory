# software-factory
Open-source framework for building an agentic Software Factory, including orchestration, intent management, observability, and evaluation.

## Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)

## Installation

`mise install` installs the uv version that CI uses, pinned in `mise.toml`. If mise is not activated in your shell, prefix commands with `mise exec --`, for example `mise exec -- uv sync`.

```sh
mise install
uv sync
```

## Development

```sh
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

See [AGENTS.md](AGENTS.md) for guidance on boundaries, testing, and conventions.

## Project planning

- [Prioritized roadmap, milestones, and issue dependencies](PROJECT.md)
- [Open issues](https://github.com/lioramilbaum/software-factory/issues)
