# AGENTS.md

Guidance for AI coding agents working in this repository.

## Boundaries

- Only `src/software_factory/observability/luml.py` may import `luml`. No other module may.
- `agents/` and `orchestration/` are vendor-neutral. They must not import provider or vendor SDKs.

## Providers

- LLM and observability providers are always injected. Code must not construct them internally.

## Testing

- Tests run with no network access and no credentials.
- Use fakes only. Do not call real providers or services from tests.
- Every behaviour has a test.
- CI runs the lockfile, format, lint and test checks on every pull request.

## Conventions

- Every dependency (runtime, dev, and build) is pinned to an exact version with `==`.
- GitHub Actions are pinned to a full commit SHA, with the version in a comment.
- Once Renovate onboarding is merged, version bumps come from Renovate PRs, not by hand. Until then, bump by hand, keeping `==` pins and regenerating `uv.lock`.
- Add type hints to all functions, including tests.
- Lint and format with ruff. Run these exact commands before finishing a change:
  - `uv run ruff format .`
  - `uv run ruff check .`
  - `uv run pytest`

## Security

- Never log secrets (API keys, tokens, credentials, `.env` contents).
- Every write to an observability backend goes through `redact()`.

## Commits and pull requests

- Use Conventional Commits for commit messages (for example `feat:`, `fix:`, `docs:`).
- Each PR contains exactly one commit.
- `Co-Authored-By:` trailers are allowed in commit messages.
