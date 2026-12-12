"""Backend-neutral observability contract.

Backends implement ``ObservabilityProvider``. Every write a backend makes must go
through ``redact()``. Timestamps are timezone-aware UTC.
"""

import re
import uuid
from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from types import TracebackType
from typing import Any, Self

REDACTED = "[REDACTED]"


class RunStatus(StrEnum):
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


@dataclass
class RunContext:
    """Mutable handle for one agent run, returned by ``start_run``."""

    session_id: str
    run_id: str
    agent_id: str
    trace_id: str | None
    status: RunStatus
    started_at: datetime
    ended_at: datetime | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class NodeContext:
    """Mutable handle for one node within a run, returned by ``start_node``."""

    name: str
    node_id: str
    started_at: datetime
    status: RunStatus = RunStatus.RUNNING
    ended_at: datetime | None = None


class ObservabilityProvider(ABC):
    """Contract every observability backend implements.

    Providers are injected, never constructed by library code. Every write to a
    backend goes through ``redact()``. Timestamps are timezone-aware UTC.
    """

    @abstractmethod
    def start_run(
        self,
        *,
        session_id: str,
        agent_id: str,
        metadata: Mapping[str, Any] | None = None,
        run_id: str | None = None,
    ) -> RunContext:
        """Open a run. ``run_id`` is generated when not given."""

    @abstractmethod
    def end_run(
        self,
        run: RunContext,
        *,
        status: RunStatus,
        error: BaseException | str | None = None,
    ) -> None:
        """Close a run. Idempotent: calls after the first have no effect."""

    @abstractmethod
    def record_metadata(self, run: RunContext, metadata: Mapping[str, Any]) -> None:
        """Attach metadata to a run in the backend."""

    @abstractmethod
    def start_node(self, run: RunContext, name: str) -> NodeContext:
        """Open a node within a run."""

    @abstractmethod
    def end_node(self, run: RunContext, node: NodeContext, *, status: RunStatus) -> None:
        """Close a node within a run."""

    @abstractmethod
    def record_llm_call(
        self,
        run: RunContext,
        *,
        node: NodeContext | None,
        model: str | None,
        messages: Sequence[Mapping[str, Any]],
        response: str | None,
        usage: Mapping[str, int] | None,
        started_at: datetime,
        ended_at: datetime,
        error: BaseException | str | None,
    ) -> None:
        """Record one LLM call made during a run, optionally within a node."""

    @abstractmethod
    def record_error(
        self,
        run: RunContext,
        error: BaseException | str,
        *,
        node: NodeContext | None = None,
    ) -> None:
        """Record an error against a run, optionally within a node."""

    @abstractmethod
    def close(self) -> None:
        """Flush and release backend resources."""

    @contextmanager
    def track_node(self, run: RunContext, name: str) -> Iterator[NodeContext]:
        """Trace a node for the duration of a ``with`` block.

        On an exception the node ends as FAILED and the exception is re-raised. On
        normal exit the node ends as FAILED if the body set ``node.status`` to FAILED,
        otherwise as SUCCEEDED. The error is not recorded; call ``record_error`` for that.
        """
        node = self.start_node(run, name)
        try:
            yield node
        except BaseException:
            self.end_node(run, node, status=RunStatus.FAILED)
            raise
        status = RunStatus.FAILED if node.status == RunStatus.FAILED else RunStatus.SUCCEEDED
        self.end_node(run, node, status=status)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Close the provider. Never suppresses exceptions."""
        self.close()


class NoOpObservabilityProvider(ObservabilityProvider):
    """Provider that records nothing. Use it when observability is disabled."""

    def start_run(
        self,
        *,
        session_id: str,
        agent_id: str,
        metadata: Mapping[str, Any] | None = None,
        run_id: str | None = None,
    ) -> RunContext:
        return RunContext(
            session_id=session_id,
            run_id=run_id if run_id is not None else str(uuid.uuid4()),
            agent_id=agent_id,
            trace_id=None,
            status=RunStatus.RUNNING,
            started_at=datetime.now(UTC),
            metadata=dict(metadata or {}),
        )

    def end_run(
        self,
        run: RunContext,
        *,
        status: RunStatus,
        error: BaseException | str | None = None,
    ) -> None:
        if run.ended_at is not None:
            return
        run.status = status
        run.ended_at = datetime.now(UTC)

    def record_metadata(self, run: RunContext, metadata: Mapping[str, Any]) -> None:
        """Discard the metadata."""

    def start_node(self, run: RunContext, name: str) -> NodeContext:
        return NodeContext(name=name, node_id=str(uuid.uuid4()), started_at=datetime.now(UTC))

    def end_node(self, run: RunContext, node: NodeContext, *, status: RunStatus) -> None:
        node.status = status
        node.ended_at = datetime.now(UTC)

    def record_llm_call(
        self,
        run: RunContext,
        *,
        node: NodeContext | None,
        model: str | None,
        messages: Sequence[Mapping[str, Any]],
        response: str | None,
        usage: Mapping[str, int] | None,
        started_at: datetime,
        ended_at: datetime,
        error: BaseException | str | None,
    ) -> None:
        """Discard the call."""

    def record_error(
        self,
        run: RunContext,
        error: BaseException | str,
        *,
        node: NodeContext | None = None,
    ) -> None:
        """Discard the error."""

    def close(self) -> None:
        """Nothing to release."""


_SECRET_KEY = re.compile(
    r"(?i)(api[_-]?key|secret|token$|password|passwd|authorization"
    r"|credential|cookie|private[_-]?key)"
)

_SECRET_VALUE_PATTERNS = (
    re.compile(r"(?<![A-Za-z0-9])sk-ant-[\w-]+"),
    re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{16,}"),
    re.compile(r"(?<![A-Za-z0-9])(?i:Bearer)[ \t]+[A-Za-z0-9._~+/=-]+"),
    re.compile(r"(?<![A-Za-z0-9])AKIA[0-9A-Z]{16}"),
    re.compile(r"(?<![A-Za-z0-9])gh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"(?<![A-Za-z0-9])xox[baprs]-[A-Za-z0-9-]+"),
)

# Free-text ``key<sep>value`` uses the same rule as dict keys: the value is masked if and
# only if ``_SECRET_KEY`` matches the whole key name. ``_redact_assignments`` is a linear
# scan. ``_ASSIGNMENT_KEY`` finds the next key, its optional quotes and its separator.
# The key may start after any character that is not a key character, so keys inside
# URLs and after ``&``, ``;`` or ``=`` are found. A non-secret key is copied through its
# separator and the scan resumes there, so it never consumes the pairs in its value.
# A secret key's value is matched at the separator and only that value is masked. The
# key, its quotes and the separator are kept. Best-effort: a quoted value runs to its
# closing quote, honouring backslash escapes. An unquoted value stops at whitespace, a
# comma, a quote, ``}``, ``&`` or ``;``, so a value with spaces is only partly masked.
# For authorization and cookie keys an unquoted value runs to the end of the line, a
# closing quote or ``}``.
_ASSIGNMENT_KEY = re.compile(
    r"(?i)(?<![A-Za-z0-9_-])(?P<quote>[\"']?)(?P<key>[A-Za-z][A-Za-z0-9_-]*)(?P=quote)"
    r"[ \t]*[:=][ \t]*"
)
_LINE_KEY = re.compile(r"(?i)authorization|cookie")
_BARE_VALUE = re.compile(r"(?P<quoted>\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*')|[\"']?[^\s\"',}&;]+")
_LINE_VALUE = re.compile(
    r"(?P<quoted>\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*')|(?=\S)[\"']?[^\r\n\"'}]+"
)


def _redact_assignments(text: str) -> str:
    out: list[str] = []
    pos = 0
    while (assignment := _ASSIGNMENT_KEY.search(text, pos)) is not None:
        out.append(text[pos : assignment.end()])
        pos = assignment.end()
        key = assignment["key"]
        if _SECRET_KEY.search(key) is None:
            continue
        value_re = _LINE_VALUE if _LINE_KEY.search(key) else _BARE_VALUE
        value = value_re.match(text, pos)
        if value is None:
            continue
        quoted = value["quoted"]
        out.append(REDACTED if quoted is None else quoted[0] + REDACTED + quoted[-1])
        pos = value.end()
    out.append(text[pos:])
    return "".join(out)


def _redact_text(text: str) -> str:
    # Key-based masking runs first so it sees the original, balanced quotes.
    text = _redact_assignments(text)
    for pattern in _SECRET_VALUE_PATTERNS:
        text = pattern.sub(REDACTED, text)
    return text


def _redact(value: Any) -> Any:
    if isinstance(value, str):
        return _redact_text(value)
    if isinstance(value, Mapping):
        return {
            key: REDACTED if isinstance(key, str) and _SECRET_KEY.search(key) else _redact(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_redact(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact(item) for item in value)
    return value


def redact[T](value: T) -> T:
    """Return ``value`` with secrets masked. Best-effort: it catches common credential
    shapes, not every possible secret.

    Containers are copied, never mutated. Dicts, lists and tuples come back as plain
    dict, list and tuple: Mapping subclasses, namedtuples and other container types
    are not preserved. Bytes and other non-str leaves are out of scope and are passed
    through unchanged.
    """
    return _redact(value)
