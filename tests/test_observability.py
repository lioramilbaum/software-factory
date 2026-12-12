import ast
import copy
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

import software_factory.observability.base as base_module
from software_factory.observability import (
    REDACTED,
    NodeContext,
    NoOpObservabilityProvider,
    ObservabilityProvider,
    RunContext,
    RunStatus,
    redact,
)

LEAKY_VALUE = "leaky-value"


class RecordingProvider(NoOpObservabilityProvider):
    def __init__(self) -> None:
        self.calls: list[tuple[object, ...]] = []

    def start_node(self, run: RunContext, name: str) -> NodeContext:
        self.calls.append(("start_node", name))
        return super().start_node(run, name)

    def end_node(self, run: RunContext, node: NodeContext, *, status: RunStatus) -> None:
        self.calls.append(("end_node", node.name, status))
        super().end_node(run, node, status=status)

    def record_error(
        self,
        run: RunContext,
        error: BaseException | str,
        *,
        node: NodeContext | None = None,
    ) -> None:
        self.calls.append(("record_error", error))
        super().record_error(run, error, node=node)

    def close(self) -> None:
        self.calls.append(("close",))
        super().close()


@pytest.fixture
def provider() -> NoOpObservabilityProvider:
    return NoOpObservabilityProvider()


@pytest.fixture
def run(provider: NoOpObservabilityProvider) -> RunContext:
    return provider.start_run(session_id="session-1", agent_id="agent-1")


# Contract


def test_base_class_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError):
        ObservabilityProvider()


def test_subclass_missing_methods_cannot_be_instantiated() -> None:
    class Incomplete(ObservabilityProvider):
        """Implements nothing."""

    with pytest.raises(TypeError):
        Incomplete()


def test_noop_is_a_provider() -> None:
    assert isinstance(NoOpObservabilityProvider(), ObservabilityProvider)


# Lifecycle


def test_start_run_fills_ids_and_defaults(provider: NoOpObservabilityProvider) -> None:
    run = provider.start_run(session_id="s", agent_id="a")
    assert run.session_id == "s"
    assert run.agent_id == "a"
    assert run.run_id
    assert run.trace_id is None
    assert run.status == RunStatus.RUNNING
    assert run.started_at.tzinfo == UTC
    assert run.ended_at is None
    assert run.metadata == {}


def test_start_run_copies_metadata(provider: NoOpObservabilityProvider) -> None:
    given: dict[str, Any] = {"k": "v"}
    run = provider.start_run(session_id="s", agent_id="a", metadata=given)
    assert run.metadata == {"k": "v"}
    assert run.metadata is not given
    given["k"] = "changed"
    assert run.metadata == {"k": "v"}


def test_end_run_sets_status_and_end_time(
    provider: NoOpObservabilityProvider, run: RunContext
) -> None:
    provider.end_run(run, status=RunStatus.SUCCEEDED)
    assert run.status == RunStatus.SUCCEEDED
    assert run.ended_at is not None
    assert run.started_at <= run.ended_at


def test_start_run_honours_explicit_run_id(provider: NoOpObservabilityProvider) -> None:
    run = provider.start_run(session_id="s", agent_id="a", run_id="run-1")
    assert run.run_id == "run-1"


def test_runs_in_same_session_get_distinct_ids(provider: NoOpObservabilityProvider) -> None:
    first = provider.start_run(session_id="s", agent_id="a")
    second = provider.start_run(session_id="s", agent_id="a")
    assert first.run_id != second.run_id


def test_end_run_is_idempotent(provider: NoOpObservabilityProvider, run: RunContext) -> None:
    provider.end_run(run, status=RunStatus.SUCCEEDED)
    first_end = run.ended_at
    provider.end_run(run, status=RunStatus.FAILED, error="late")
    assert run.status == RunStatus.SUCCEEDED
    assert run.ended_at == first_end


def test_start_node_fills_ids_and_defaults(
    provider: NoOpObservabilityProvider, run: RunContext
) -> None:
    node = provider.start_node(run, "plan")
    assert node.name == "plan"
    assert node.node_id
    assert node.started_at.tzinfo == UTC
    assert node.status == RunStatus.RUNNING
    assert node.ended_at is None


def test_start_node_ids_are_unique(provider: NoOpObservabilityProvider, run: RunContext) -> None:
    first = provider.start_node(run, "plan")
    second = provider.start_node(run, "plan")
    assert first.node_id != second.node_id


# track_node


def test_track_node_success_ends_succeeded(run: RunContext) -> None:
    provider = RecordingProvider()
    with provider.track_node(run, "plan") as node:
        pass
    assert node.ended_at is not None
    assert node.status == RunStatus.SUCCEEDED
    assert provider.calls == [
        ("start_node", "plan"),
        ("end_node", "plan", RunStatus.SUCCEEDED),
    ]


def test_track_node_exception_ends_failed_and_reraises(run: RunContext) -> None:
    provider = RecordingProvider()
    with pytest.raises(RuntimeError, match="boom"), provider.track_node(run, "plan") as node:
        raise RuntimeError("boom")
    assert node.ended_at is not None
    assert provider.calls == [
        ("start_node", "plan"),
        ("end_node", "plan", RunStatus.FAILED),
    ]


def test_track_node_status_set_in_body_ends_failed(run: RunContext) -> None:
    provider = RecordingProvider()
    with provider.track_node(run, "plan") as node:
        node.status = RunStatus.FAILED
    assert provider.calls == [
        ("start_node", "plan"),
        ("end_node", "plan", RunStatus.FAILED),
    ]


# Context manager


def test_with_provider_closes_on_normal_exit() -> None:
    provider = RecordingProvider()
    with provider:
        pass
    assert provider.calls == [("close",)]


def test_with_provider_closes_and_propagates_exception() -> None:
    provider = RecordingProvider()
    with pytest.raises(ValueError, match="boom"), provider:
        raise ValueError("boom")
    assert provider.calls == [("close",)]


# No-op record methods


def test_noop_record_methods_accept_full_signatures_and_return_none(
    provider: NoOpObservabilityProvider, run: RunContext
) -> None:
    now = datetime.now(UTC)
    node = provider.start_node(run, "plan")
    assert provider.record_metadata(run, {"k": "v"}) is None
    assert (
        provider.record_llm_call(
            run,
            node=node,
            model="model-x",
            messages=[{"role": "user", "content": "hi"}],
            response="hello",
            usage={"input_tokens": 1, "output_tokens": 2},
            started_at=now,
            ended_at=now,
            error=None,
        )
        is None
    )
    assert provider.record_error(run, RuntimeError("boom"), node=node) is None
    assert provider.record_error(run, "boom") is None
    assert provider.close() is None


# Redaction: keys


@pytest.mark.parametrize(
    "key",
    [
        "api_key",
        "API-Key",
        "x-api-key",
        "client_secret",
        "access_token",
        "token",
        "password",
        "passwd",
        "Authorization",
        "credentials",
        "Cookie",
        "private_key",
    ],
)
def test_redact_masks_sensitive_keys(key: str) -> None:
    raw = {key: LEAKY_VALUE, "model": "gpt-x"}
    assert redact(raw) == {key: REDACTED, "model": "gpt-x"}


# Redaction: value patterns

VALUE_SAMPLES = [
    ("anthropic", "sk-ant-" + "api03-abcDEF123"),
    ("openai", "sk-" + "A" * 20),
    ("bearer", "Bearer " + "abc.def-123"),
    ("aws", "AKIA" + "IOSFODNN7EXAMPLE"),
    ("github", "gh" + "p_" + "x" * 36),
    ("slack", "xox" + "b-123-456-abc"),
]


@pytest.mark.parametrize(("name", "sample"), VALUE_SAMPLES, ids=[s[0] for s in VALUE_SAMPLES])
def test_redact_masks_secret_values_and_keeps_surrounding_text(name: str, sample: str) -> None:
    assert redact("use " + sample + " now") == "use " + REDACTED + " now"


@pytest.mark.parametrize(
    ("sample", "expected"),
    [
        ('{"password": "hunter2"}', '{"password": "[REDACTED]"}'),
        ('{"api_key": "abc", "n": 1}', '{"api_key": "[REDACTED]", "n": 1}'),
        ('password = "correct horse battery"', 'password = "[REDACTED]"'),
        ("secret='a b'", "secret='[REDACTED]'"),
        ("token=abc123 next", "token=[REDACTED] next"),
        ("api_key=abc123", "api_key=[REDACTED]"),
        ("x-api-key: abc123", "x-api-key: [REDACTED]"),
        ("access_token=abc", "access_token=[REDACTED]"),
        ("client_secret=abc", "client_secret=[REDACTED]"),
        ("refresh_token=abc", "refresh_token=[REDACTED]"),
        ("my_password=abc", "my_password=[REDACTED]"),
        ("cookie=abc", "cookie=[REDACTED]"),
        ("Authorization=xyz", "Authorization=[REDACTED]"),
        ("max_token=5", "max_token=[REDACTED]"),
        ('{"max_token": 5}', '{"max_token": [REDACTED]}'),
        ("password=abc&x=1", "password=[REDACTED]&x=1"),
        ("token=abc;x=1", "token=[REDACTED];x=1"),
        ('password = "x"', 'password = "[REDACTED]"'),
        ("password: x", "password: [REDACTED]"),
    ],
)
def test_redact_masks_assigned_value_and_keeps_key(sample: str, expected: str) -> None:
    assert redact(sample) == expected


@pytest.mark.parametrize("sample", ["password=\nfoo", "password:\n  bar", "token=\r\nbaz"])
def test_redact_does_not_mask_value_on_next_line(sample: str) -> None:
    assert redact(sample) == sample


@pytest.mark.parametrize(
    ("sample", "expected"),
    [
        ("https://x.com/cb?access_token=abc&x=1", "https://x.com/cb?access_token=[REDACTED]&x=1"),
        ("url=https://h/?token=abc", "url=https://h/?token=[REDACTED]"),
        ("a=b&password=abc", "a=b&password=[REDACTED]"),
        ("user=bob;password=abc", "user=bob;password=[REDACTED]"),
        ("msg=password=abc", "msg=password=[REDACTED]"),
        ("Error: token=abc", "Error: token=[REDACTED]"),
        (
            "DB=postgres://u:p@h/db?password=x",
            "DB=postgres://u:p@h/db?password=[REDACTED]",
        ),
    ],
)
def test_redact_finds_secret_pairs_after_non_secret_pairs(sample: str, expected: str) -> None:
    assert redact(sample) == expected


@pytest.mark.parametrize(
    ("sample", "expected"),
    [
        ("Cookie: sid=abc; other=1", "Cookie: [REDACTED]"),
        ("Set-Cookie: sid=abc; Path=/", "Set-Cookie: [REDACTED]"),
        ("Cookie: sid=abc, other=1", "Cookie: [REDACTED]"),
        ('{"Cookie": "sid=abc; other=1"}', '{"Cookie": "[REDACTED]"}'),
    ],
)
def test_redact_masks_cookie_header_to_end_of_line(sample: str, expected: str) -> None:
    assert redact(sample) == expected


def test_redact_keeps_empty_authorization_value() -> None:
    assert redact("Authorization: ") == "Authorization: "
    assert redact("Authorization:\n") == "Authorization:\n"


def test_redact_masks_quoted_value_with_escaped_quote() -> None:
    result = redact('{"password": "a\\"bSECRET"}')
    assert result == '{"password": "[REDACTED]"}'
    assert "bSECRET" not in result


@pytest.mark.parametrize(
    ("sample", "expected"),
    [
        (
            '{"authorization": "Bearer abc", "password": "hunter2"}',
            '{"authorization": "[REDACTED]", "password": "[REDACTED]"}',
        ),
        (
            '{"h": "Bearer abc","password":"hunter2"}',
            '{"h": "[REDACTED]","password":"[REDACTED]"}',
        ),
        ('{"h": "Bearer abc", "n": 1}', '{"h": "[REDACTED]", "n": 1}'),
        (
            "{'a': 'Bearer abc', 'api_key': 'zzz'}",
            "{'a': '[REDACTED]', 'api_key': '[REDACTED]'}",
        ),
        (
            '{"slack": "' + "xox" + 'b-123-456-abc", password=zz}',
            '{"slack": "[REDACTED]", password=[REDACTED]}',
        ),
        (
            'Authorization: Bearer abc" -d password=zz',
            'Authorization: [REDACTED]" -d password=[REDACTED]',
        ),
        (
            'curl -H "Authorization: Bearer abc" -d password=zz',
            'curl -H "Authorization: [REDACTED]" -d password=[REDACTED]',
        ),
    ],
)
def test_redact_keeps_json_structure_and_masks_each_secret(sample: str, expected: str) -> None:
    assert redact(sample) == expected


@pytest.mark.parametrize(
    ("sample", "expected"),
    [
        ("Authorization: Basic dXNlcjpwYXNz", "Authorization: [REDACTED]"),
        ("Authorization: Bearer abc", "Authorization: [REDACTED]"),
    ],
)
def test_redact_masks_authorization_unquoted_value_to_end_of_line(
    sample: str, expected: str
) -> None:
    assert redact(sample) == expected


@pytest.mark.parametrize(
    "text",
    ["authorization: bearer abc123", "BEARER abc123", "Authorization: Bearer abc"],
)
def test_redact_masks_case_insensitive_bearer_and_authorization(text: str) -> None:
    result = redact(text)
    assert "abc123" not in result
    assert "abc" not in result.replace(REDACTED, "")
    assert REDACTED in result


def test_redact_masks_authorization_assignment() -> None:
    result = redact("Authorization=xyz")
    assert "xyz" not in result
    assert result == "Authorization=" + REDACTED


def test_redact_masks_max_token_the_same_in_text_and_dict() -> None:
    assert redact("max_token=5") == "max_token=" + REDACTED
    assert redact({"max_token": 5}) == {"max_token": REDACTED}


@pytest.mark.parametrize(
    "text",
    [
        "risk-adjusted-return-metrics",
        "task-management-system-x",
        "sk-learn",
        "tokens used: 5",
        "maghp_" + "x" * 36,
        "XAKIA" + "IOSFODNN7EXAMPLE",
        "forbearer of news",
        "max_tokens=1024",
        "input_tokens: 10",
        "total_tokens=15",
        "Note: something",
    ],
)
def test_redact_does_not_touch_benign_strings(text: str) -> None:
    assert redact(text) == text


def test_redact_handles_adversarial_input_quickly() -> None:
    adversarial = [
        "a" * 100_000,
        "a:" * 50_000,
        '"' * 100_000,
        'password="' + "x" * 100_000,
        "token=" + " " * 100_000 + "x",
        "authorization" * 7_000,
        "a-" * 50_000 + "token:",
        '"a' * 50_000,
        "a=" * 50_000,
        "a=b&" * 50_000,
        "Authorization: " + "x" * 100_000,
    ]
    for text in adversarial:
        started = time.perf_counter()
        redact(text)
        assert time.perf_counter() - started < 1.0


# Redaction: structure


def test_redact_recurses_and_preserves_container_types() -> None:
    raw = {
        "items": [{"name": "ok"}, ("sk-learn", 3)],
        "pair": ("tokens used: 5", None),
        "nested": {"api_key": LEAKY_VALUE, "note": "Bearer abc.def"},
    }
    assert redact(raw) == {
        "items": [{"name": "ok"}, ("sk-learn", 3)],
        "pair": ("tokens used: 5", None),
        "nested": {"api_key": REDACTED, "note": REDACTED},
    }
    assert isinstance(redact(raw)["pair"], tuple)


@pytest.mark.parametrize("value", [5, 1.5, None, True])
def test_redact_passes_non_strings_through(value: object) -> None:
    assert redact(value) == value


def test_redact_does_not_mutate_input() -> None:
    raw = {"api_key": LEAKY_VALUE, "list": ["Bearer xyz"], "tup": ("sk-ant-api03-abc",)}
    original = copy.deepcopy(raw)
    result = redact(raw)
    assert raw == original
    assert result is not raw
    assert result["list"] is not raw["list"]


def test_redact_keeps_usage_data() -> None:
    usage = {
        "input_tokens": 10,
        "output_tokens": 5,
        "total_tokens": 15,
        "max_tokens": 1024,
        "input_token_details": {"cache_read": 0},
    }
    assert redact(usage) == usage


# Import boundary


def test_importing_package_does_not_load_luml() -> None:
    code = (
        "import sys; import software_factory.observability; "
        "print([m for m in sys.modules "
        "if m.startswith(('luml', 'software_factory.observability.luml'))])"
    )
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"


def test_base_module_imports_only_stdlib() -> None:
    source = Path(base_module.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "relative imports are not stdlib"
            assert node.module is not None
            modules = [node.module]
        else:
            continue
        for module in modules:
            assert module.split(".")[0] in sys.stdlib_module_names, module
