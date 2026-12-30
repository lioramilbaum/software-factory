import ast
import importlib.util
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatResult

import software_factory.observability as observability_package
from software_factory.agents import AgentError, ArchitectureAgent, ArchitectureRecommendation
from software_factory.agents.architecture import SYSTEM_PROMPT
from software_factory.observability import (
    NodeContext,
    NoOpObservabilityProvider,
    ObservabilityProvider,
    RunContext,
    RunStatus,
)
from software_factory.orchestration import build_graph
from software_factory.orchestration.graph import ARCHITECTURE_NODE, WorkflowContext

# find_spec locates the package without executing its __init__.py.
ORCHESTRATION_SPEC = importlib.util.find_spec("software_factory.orchestration")
assert ORCHESTRATION_SPEC is not None and ORCHESTRATION_SPEC.origin is not None
ORCHESTRATION_DIR = Path(ORCHESTRATION_SPEC.origin).parent
ORCHESTRATION_MODULE_PATHS = sorted(ORCHESTRATION_DIR.rglob("*.py"))
ALLOWED_PACKAGES = ("langgraph", "software_factory.agents", "software_factory.orchestration")
OBSERVABILITY_ROOT = "software_factory.observability"
ALLOWED_OBSERVABILITY_MODULES = {OBSERVABILITY_ROOT, f"{OBSERVABILITY_ROOT}.base"}


def _in_package(name: str, package: str) -> bool:
    return name == package or name.startswith(f"{package}.")


def _is_allowed(name: str) -> bool:
    return (
        name.split(".")[0] in sys.stdlib_module_names
        or any(_in_package(name, package) for package in ALLOWED_PACKAGES)
        or name in ALLOWED_OBSERVABILITY_MODULES
    )


def _resolve_from(node: ast.ImportFrom, module_name: str) -> str:
    """Absolute module named by ``from ... import``; ``module_name`` is the importing file.

    For a package file ``module_name`` ends in ``.__init__``, which is what makes the level
    arithmetic work.
    """
    if node.level == 0:
        return node.module or ""
    package = module_name.split(".")[: -node.level]
    if node.module is not None:
        package.append(node.module)
    return ".".join(package)


def disallowed_imports(source: str, module_name: str) -> list[str]:
    """Imports in ``source`` that break the orchestration boundary, relative imports resolved."""
    found: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found += [alias.name for alias in node.names if not _is_allowed(alias.name)]
        elif isinstance(node, ast.ImportFrom):
            module = _resolve_from(node, module_name)
            if module == OBSERVABILITY_ROOT:
                exported = observability_package.__all__
                found += [
                    f"{module}.{alias.name}"
                    for alias in node.names
                    if alias.name != "*"
                    and alias.name not in exported
                    and f"{module}.{alias.name}" not in ALLOWED_OBSERVABILITY_MODULES
                ]
            elif not _is_allowed(module):
                found.append(module)
    return found


def test_orchestration_modules_are_discovered() -> None:
    assert "__init__.py" in {path.name for path in ORCHESTRATION_MODULE_PATHS}


@pytest.mark.parametrize(
    "path",
    ORCHESTRATION_MODULE_PATHS,
    ids=lambda path: str(path.relative_to(ORCHESTRATION_DIR)),
)
def test_orchestration_module_imports_are_allowed(path: Path) -> None:
    relative = path.relative_to(ORCHESTRATION_DIR).with_suffix("")
    module_name = ".".join(["software_factory", "orchestration", *relative.parts])
    found = disallowed_imports(path.read_text(encoding="utf-8"), module_name)
    allowed = ", ".join(ALLOWED_PACKAGES)
    assert found == [], (
        f"{module_name} imports {found}, which are not allowed. Allowed: the standard library, "
        f"{allowed}, and {OBSERVABILITY_ROOT} (only names in its __all__, or its base module). "
        "Use `from software_factory.agents import X`, not `from software_factory import agents`."
    )


MODULE = "software_factory.orchestration.graph"


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("import luml", ["luml"]),
        ("from luml import x", ["luml"]),
        ("import opentelemetry", ["opentelemetry"]),
        ("import langchain_openai", ["langchain_openai"]),
        ("import langgraph_sdk", ["langgraph_sdk"]),
        ("import software_factory.agents_x", ["software_factory.agents_x"]),
        ("import software_factory.observability.luml", ["software_factory.observability.luml"]),
        (
            "from software_factory.observability.luml import X",
            ["software_factory.observability.luml"],
        ),
        (
            "from software_factory.observability import luml",
            ["software_factory.observability.luml"],
        ),
        ("from ..observability import luml", ["software_factory.observability.luml"]),
        ("from software_factory import agents", ["software_factory"]),
        ("from .. import observability", ["software_factory"]),
        ("def build():\n    import luml\n", ["luml"]),
    ],
)
def test_bad_imports_are_reported(source: str, expected: list[str]) -> None:
    assert disallowed_imports(source, MODULE) == expected


@pytest.mark.parametrize(
    ("module_name", "source", "expected"),
    [
        (
            "software_factory.orchestration.sub.node",
            "from ...observability import luml",
            ["software_factory.observability.luml"],
        ),
        (
            "software_factory.orchestration.__init__",
            "from ..observability import luml",
            ["software_factory.observability.luml"],
        ),
        ("software_factory.orchestration.__init__", "from .graph import build_graph", []),
        ("software_factory.orchestration.sub.__init__", "from ..graph import build_graph", []),
        ("software_factory.orchestration.graph", "from .... import x", [""]),
    ],
)
def test_relative_imports_resolve_from_module_name(
    module_name: str, source: str, expected: list[str]
) -> None:
    assert disallowed_imports(source, module_name) == expected


@pytest.mark.parametrize(
    "source",
    [
        "import json\nimport os.path",
        "from langgraph.graph import StateGraph",
        "from software_factory.agents import ArchitectureAgent",
        "from software_factory.observability import ObservabilityProvider",
        "from software_factory.observability.base import RunContext",
        "from software_factory.observability import base",
        "from ..observability import base",
        "from software_factory.observability import *",
        "from .state import State",
    ],
)
def test_good_imports_are_not_reported(source: str) -> None:
    assert disallowed_imports(source, MODULE) == []


# Graph behaviour


class RecordingProvider(NoOpObservabilityProvider):
    """Logs every provider call, in order, as ``(method name, arguments)``."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def start_run(
        self,
        *,
        session_id: str,
        agent_id: str,
        metadata: Mapping[str, Any] | None = None,
        run_id: str | None = None,
    ) -> RunContext:
        run = super().start_run(
            session_id=session_id, agent_id=agent_id, metadata=metadata, run_id=run_id
        )
        self.calls.append(("start_run", {"run": run}))
        return run

    def end_run(
        self,
        run: RunContext,
        *,
        status: RunStatus,
        error: BaseException | str | None = None,
    ) -> None:
        self.calls.append(("end_run", {"run": run, "status": status, "error": error}))
        super().end_run(run, status=status, error=error)

    def record_metadata(self, run: RunContext, metadata: Mapping[str, Any]) -> None:
        self.calls.append(("record_metadata", {"run": run, "metadata": metadata}))

    def start_node(self, run: RunContext, name: str) -> NodeContext:
        node = super().start_node(run, name)
        self.calls.append(("start_node", {"run": run, "node": node}))
        return node

    def end_node(self, run: RunContext, node: NodeContext, *, status: RunStatus) -> None:
        self.calls.append(("end_node", {"run": run, "node": node, "status": status}))
        super().end_node(run, node, status=status)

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
        call = {
            "run": run,
            "node": node,
            "model": model,
            "messages": messages,
            "response": response,
            "usage": usage,
            "started_at": started_at,
            "ended_at": ended_at,
            "error": error,
        }
        self.calls.append(("record_llm_call", call))

    def record_error(
        self,
        run: RunContext,
        error: BaseException | str,
        *,
        node: NodeContext | None = None,
    ) -> None:
        self.calls.append(("record_error", {"run": run, "error": error, "node": node}))

    def close(self) -> None:
        self.calls.append(("close", {}))


class ListeningChatModel(GenericFakeChatModel):
    """Fake chat model that passes the last message it receives to ``on_prompt``."""

    on_prompt: Callable[[str], None]

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.on_prompt(str(messages[-1].content))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def recommendation(summary: str) -> ArchitectureRecommendation:
    return ArchitectureRecommendation(summary=summary, components=["api"], rationale="simple")


def workflow_context(
    provider: ObservabilityProvider,
    reply: ArchitectureRecommendation | AIMessage,
    on_prompt: Callable[[str], None] = lambda _: None,
) -> WorkflowContext:
    message = reply if isinstance(reply, AIMessage) else AIMessage(reply.model_dump_json())
    llm = ListeningChatModel(messages=iter([message]), on_prompt=on_prompt)
    agent = ArchitectureAgent(llm)
    run = provider.start_run(session_id="session-1", agent_id=agent.agent_id)
    return WorkflowContext(agent=agent, provider=provider, run=run)


def test_graph_returns_recommendation_and_tracks_the_node() -> None:
    provider = RecordingProvider()
    expected = recommendation("todo app")

    def on_prompt(prompt: str) -> None:
        provider.calls.append(("llm", {"prompt": prompt}))

    context = workflow_context(provider, expected, on_prompt)
    state = build_graph().invoke({"requirement": "build a todo app"}, context=context)

    assert state["recommendation"] == expected
    assert [name for name, _ in provider.calls] == [
        "start_run",
        "start_node",
        "llm",
        "record_llm_call",
        "end_node",
    ]
    _, started, prompted, _, ended = (arguments for _, arguments in provider.calls)
    assert started["run"] is context.run
    assert started["node"].name == ARCHITECTURE_NODE
    assert prompted["prompt"] == "build a todo app"
    assert ended["run"] is context.run
    assert ended["node"] is started["node"]
    assert ended["status"] == RunStatus.SUCCEEDED


def test_graph_runs_with_noop_provider() -> None:
    expected = recommendation("todo app")
    context = workflow_context(NoOpObservabilityProvider(), expected)
    state = build_graph().invoke({"requirement": "build a todo app"}, context=context)
    assert state["recommendation"] == expected


def test_compiled_graph_is_reusable_with_a_new_context() -> None:
    graph = build_graph()
    for summary in ("first", "second"):
        provider = RecordingProvider()
        context = workflow_context(provider, recommendation(summary))
        state = graph.invoke({"requirement": "build a todo app"}, context=context)
        assert state["recommendation"] == recommendation(summary)
        assert [name for name, _ in provider.calls] == [
            "start_run",
            "start_node",
            "record_llm_call",
            "end_node",
        ]


def test_llm_call_is_forwarded_to_the_provider() -> None:
    provider = RecordingProvider()
    expected = recommendation("todo app")
    reply = AIMessage(
        expected.model_dump_json(),
        usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        response_metadata={"model_name": "fake-1"},
    )
    prompted_at: list[datetime] = []

    def on_prompt(_: str) -> None:
        prompted_at.append(datetime.now(UTC))

    context = workflow_context(provider, reply, on_prompt)
    build_graph().invoke({"requirement": "build a todo app"}, context=context)

    names = [name for name, _ in provider.calls]
    assert names == ["start_run", "start_node", "record_llm_call", "end_node"]
    _, started, recorded, _ = (arguments for _, arguments in provider.calls)
    assert recorded["run"] is context.run
    assert recorded["node"] is started["node"]
    assert recorded["model"] == "fake-1"
    assert recorded["messages"] == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "build a todo app"},
    ]
    assert recorded["response"] == expected.model_dump_json()
    assert recorded["usage"] == {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
    assert recorded["error"] is None
    assert recorded["started_at"] <= prompted_at[0] <= recorded["ended_at"]


def test_failed_llm_call_is_forwarded_to_the_provider() -> None:
    provider = RecordingProvider()

    def on_prompt(_: str) -> None:
        raise RuntimeError("llm down")

    context = workflow_context(provider, recommendation("todo app"), on_prompt)
    with pytest.raises(AgentError, match="LLM call failed"):
        build_graph().invoke({"requirement": "build a todo app"}, context=context)

    recorded = [arguments for name, arguments in provider.calls if name == "record_llm_call"]
    assert len(recorded) == 1
    assert recorded[0]["error"] == "RuntimeError: llm down"
    assert recorded[0]["response"] is None
    assert recorded[0]["usage"] is None
    assert recorded[0]["messages"] == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "build a todo app"},
    ]
