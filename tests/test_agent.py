import ast
import dataclasses
import json
import subprocess
import sys
from datetime import UTC
from pathlib import Path
from typing import Any

import pytest
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatResult
from pydantic import ValidationError

import software_factory.agents as agents_package
import software_factory.agents.architecture as architecture_module
from software_factory.agents import (
    AgentError,
    ArchitectureAgent,
    ArchitectureRecommendation,
    LLMCallListener,
    LLMInteraction,
)
from software_factory.agents.architecture import SYSTEM_PROMPT

VALID = {
    "summary": "Small web app",
    "components": ["api", "database"],
    "rationale": "Keeps the scope simple",
    "risks": ["single point of failure"],
}
VALID_JSON = json.dumps(VALID)


class FailingChatModel(BaseChatModel):
    @property
    def _llm_type(self) -> str:
        return "failing"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        raise RuntimeError("llm down")


class NamedFailingChatModel(FailingChatModel):
    model_name: str = "fail-named"


class NamedFakeChatModel(GenericFakeChatModel):
    model_name: str = "fake-named"


def fake_llm(*responses: AIMessage | str) -> GenericFakeChatModel:
    return GenericFakeChatModel(messages=iter(responses))


@pytest.fixture
def recorder() -> tuple[LLMCallListener, list[LLMInteraction]]:
    interactions: list[LLMInteraction] = []
    return interactions.append, interactions


@pytest.fixture(autouse=True)
def no_tracing_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2", "LANGSMITH_API_KEY"):
        monkeypatch.delenv(name, raising=False)


# Contract


def test_agent_id_is_architecture() -> None:
    assert ArchitectureAgent.agent_id == "architecture"


# Successful recommendations


def test_plain_json_returns_recommendation() -> None:
    agent = ArchitectureAgent(fake_llm(VALID_JSON))
    recommendation = agent.recommend("build a todo app")
    assert recommendation == ArchitectureRecommendation(**VALID)
    assert recommendation.summary == "Small web app"
    assert recommendation.components == ["api", "database"]
    assert recommendation.rationale == "Keeps the scope simple"
    assert recommendation.risks == ["single point of failure"]


def test_risks_default_to_empty_list_when_omitted() -> None:
    payload = {"summary": "s", "components": ["api"], "rationale": "r"}
    agent = ArchitectureAgent(fake_llm(json.dumps(payload)))
    assert agent.recommend("req").risks == []


@pytest.mark.parametrize(
    "text",
    [
        "```json\n" + VALID_JSON + "\n```",
        "```\n" + VALID_JSON + "\n```",
        "  \n```json\n" + VALID_JSON + "\n```\n  ",
        "```json " + VALID_JSON + "```",
        "```" + VALID_JSON + "```",
    ],
    ids=[
        "json-tag",
        "no-tag",
        "surrounding-whitespace",
        "single-line-json-tag",
        "single-line-no-tag",
    ],
)
def test_fenced_json_returns_recommendation(text: str) -> None:
    agent = ArchitectureAgent(fake_llm(text))
    assert agent.recommend("build a todo app") == ArchitectureRecommendation(**VALID)


# Prompt and listener messages


def test_llm_receives_system_prompt_and_requirement(
    recorder: tuple[LLMCallListener, list[LLMInteraction]],
) -> None:
    listener, interactions = recorder
    agent = ArchitectureAgent(fake_llm(VALID_JSON))
    agent.recommend("build a todo app", on_llm_call=listener)
    assert len(interactions) == 1
    assert interactions[0].messages == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "build a todo app"},
    ]


def test_system_prompt_describes_the_recommendation_schema() -> None:
    schema = ArchitectureRecommendation.model_json_schema()
    assert json.dumps(schema, indent=2) in SYSTEM_PROMPT
    assert "Do not use Markdown" in SYSTEM_PROMPT


# LLM failures


def test_llm_exception_raises_agent_error_with_cause() -> None:
    agent = ArchitectureAgent(FailingChatModel())
    with pytest.raises(AgentError, match="LLM call failed") as excinfo:
        agent.recommend("build a todo app")
    assert isinstance(excinfo.value.__cause__, RuntimeError)
    assert str(excinfo.value.__cause__) == "llm down"


def test_llm_exception_notifies_listener_with_error(
    recorder: tuple[LLMCallListener, list[LLMInteraction]],
) -> None:
    listener, interactions = recorder
    agent = ArchitectureAgent(FailingChatModel())
    with pytest.raises(AgentError):
        agent.recommend("build a todo app", on_llm_call=listener)
    assert len(interactions) == 1
    interaction = interactions[0]
    assert interaction.error is not None
    assert "llm down" in interaction.error
    assert interaction.response_text is None
    assert interaction.usage is None
    assert interaction.model is None
    assert interaction.messages == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "build a todo app"},
    ]
    assert interaction.started_at <= interaction.ended_at
    assert interaction.started_at.tzinfo == UTC
    assert interaction.ended_at.tzinfo == UTC


def test_llm_failure_falls_back_to_llm_model_name(
    recorder: tuple[LLMCallListener, list[LLMInteraction]],
) -> None:
    listener, interactions = recorder
    agent = ArchitectureAgent(NamedFailingChatModel())
    with pytest.raises(AgentError):
        agent.recommend("build a todo app", on_llm_call=listener)
    assert interactions[0].model == "fail-named"


# Invalid responses


@pytest.mark.parametrize(
    "raw",
    [
        "not json at all",
        json.dumps({"summary": "s", "components": []}),
        json.dumps({"summary": "s", "components": "api", "rationale": "r"}),
        "",
    ],
    ids=["non-json", "missing-field", "wrong-type", "empty"],
)
def test_invalid_json_raises_agent_error(raw: str) -> None:
    agent = ArchitectureAgent(fake_llm(raw))
    with pytest.raises(AgentError, match="invalid recommendation") as excinfo:
        agent.recommend("build a todo app")
    assert isinstance(excinfo.value.__cause__, ValidationError)


def test_invalid_json_is_still_reported_to_listener(
    recorder: tuple[LLMCallListener, list[LLMInteraction]],
) -> None:
    listener, interactions = recorder
    raw = "not json at all"
    agent = ArchitectureAgent(fake_llm(raw))
    with pytest.raises(AgentError):
        agent.recommend("build a todo app", on_llm_call=listener)
    assert len(interactions) == 1
    assert interactions[0].response_text == raw
    assert interactions[0].error is None


# Requirement validation


@pytest.mark.parametrize("requirement", ["", "   \n"], ids=["empty", "whitespace"])
def test_empty_requirement_raises_agent_error(
    requirement: str,
    recorder: tuple[LLMCallListener, list[LLMInteraction]],
) -> None:
    listener, interactions = recorder
    agent = ArchitectureAgent(FailingChatModel())
    with pytest.raises(AgentError, match="requirement must not be empty") as excinfo:
        agent.recommend(requirement, on_llm_call=listener)
    assert excinfo.value.__cause__ is None
    assert interactions == []


# Model name and usage reporting


def test_success_reports_model_name_and_usage(
    recorder: tuple[LLMCallListener, list[LLMInteraction]],
) -> None:
    listener, interactions = recorder
    response = AIMessage(
        content=VALID_JSON,
        usage_metadata={
            "input_tokens": 10,
            "output_tokens": 5,
            "total_tokens": 15,
            "input_token_details": {"cache_read": 0},
        },
        response_metadata={"model_name": "fake-1"},
    )
    agent = ArchitectureAgent(fake_llm(response))
    agent.recommend("build a todo app", on_llm_call=listener)
    assert len(interactions) == 1
    interaction = interactions[0]
    assert interaction.model == "fake-1"
    assert interaction.usage == {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
    assert "input_token_details" not in (interaction.usage or {})
    assert interaction.error is None
    assert interaction.response_text == VALID_JSON


def test_model_name_falls_back_to_model_key(
    recorder: tuple[LLMCallListener, list[LLMInteraction]],
) -> None:
    listener, interactions = recorder
    response = AIMessage(content=VALID_JSON, response_metadata={"model": "fake-2"})
    agent = ArchitectureAgent(fake_llm(response))
    agent.recommend("build a todo app", on_llm_call=listener)
    assert interactions[0].model == "fake-2"


def test_model_name_falls_back_to_llm_attribute(
    recorder: tuple[LLMCallListener, list[LLMInteraction]],
) -> None:
    listener, interactions = recorder
    agent = ArchitectureAgent(NamedFakeChatModel(messages=iter([VALID_JSON])))
    agent.recommend("build a todo app", on_llm_call=listener)
    assert interactions[0].model == "fake-named"


def test_model_name_is_none_when_unknown(
    recorder: tuple[LLMCallListener, list[LLMInteraction]],
) -> None:
    listener, interactions = recorder
    agent = ArchitectureAgent(fake_llm(VALID_JSON))
    agent.recommend("build a todo app", on_llm_call=listener)
    assert interactions[0].model is None


# Listener behaviour


def test_recommend_without_listener_works() -> None:
    agent = ArchitectureAgent(fake_llm(VALID_JSON))
    assert agent.recommend("build a todo app") == ArchitectureRecommendation(**VALID)


def test_listener_exception_propagates_unwrapped() -> None:
    def broken_listener(interaction: LLMInteraction) -> None:
        raise ValueError("listener down")

    agent = ArchitectureAgent(fake_llm(VALID_JSON))
    with pytest.raises(ValueError, match="listener down"):
        agent.recommend("build a todo app", on_llm_call=broken_listener)


def test_interaction_is_frozen(
    recorder: tuple[LLMCallListener, list[LLMInteraction]],
) -> None:
    listener, interactions = recorder
    agent = ArchitectureAgent(fake_llm(VALID_JSON))
    agent.recommend("build a todo app", on_llm_call=listener)
    with pytest.raises(dataclasses.FrozenInstanceError):
        interactions[0].model = "changed"


# Package exports and import boundary


def test_agent_error_is_exported_from_package() -> None:
    assert "AgentError" in agents_package.__all__
    assert agents_package.AgentError is architecture_module.AgentError


AGENT_MODULE_PATHS = sorted(Path(agents_package.__file__).parent.glob("*.py"))
ALLOWED_THIRD_PARTY = {"pydantic", "langchain_core"}


def _imported_modules(tree: ast.AST, module_name: str) -> list[str]:
    """Absolute names of every module imported by ``tree``, relative imports resolved."""
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                assert node.module is not None
                names.append(node.module)
                continue
            package_parts = module_name.split(".")[: -node.level]
            if node.module is not None:
                package_parts.append(node.module)
            names.append(".".join(package_parts))
    return names


def test_agent_modules_are_discovered() -> None:
    assert "architecture.py" in {path.name for path in AGENT_MODULE_PATHS}


@pytest.mark.parametrize("path", AGENT_MODULE_PATHS, ids=lambda path: path.name)
def test_agent_module_imports_are_allowed(path: Path) -> None:
    module_name = f"software_factory.agents.{path.stem}"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for module in _imported_modules(tree, module_name):
        top_level = module.split(".")[0]
        is_intra_package = module == "software_factory.agents" or module.startswith(
            "software_factory.agents."
        )
        assert (
            top_level in sys.stdlib_module_names
            or top_level in ALLOWED_THIRD_PARTY
            or is_intra_package
        ), module
        assert not module.startswith("luml"), module
        assert not module.startswith("software_factory.observability"), module


def test_importing_agents_does_not_load_luml_or_observability() -> None:
    code = (
        "import sys; import software_factory.agents; "
        "print([m for m in sys.modules "
        "if m.startswith(('luml', 'software_factory.observability'))])"
    )
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"
