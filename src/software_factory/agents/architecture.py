"""Architecture agent: turns a requirement into an architecture recommendation.

The chat model is injected as a ``BaseChatModel``. This module never constructs one and
never imports a tracing backend. Each LLM call is reported through an optional listener,
which the caller wires to whatever recording backend it uses.
"""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import ClassVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field, ValidationError


class ArchitectureRecommendation(BaseModel):
    summary: str
    components: list[str]
    rationale: str
    risks: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class LLMInteraction:
    """One LLM call made by an agent, shaped for ``ObservabilityProvider.record_llm_call``."""

    model: str | None
    messages: list[dict[str, str]]
    response_text: str | None
    usage: dict[str, int] | None
    started_at: datetime
    ended_at: datetime
    error: str | None


class AgentError(Exception):
    """A handled, expected agent failure. The underlying exception is kept as ``__cause__``."""


LLMCallListener = Callable[[LLMInteraction], None]

SYSTEM_PROMPT = (
    "You are a software architect. Reply with only a JSON object that matches this JSON "
    "schema. Do not write prose. Do not use Markdown.\n"
    f"{json.dumps(ArchitectureRecommendation.model_json_schema(), indent=2)}"
)

_CODE_FENCE = re.compile(r"^\s*```[A-Za-z0-9_-]*\s*(.*?)\s*```\s*$", re.DOTALL)


def _strip_code_fences(text: str) -> str:
    match = _CODE_FENCE.match(text)
    if match is None:
        return text.strip()
    return match.group(1)


def _usage(response: AIMessage) -> dict[str, int] | None:
    if response.usage_metadata is None:
        return None
    return {key: value for key, value in response.usage_metadata.items() if isinstance(value, int)}


def _model_name(response: AIMessage | None, llm: BaseChatModel) -> str | None:
    candidates: list[object] = []
    if response is not None:
        candidates.append(response.response_metadata.get("model_name"))
        candidates.append(response.response_metadata.get("model"))
    candidates.append(getattr(llm, "model", None))
    candidates.append(getattr(llm, "model_name", None))
    for candidate in candidates:
        if isinstance(candidate, str) and candidate:
            return candidate
    return None


class ArchitectureAgent:
    """Recommends an architecture for a requirement using an injected chat model."""

    agent_id: ClassVar[str] = "architecture"

    def __init__(self, llm: BaseChatModel) -> None:
        self._llm = llm

    def recommend(
        self,
        requirement: str,
        *,
        on_llm_call: LLMCallListener | None = None,
    ) -> ArchitectureRecommendation:
        if not requirement.strip():
            raise AgentError("requirement must not be empty")

        lc_messages: list[BaseMessage] = [SystemMessage(SYSTEM_PROMPT), HumanMessage(requirement)]
        sent: list[dict[str, str]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": requirement},
        ]

        started_at = datetime.now(UTC)
        try:
            response = self._llm.invoke(lc_messages)
        except Exception as exc:
            ended_at = datetime.now(UTC)
            if on_llm_call is not None:
                on_llm_call(
                    LLMInteraction(
                        model=_model_name(None, self._llm),
                        messages=sent,
                        response_text=None,
                        usage=None,
                        started_at=started_at,
                        ended_at=ended_at,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )
            raise AgentError("LLM call failed") from exc

        ended_at = datetime.now(UTC)
        if on_llm_call is not None:
            on_llm_call(
                LLMInteraction(
                    model=_model_name(response, self._llm),
                    messages=sent,
                    response_text=response.text,
                    usage=_usage(response),
                    started_at=started_at,
                    ended_at=ended_at,
                    error=None,
                )
            )

        try:
            return ArchitectureRecommendation.model_validate_json(_strip_code_fences(response.text))
        except ValidationError as exc:
            raise AgentError("invalid recommendation") from exc
