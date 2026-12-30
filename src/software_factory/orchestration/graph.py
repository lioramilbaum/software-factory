"""The workflow graph: the only module where agents and observability meet."""

from dataclasses import dataclass
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime

from software_factory.agents import ArchitectureAgent, ArchitectureRecommendation, LLMInteraction
from software_factory.observability import ObservabilityProvider, RunContext

ARCHITECTURE_NODE = "architecture_agent"


class WorkflowState(TypedDict, total=False):
    requirement: str
    recommendation: ArchitectureRecommendation


@dataclass(frozen=True)
class WorkflowContext:
    agent: ArchitectureAgent
    provider: ObservabilityProvider
    run: RunContext


def _architecture_node(state: WorkflowState, runtime: Runtime[WorkflowContext]) -> WorkflowState:
    context = runtime.context
    with context.provider.track_node(context.run, ARCHITECTURE_NODE) as node:

        def record_llm_call(interaction: LLMInteraction) -> None:
            context.provider.record_llm_call(
                context.run,
                node=node,
                model=interaction.model,
                messages=interaction.messages,
                response=interaction.response_text,
                usage=interaction.usage,
                started_at=interaction.started_at,
                ended_at=interaction.ended_at,
                error=interaction.error,
            )

        recommendation = context.agent.recommend(state["requirement"], on_llm_call=record_llm_call)
    return {"recommendation": recommendation}


def build_graph() -> CompiledStateGraph[WorkflowState, WorkflowContext]:
    builder = StateGraph(WorkflowState, context_schema=WorkflowContext)
    builder.add_node(ARCHITECTURE_NODE, _architecture_node)
    builder.add_edge(START, ARCHITECTURE_NODE)
    builder.add_edge(ARCHITECTURE_NODE, END)
    return builder.compile()
