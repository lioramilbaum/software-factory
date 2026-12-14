"""Agent definitions for the software factory.

This package is vendor-neutral: it must not depend on a specific LLM provider SDK.
Providers are injected from the outside.
"""

from software_factory.agents.architecture import (
    AgentError,
    ArchitectureAgent,
    ArchitectureRecommendation,
    LLMCallListener,
    LLMInteraction,
)

__all__ = [
    "AgentError",
    "ArchitectureAgent",
    "ArchitectureRecommendation",
    "LLMCallListener",
    "LLMInteraction",
]
