"""Workflow orchestration for the software factory.

This package is vendor-neutral: it must not depend on a specific LLM provider SDK.
Providers are injected from the outside.
"""

from software_factory.orchestration.graph import build_graph

__all__ = ["build_graph"]
