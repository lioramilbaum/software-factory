import pytest


@pytest.fixture(autouse=True)
def no_langsmith_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep LangSmith tracing off, so a developer's environment can't make tests use the network.

    This applies to every test, not only the graph tests: langsmith caches the first value it
    reads for the rest of the process.
    """
    for name in (
        "LANGSMITH_TRACING",
        "LANGSMITH_TRACING_V2",
        "LANGCHAIN_TRACING",
        "LANGCHAIN_TRACING_V2",
        "LANGSMITH_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
