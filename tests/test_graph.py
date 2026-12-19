import ast
import importlib.util
import sys
from pathlib import Path

import pytest

import software_factory.observability as observability_package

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
