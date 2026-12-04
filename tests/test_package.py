import importlib
from importlib.metadata import version

import pytest

import software_factory

SUBPACKAGES = ["agents", "orchestration", "observability", "intent", "evaluation"]


def test_version_matches_installed_metadata() -> None:
    assert software_factory.__version__ == version("software-factory")


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackages_importable(name: str) -> None:
    module = importlib.import_module(f"software_factory.{name}")
    assert module.__doc__
