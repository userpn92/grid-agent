import pytest

from grid_agent.evaldata import write_datasets


@pytest.fixture(scope="session")
def datasets(tmp_path_factory):
    return write_datasets(tmp_path_factory.mktemp("datasets"))
