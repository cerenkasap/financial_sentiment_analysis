import pytest

from finsent.data import clean, load_raw
from finsent.predictor import Predictor
from finsent.train import run


@pytest.fixture(scope="session")
def raw():
    return load_raw()


@pytest.fixture(scope="session")
def cleaned(raw):
    return clean(raw)


@pytest.fixture(scope="session")
def model_path(tmp_path_factory):
    folder = tmp_path_factory.mktemp("artifacts")
    run(folder)
    return folder / "model.joblib"


@pytest.fixture(scope="session")
def predictor(model_path):
    return Predictor.load(model_path)
