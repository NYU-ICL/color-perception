"""Shared fixtures: the released result tables and models (``results/``)."""

from pathlib import Path

import pytest

from colorperception.model import PerceptualModel
from colorperception.study_data import read_jod_table

RESULTS = Path(__file__).resolve().parents[1] / "results"


@pytest.fixture(scope="session")
def direct_view():
    return read_jod_table(RESULTS / "jod/direct_view.csv")


@pytest.fixture(scope="session")
def ost_ar_quality():
    return read_jod_table(RESULTS / "jod/ost_ar_quality.csv")


@pytest.fixture(scope="session")
def ost_ar_enhancement():
    return read_jod_table(RESULTS / "jod/ost_ar_enhancement.csv")


@pytest.fixture(scope="session")
def released_models():
    return {form: PerceptualModel.load(RESULTS / f"models/{form}.json") for form in ("power", "log", "rational")}
