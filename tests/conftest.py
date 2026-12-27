"""Shared pytest fixtures for core and UI tests."""

from __future__ import annotations

import pytest

from pv_forecast.config import ModelParams, PhysicsParams
from pv_forecast.data import (
    load_nwp_forecast,
    load_public_weather,
    prepare_forecast_dataset,
    split_time_series,
)


@pytest.fixture(scope="session")
def phys() -> PhysicsParams:
    """Default physical parameters for reference benchmark."""
    return PhysicsParams()


@pytest.fixture(scope="session")
def weather_meta(phys) -> tuple:
    """Load bundled Open-Meteo ERA5 realized weather snapshot once with SHA-256 verification."""
    return load_public_weather(verify_hash=True)


@pytest.fixture(scope="session")
def weather_df(weather_meta):
    return weather_meta[0]


@pytest.fixture(scope="session")
def meta_dict(weather_meta) -> dict:
    return weather_meta[1]


@pytest.fixture(scope="session")
def nwp_meta() -> tuple:
    """Load bundled Open-Meteo JMA GSM 24h-ahead NWP forecast snapshot once."""
    return load_nwp_forecast(verify_hash=True)


@pytest.fixture(scope="session")
def nwp_df(nwp_meta):
    return nwp_meta[0]


@pytest.fixture(scope="session")
def nwp_meta_dict(nwp_meta) -> dict:
    return nwp_meta[1]


@pytest.fixture(scope="session")
def dataset(nwp_df, weather_df, phys):
    """Full day-ahead dual-source 2022–2024 dataset (NWP inputs + ERA5-driven reference target)."""
    return prepare_forecast_dataset(nwp_df, phys, obs_weather=weather_df)


@pytest.fixture(scope="session")
def masks(dataset):
    return split_time_series(dataset, train_ratio=0.8)


@pytest.fixture(scope="session")
def fast_model_params() -> ModelParams:
    """Small deterministic model config for fast unit tests (benchmark defaults tested separately)."""
    return ModelParams(
        rf_n_estimators=20, rf_max_depth=10, hgb_max_iter=50, perm_sample_size=300, perm_repeats=2
    )


@pytest.fixture(scope="session")
def default_result(dataset, phys):
    """Default-parameter Mode A benchmark result computed once per pytest session."""
    from pv_forecast.models import run_benchmark

    return run_benchmark(dataset, phys, ModelParams())
