"""pv_forecast: 光伏功率预测核心包（公开再分析气象 + 透明物理参考功率基准）。"""

from pv_forecast.config import ModelParams, PhysicsParams
from pv_forecast.data import (
    load_nwp_forecast,
    load_public_weather,
    prepare_forecast_dataset,
    split_time_series,
)
from pv_forecast.models import run_benchmark

__all__ = [
    "ModelParams",
    "PhysicsParams",
    "load_nwp_forecast",
    "load_public_weather",
    "prepare_forecast_dataset",
    "run_benchmark",
    "split_time_series",
]

__version__ = "0.1.0"
