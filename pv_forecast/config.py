"""Global configuration: feature schema, model defaults, physical parameters and palette."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_PUBLIC_DIR = REPO_ROOT / "data" / "public"
DEFAULT_PUBLIC_CSV = (
    DATA_PUBLIC_DIR / "open_meteo_beijing_2022_2024.csv"
)  # ERA5 realized weather (target driver)
DEFAULT_ERA5_CSV = DEFAULT_PUBLIC_CSV
DEFAULT_NWP_CSV = (
    DATA_PUBLIC_DIR / "open_meteo_jma_gsm_day1_beijing_2022_2024.csv"
)  # JMA GSM 24h-ahead NWP features

# Feature modes: strict separation between day-ahead forecast inputs and post-hoc observed irradiance.
FEATURE_MODE_NWP = "nwp_day_ahead"
FEATURE_MODE_POSTHOC = "irradiance_posthoc"
FEATURE_MODE_LABELS: dict[str, str] = {
    FEATURE_MODE_NWP: "日前 NWP 预测（推荐：只用提前24h预报气象+天文几何，零未来泄漏）",
    FEATURE_MODE_POSTHOC: "当期辐照已知（教学对照：额外加入当期再分析辐照，用于量化泄漏导致的虚高）",
}

# Day-ahead mode features: NWP forecast weather (available 24 h ahead) + pure astronomical geometry/time.
FC_FEATURES: list[str] = [
    "fc_cloudcover",
    "fc_temp_air",
    "fc_rh",
    "fc_wind_ms",
    "sin_elev",
    "cos_inc_pos",
    "hour_sin",
    "hour_cos",
    "doy_sin",
    "doy_cos",
]

# Extra observed/reanalysis irradiance features ONLY allowed in post-hoc teaching mode.
POSTHOC_EXTRA_FEATURES: list[str] = ["obs_ghi", "obs_dni", "obs_dhi", "poa_obs"]

FEATURE_COLUMNS_NWP = FC_FEATURES
FEATURE_COLUMNS_POSTHOC = FC_FEATURES + POSTHOC_EXTRA_FEATURES
# Backward-compatible alias: default feature set is the honest day-ahead set.
FEATURE_COLUMNS = FEATURE_COLUMNS_NWP

FEATURE_LABELS_CN_NWP: dict[str, str] = {
    "fc_cloudcover": "预报云量（提前24h）",
    "fc_temp_air": "预报气温（提前24h）",
    "fc_rh": "预报相对湿度（提前24h）",
    "fc_wind_ms": "预报风速（提前24h）",
    "sin_elev": "太阳高度正弦（天文）",
    "cos_inc_pos": "斜面入射余弦（天文）",
    "hour_sin": "日内正弦编码",
    "hour_cos": "日内余弦编码",
    "doy_sin": "年内正弦编码",
    "doy_cos": "年内余弦编码",
    "obs_ghi": "当期再分析 GHI（后验泄漏项）",
    "obs_dni": "当期再分析 DNI（后验泄漏项）",
    "obs_dhi": "当期再分析 DHI（后验泄漏项）",
    "poa_obs": "当期再分析 POA（后验泄漏项）",
}

MODEL_ORDER: list[str] = ["persistence", "ridge", "random_forest", "hgb"]
ML_MODEL_KEYS: list[str] = ["ridge", "random_forest", "hgb"]

MODEL_LABELS: dict[str, str] = {
    "persistence": "持续法（昨日同刻）",
    "ridge": "线性回归（Ridge）",
    "random_forest": "随机森林",
    "hgb": "梯度提升（HGB）",
}

SEASON_ORDER: list[str] = ["春季", "夏季", "秋季", "冬季"]
WEATHER_ORDER: list[str] = ["晴天（云量<30%）", "多云（30%≤云量<70%）", "阴天（云量≥70%）"]
CLEAR_COVER_MAX_PCT = 30.0
OVERCAST_COVER_MIN_PCT = 70.0

PALETTE: dict[str, str] = {
    "truth": "#D32F2F",
    "persistence": "#78909C",
    "ridge": "#7E57C2",
    "random_forest": "#43A047",
    "hgb": "#1E88E5",
    "accent": "#1E88E5",
    "warning": "#FB8C00",
    "night_bg": "#ECEFF1",
}


def feature_columns_for_mode(feature_mode: str) -> list[str]:
    """Return exact input feature list for the chosen mode; raise on unknown mode."""
    if feature_mode == FEATURE_MODE_NWP:
        return list(FEATURE_COLUMNS_NWP)
    if feature_mode == FEATURE_MODE_POSTHOC:
        return list(FEATURE_COLUMNS_POSTHOC)
    raise ValueError(f"未知特征模式 feature_mode={feature_mode!r}")


@dataclass(frozen=True)
class PhysicsParams:
    """Physical reference PV plant parameters (reference power is synthetic physics, not SCADA).

    Attributes:
        capacity_kwp: DC nameplate capacity in kWp (AC rated cap = capacity_kwp * inverter_ac_ratio).
        latitude: Site latitude in decimal degrees (north positive).
        longitude: Site longitude in decimal degrees (east positive).
        tilt_deg: Fixed south-facing panel tilt angle in degrees from horizontal.
        albedo: Ground albedo (reflectance) for reflected irradiance term.
        noct_c: Nominal operating cell temperature at 800 W/m2, 20 °C ambient in °C.
        gamma_per_c: Power temperature coefficient per °C (negative for crystalline silicon).
        sys_loss_frac: Combined system loss fraction including inverter/wiring/soiling/mismatch (PR = 1 - loss).
        inverter_ac_ratio: Maximum AC output cap as multiple of DC nameplate kWp.
        night_irradiance_cutoff_wm2: POA irradiance cutoff below which reference power is 0.
        enable_operational_perturbation: If True, multiply deterministic clean physics by fixed-seed
            cloud-transient and random-derating factors (all formulas and seed public in README).
        perturbation_seed: Fixed RNG seed for reproducible cloud transients and derating events.
        cloud_transient_base_sigma: Peak broken-cloud relative perturbation std at cloud cover 50%.
        ar1_phi: Lag-1 autoregressive coefficient for stationary standard-normal cloud transient z_t.
        derate_prob_daylight: Probability of partial derating in daytime reference hours.
        derate_factor_min / derate_factor_max: Uniform derating multiplier bounds during derate events.
    """

    capacity_kwp: float = 100.0
    latitude: float = 39.90
    longitude: float = 116.40
    tilt_deg: float = 40.0
    albedo: float = 0.2
    noct_c: float = 45.0
    gamma_per_c: float = -0.004
    sys_loss_frac: float = 0.14
    inverter_ac_ratio: float = 1.0
    night_irradiance_cutoff_wm2: float = 5.0
    enable_operational_perturbation: bool = True
    perturbation_seed: int = 2024
    cloud_transient_base_sigma: float = 0.12
    ar1_phi: float = 0.90
    derate_prob_daylight: float = 0.01
    derate_factor_min: float = 0.45
    derate_factor_max: float = 0.85

    def __post_init__(self) -> None:
        if self.capacity_kwp <= 0:
            raise ValueError("装机容量 capacity_kwp 必须大于 0。")
        if not -90 <= self.latitude <= 90 or not -180 <= self.longitude <= 180:
            raise ValueError("经纬度超出合法范围。")
        if not 0 <= self.tilt_deg <= 90:
            raise ValueError("倾角 tilt_deg 须在 [0, 90] 度之间。")
        if not 0 <= self.albedo <= 1:
            raise ValueError("地表反照率 albedo 须在 [0, 1] 之间。")
        if not 0 <= self.sys_loss_frac <= 0.9:
            raise ValueError("综合系统损失率须在 [0, 0.9] 之间。")
        if self.inverter_ac_ratio <= 0:
            raise ValueError("逆变器交流容配比须大于 0。")
        if self.night_irradiance_cutoff_wm2 < 0:
            raise ValueError("夜间辐照截止阈值不能为负。")
        if self.cloud_transient_base_sigma < 0:
            raise ValueError("云瞬变波动强度不能为负。")
        if not -0.99 <= self.ar1_phi <= 0.99:
            raise ValueError("AR(1) 自相关系数须在 [-0.99, 0.99] 内。")
        if not 0.0 <= self.derate_prob_daylight <= 0.5:
            raise ValueError("白天降额事件概率须在 [0, 0.5] 内。")
        if not 0.0 < self.derate_factor_min <= self.derate_factor_max <= 1.0:
            raise ValueError("降额因子区间须满足 0 < min ≤ max ≤ 1。")

    @property
    def ac_capacity_kw(self) -> float:
        """AC rated cap in kW used for physical post-processing and nMAE/nRMSE normalization."""
        return self.capacity_kwp * self.inverter_ac_ratio


@dataclass(frozen=True)
class ModelParams:
    """Hyperparameters and reproducibility controls for ML baselines and ensemble models.

    Default n_jobs=1 ensures bit-identical sequential reduction in RandomForest across runs.
    All random_state values are fixed so identical data and scikit-learn version give identical results.
    """

    random_seed: int = 42
    ridge_alpha: float = 1.0
    rf_n_estimators: int = 100
    rf_max_depth: int = 16
    rf_min_samples_leaf: int = 2
    hgb_max_iter: int = 200
    hgb_learning_rate: float = 0.06
    hgb_max_leaf_nodes: int = 31
    n_jobs: int = 1
    perm_sample_size: int = 1500
    perm_repeats: int = 4

    def __post_init__(self) -> None:
        if self.ridge_alpha < 0:
            raise ValueError("Ridge 正则化系数 alpha 不能为负。")
        if self.rf_n_estimators < 1 or self.rf_max_depth < 1 or self.rf_min_samples_leaf < 1:
            raise ValueError("随机森林树数量、深度与叶节点最小样本数须为正整数。")
        if self.hgb_max_iter < 1 or self.hgb_learning_rate <= 0 or self.hgb_max_leaf_nodes < 2:
            raise ValueError("HGB 迭代次数、学习率与叶节点数不合法。")
        if self.perm_sample_size < 20 or self.perm_repeats < 1:
            raise ValueError("置换重要性抽样样本数须 ≥20、重复次数须 ≥1。")


# Optional technology scenario reference only (does NOT change PhysicsParams default gamma_per_c = -0.004 /°C).
# TOPCon empirical range from public reviews: -0.28 to -0.30 %/°C (common reference -0.29 %/°C).
TOPCON_GAMMA_SCENARIO_PER_C: float = -0.0029


def gamma_scenario_per_c(scenario: str = "default") -> float:
    """Return power temperature coefficient (per °C) for an explicitly selected scenario.

    ``"default"`` returns ``PhysicsParams().gamma_per_c`` (unchanged model baseline -0.004);
    ``"topcon"`` returns the optional TOPCon empirical reference -0.0029. Never overrides baseline silently.
    """
    if scenario == "default":
        return float(PhysicsParams().gamma_per_c)
    if scenario == "topcon":
        return TOPCON_GAMMA_SCENARIO_PER_C
    raise ValueError(f"未知温度系数情景: {scenario!r}（仅支持 'default' / 'topcon'）")
