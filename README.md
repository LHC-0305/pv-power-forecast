# 光伏功率预测平台（pv-power-forecast）

<!-- TECH_OVERVIEW_CARD_START -->
> **项目技术概览**：光伏功率点预测 + 分位数/保形预测区间校准 + 滚动回测与高分位触发的爬坡预警。
> 纯软件决策工具，核心计算与 Streamlit 界面严格分离；气象来自公开气象数据，负荷/电价/功率目标为标注的演示设定（非现场实测或真实出清），README 数字与 `docs/` JSON 快照和代码输出同源。

[![CI](https://github.com/LHC-0305/pv-power-forecast/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/LHC-0305/pv-power-forecast/actions/workflows/ci.yml)

![Streamlit 中文交互界面实截（内置演示数据）](docs/images/ui_home_real.png)
<!-- TECH_OVERVIEW_CARD_END -->

> 一句话概述：基于**公开数值天气预报（NWP 提前 24h 预报云量/气温/湿度/风速）+ 天文几何特征**，用持续法、Ridge 线性回归对比随机森林与梯度提升（HGB）做**日前光伏功率预测**，在 **2024 全年 8,784 小时独立测试集**上取得随机森林 **MAE 2.25 kW、RMSE 5.12 kW、R² 0.9392、nRMSE 5.12%**，MAE 相对持续法基线降低 **47.34%**（WMO 技巧评分口径），并内置**防数据泄漏验证**与**教学级数据泄漏消融对照**。

**真实性与开源边界声明（先看这 3 句）**
1. **气象是真实公开数据**：模型输入来自 Open-Meteo 归档的 **JMA GSM（日本气象厅全球谱模式）提前 24 小时预报值**（`Previous Runs API` 的 `_previous_day1` 字段，2022–2024 共 26,304 小时零缺失）；驱动参考功率目标的气象来自 Open-Meteo 归档的 **ERA5 实际再分析气象**。均遵循 **CC BY 4.0**，统一署名 `Weather data by Open-Meteo.com`。
2. **默认目标功率是“物理模型参考功率（演示目标）”，属于非实测 SCADA 数据，不是真实电站实测功率**：功率由公开的光伏温度修正物理模型 + 公开固定种子的云瞬变/降额扰动生成（公式、参数、随机种子在本 README 100% 公开，可关闭扰动做纯物理手算）。**上传含 `power_kw` 的自有电站功率 CSV 时，平台自动改用你的真实功率列作为预测目标。**
3. **README 所有指标均由代码实跑生成、测试锁定**：`scripts/export_readme_figures.py` 一键复算并写入 `docs/benchmark_results.json`（含 `environment` 生成机编译器与依赖版本溯源字段），`--check` 会**现场重跑默认模式 A 模型**并与快照在显式跨编译器容差内对账，单元测试核对 README 表格字符串、PNG 引用以及界面 KPI 与当前机器实时模型输出严格一致，杜绝口径漂移。快照基准生成环境为 **Windows + Python 3.11.9 + scikit-learn 1.9.1（MSVC 轮子）**；跨平台编译器浮点微差说明见第 5 节。

---

## 1. 为什么不做“R²=0.994 的假预测”：输入口径与数据泄漏消融

很多初学者光伏预测项目直接把**当小时实际辐照 GHI/DNI/DHI** 当输入特征去预测同一小时的功率，得到 R²≈0.99，但这等价于“知道今天的实际日照再预测今天的发电”，**不是日前预测**。本平台默认严格使用预测时刻可获得的输入，并专门内置一个教学对照开关让你直观看到差距：

- **模式 A（默认，日前 NWP 预测，零未来泄漏）**：输入只用 ① **提前 24h NWP 预报**的云量、气温、相对湿度、风速（4 个字段，前缀 `fc_`）+ ② **纯天文几何/时间编码**（太阳高度正弦、正南 40° 斜面入射角余弦、日内/年内正余弦编码，共 6 个，提前一年可精确算出）= **10 个特征**。夜间判据为“真太阳高度角 ≤ 0°”（纯天文量，不偷看实际辐照）。
- **模式 B（教学对照，界面侧边栏一键切换）**：在模式 A 基础上**额外加入当期 ERA5 再分析辐照** `GHI / DNI / DHI / POA`（14 个特征），演示如果拿当期实际辐照当输入会发生什么。

**测试时如果把测试集 ERA5 实际辐照全部改写成随机数会怎样？** 平台单元测试做了这件事并断言：**模式 A 的特征矩阵与夜间掩码逐位不变，而目标功率改变**——从代码层面证明模式 A 零未来辐照泄漏。

### 2024 独立测试集消融对照（同一批模型、同一超参数，唯一变量是“是否额外输入当期实际辐照”）

模式 A（默认日前预测输入）：

| 模型 | MAE 原始（kW） | MAE 后处理（kW） | RMSE 后处理（kW） | R² 后处理 | nRMSE 后处理 | MAE 技巧评分（vs 持续法） |
|---|---|---|---|---|---|---|
| 持续法（昨日同刻） | 4.28 | 4.28 | 10.10 | 0.7634 | 10.10% | +0.00% |
| 线性回归（Ridge） | 5.17 | 3.64 | 6.96 | 0.8876 | 6.96% | +14.95% |
| 随机森林 | 2.25 | 2.25 | 5.12 | 0.9392 | 5.12% | +47.34% |
| 梯度提升（HGB） | 2.46 | 2.40 | 5.42 | 0.9318 | 5.42% | +43.85% |

模式 B（教学对照：额外加入当期 ERA5 实际辐照）：

| 模型 | MAE 原始（kW） | MAE 后处理（kW） | RMSE 后处理（kW） | R² 后处理 | nRMSE 后处理 | MAE 技巧评分（vs 持续法） |
|---|---|---|---|---|---|---|
| 持续法（昨日同刻） | 4.28 | 4.28 | 10.10 | 0.7634 | 10.10% | +0.00% |
| 线性回归（Ridge） | 0.71 | 0.57 | 1.59 | 0.9941 | 1.59% | +86.76% |
| 随机森林 | 0.54 | 0.54 | 1.62 | 0.9939 | 1.62% | +87.29% |
| 梯度提升（HGB） | 0.57 | 0.56 | 1.64 | 0.9937 | 1.64% | +86.81% |

> **结论（技术解读）**：模式 B 的 R² 高达 0.994 不是因为模型神，而是因为输入里给了当期实际辐照（后验拟合）；真正考验电力交易与调度价值的是模式 A（提前 24h 做预测），在模式 A 下非线性树模型依然把 MAE 从持续法的 4.28 kW 降到 2.25 kW。

---

## 2. 结果图（全部中文标注，实跑导出）

### 2.1 典型日与任意日期预测回放
选取规则完全确定性、不人为挑“预测最好看”的日期：在测试集白天**实际云量** ≤20% 的日子中选平均参考功率最高的**晴天代表日 2024-02-29**，在白天实际云量 ≥70% 的日子中选云量最高的**阴天代表日 2024-11-13**。灰底为太阳高度角 ≤0° 的夜间时段（夜间强制零功率）。

![典型晴天与阴天预测曲线](docs/images/01_typical_days_forecast.png)

阴天代表日能直观看到业务痛点：持续法与 Ridge 还按“昨天多云”预测出 30–60 kW 的功率，而实际阴天出力只有约 5 kW；树模型通过读取**提前 24h 预报云量（79%）**把出力压到 20–30 kW，显著贴近目标功率。

### 2.2 模型精度与物理后处理对比
线性回归（Ridge）的**原始输出 MAE 为 5.17 kW，反而比持续法（4.28 kW）差**——原因是夜间线性外推出负功率且云量—功率非线性关系被拉成直线。加上“夜间置零 + 非负截断 + 交流容量上限”物理后处理后，Ridge 的 MAE 下降了 **29.66%** 至 3.64 kW；而树模型原本就几乎不越界，后处理前后基本不变（随机森林 2.25 kW）。

![模型精度与物理后处理对比](docs/images/02_metrics_comparison.png)

### 2.3 特征重要性（置换重要性）
对测试集固定种子抽样（1,500 小时 × 4 次打乱），度量特征被打乱后模型**原始预测 MAE 增加量（kW）**。Top 5 如下：

| 排名 | 特征（中文名） | Ridge 重要度 | 随机森林重要度 | HGB 重要度 |
|---|---|---|---|---|
| 1 | 斜面入射余弦（天文） | 16.56 | 13.60 | 13.11 |
| 2 | 太阳高度正弦（天文） | 4.08 | 3.16 | 3.43 |
| 3 | 日内余弦编码 | 4.79 | 0.00 | 0.02 |
| 4 | 预报云量（提前24h） | 0.76 | 1.85 | 1.80 |
| 5 | 预报气温（提前24h） | 2.16 | 0.11 | 0.29 |

![特征置换重要性](docs/images/03_feature_importance.png)

**为什么树模型碾压 Ridge？** 看前两名（斜面入射余弦、太阳高度正弦）就明白：光伏出力首先受**天文几何包络**支配，其次受云量沿包络的非线性衰减支配。树模型用分裂天然建模“几何包络 × 云量档位”的非线性交互（所以它对纯时间编码 `日内余弦` 依赖极低）；而 Ridge 没有交互项，只能靠时间/温度特征间接猜包络，所以 `日内余弦` 重要度高达 4.79，云量的调节作用反而被淹没。

### 2.4 误差归因（天气与季节）
白天不同天气类型 MAE（kW，按**提前 24h 预报云量**分组，仅白天太阳高度角 >0° 时段）：

| 天气类型（按预报云量） | 持续法 | Ridge | 随机森林 | HGB |
|---|---|---|---|---|
| 晴天（云量<30%） | 6.95 | 6.21 | 2.71 | 3.00 |
| 多云（30%≤云量<70%） | 9.60 | 7.16 | 6.07 | 6.17 |
| 阴天（云量≥70%） | 11.32 | 10.02 | 7.13 | 7.69 |

四季 MAE（kW，含夜间全部小时）：

| 季节 | 持续法 | Ridge | 随机森林 | HGB |
|---|---|---|---|---|
| 春季 | 4.29 | 3.51 | 2.28 | 2.31 |
| 夏季 | 4.56 | 3.20 | 2.57 | 2.74 |
| 秋季 | 4.52 | 3.86 | 2.48 | 2.78 |
| 冬季 | 3.74 | 3.99 | 1.67 | 1.78 |

![误差归因分析](docs/images/04_error_analysis.png)

**物理规律验证**：随机森林的白天 MAE 随云量增加单调上升（晴天 2.71 → 多云 6.07 → 阴天 7.13 kW），符合“天气越阴沉多变越难预测”的常识（如果反过来阴天误差更小，往往是输入泄漏或样本挑选失真）。持续法在阴天白天 MAE 高达 11.32 kW，而读取预报云量的随机森林只有 7.13 kW——**这就是 NWP 数值预报对新能源并网的核心价值**。夏季 MAE 高于冬季则与北京夏季强对流碎云天气频发、日照峰值更高有关。

---

## 3. 方法、公式与数字口径（可手算对账）

### 3.1 时间序列切分与防泄漏
- 数据集范围：`2022-01-01 00:00` 至 `2024-12-31 23:00`（Asia/Shanghai，含 2024 闰年 2 月 29 日），共 **26,304 小时**。
- 默认切分：**训练 14,016 小时、验证 3,504 小时、测试 8,784 小时**。
  - 历史池 = `2022-01-01` ~ `2023-12-31`（17,520 h），按时间先后前 80% 作训练集（14,016 h），后 20% 作验证集（3,504 h）；
  - **独立测试集 = 2024 全年**（8,784 h），完全不参与 `StandardScaler` 拟合与模型参数训练。
- 严格满足 `max(t_train) < min(t_val) < max(t_val) < min(t_test)`，代码内断言并通过单元测试。

### 3.2 倾斜面辐照（POA）与参考物理模型
对固定倾角 $\beta$、正南方位支架，区间中点时刻太阳赤纬 $\delta$ 与时角 $\omega$ 下：

$$\cos\theta_i = \sin\delta\sin(\varphi-\beta) + \cos\delta\cos(\varphi-\beta)\cos\omega$$
$$I_{\text{POA}} = DNI \cdot \max(0,\cos\theta_i) + DHI \cdot \frac{1+\cos\beta}{2} + GHI \cdot \rho_g \cdot \frac{1-\cos\beta}{2} \quad (\alpha_{\text{太阳}} > 0^\circ,\ \text{否则为 0})$$

温度修正与参考交流功率（PVWatts 简化思想 + NOCT 电池温度模型，参数默认 $\rho_g=0.2$、$NOCT=45^\circ\text{C}$、$\gamma=-0.004/^\circ\text{C}$、综合系统损失率 $L_{\text{sys}}=14\%$ 已含逆变器/线损/灰尘，交流额定容量 $P_{ac,\text{rated}} = P_{dc} \times \text{容配比} = 100\text{ kW}$）：

$$T_{\text{cell}} = T_{\text{air}} + \frac{NOCT - 20}{800} \cdot I_{\text{POA}}$$
$$P_{\text{clean}} = \min\Big(P_{ac,\text{rated}},\ P_{dc} \cdot \frac{I_{\text{POA}}}{1000} \cdot \max(0,\,1+\gamma(T_{\text{cell}}-25)) \cdot (1-L_{\text{sys}})\Big) \cdot \mathbb{1}[I_{\text{POA}} > 5\ \text{W/m}^2]$$

**示例手算**（$P_{dc}=100$ kWp，$I_{\text{POA}}=800$ W/m²，$T_{\text{air}}=20^\circ\text{C}$）：
$T_{\text{cell}} = 20 + \frac{25}{800}\times 800 = 45^\circ\text{C}$，温度系数 $1 - 0.004\times(45-25) = 0.92$，
故 $P_{\text{clean}} = 100 \times 0.8 \times 0.92 \times 0.86 = 63.296$ kW（单元测试精确断言该值）。

**演示目标上的固定种子扰动**（`enable_operational_perturbation=True` 默认开启，关闭即回到纯物理 $P_{\text{clean}}$）：
- 碎云瞬变因子：$m_t = \max(0.1, 1 + \sigma \cdot s(C_t) \cdot z_t)$，其中 $\sigma=0.12$，云量形状 $s(C) = C(100-C)/2500 \in [0,1]$（云量 50% 波动最大，全晴/全阴趋于 0），$z_t$ 为相关系数 $\phi=0.90$ 的平稳 AR(1) 标准正态序列（随机种子 `2024`）。
- 随机降额因子：白天小时以概率 $p=0.01$ 乘以 $d_t \sim \mathrm{Uniform}(0.45, 0.85)$，其余为 1。
- 参考功率 $P_{\text{ref},t} = \mathrm{clip}(P_{\text{clean},t} \cdot m_t \cdot d_t,\ 0,\ P_{ac,\text{rated}})$。因 $I_{\text{POA}}=0$ 时 $P_{\text{clean}}=0$，夜间参考功率严格为 0。

默认 100 kWp 参考电站逐年参考发电量：2022 年 132.75 MWh、2023 年 131.57 MWh、2024 年 129.85 MWh（2024 年对应比发电量约 1298.5 kWh/kWp）。

### 3.3 物理后处理与评估指标
对任意模型原始输出 $\hat{y}_{\text{raw},t}$，物理后处理为向物理可行域的投影：

$$\hat{y}_{\text{post},t} = \begin{cases} 0, & \alpha_{\text{太阳},t} \le 0^\circ \ (\text{夜间强制置零}) \\ \min(P_{ac,\text{rated}}, \max(0,\ \hat{y}_{\text{raw},t})), & \text{白天有限值} \end{cases}$$

- 对落在 $[0, P_{ac,\text{rated}}]$ 且夜间为 0 的真实目标，区间投影在数学上**逐小时保证绝对误差不增**（已用 20 组大噪声随机扰动做单元测试逐点验证）。
- 持续法预测 $\hat{y}^{\text{pers}}_t = y_{t-24\text{h}}$（按时间戳精确查表取 $t-24$ 小时功率，缺昨日历史时夜间输出 0、白天记 NaN 并在指标中按成对非缺失样本剔除）。
- 指标定义（$P_{ac,\text{rated}}=100$ kW，$N$ 为有效样本数）：

$$\mathrm{MAE} = \frac{1}{N}\sum_{t=1}^{N}|y_t - \hat{y}_t|,\quad \mathrm{RMSE} = \sqrt{\frac{1}{N}\sum_{t=1}^{N}(y_t - \hat{y}_t)^2}$$
$$R^2 = 1 - \frac{\sum(y_t - \hat{y}_t)^2}{\sum(y_t - \bar{y})^2},\quad \mathrm{nMAE}(\%) = \frac{\mathrm{MAE}}{P_{ac,\text{rated}}}\times 100,\quad \mathrm{nRMSE}(\%) = \frac{\mathrm{RMSE}}{P_{ac,\text{rated}}}\times 100$$

- **MAE 技巧评分（Skill Score，相对持续法基线）**：$\mathrm{SS}_{\mathrm{MAE}} = \left(1 - \frac{\mathrm{MAE}_{\text{model}}}{\mathrm{MAE}_{\text{persistence}}}\right) \times 100\%$，正值表示优于“昨日同刻”基线。

### 3.4 模型超参数默认值（均可在 Streamlit 侧边栏调整）
- **Ridge**：`Pipeline(StandardScaler(), Ridge(alpha=1.0))`，`StandardScaler` 仅在训练集拟合。
- **随机森林**：`RandomForestRegressor(n_estimators=100, max_depth=16, min_samples_leaf=2, random_state=42, n_jobs=1)`（`n_jobs=1` 消除并行浮点归约尾差，保证同种子预测逐位可复现）。
- **梯度提升 HGB**：`HistGradientBoostingRegressor(max_iter=200, learning_rate=0.06, max_leaf_nodes=31, early_stopping=False, random_state=42)`（固定迭代次数，避免提前停止随机性）。
- **持续法**：非训练模型，昨日同刻功率。

---

## 4. 功能清单与上传 CSV 格式

### 内置公开基准模式（5 个平铺标签页）
1. **预测概览与典型日**：4 个核心 KPI 卡、模型指标汇总宽表、任选测试集日期 24h 回放曲线（Plotly 交互图）。
2. **模型精度与物理后处理**：原始 vs 后处理 MAE/RMSE 对比图、96 行长格式指标表（训练/验证/测试 × 4 模型 × 原始/后处理）、CSV 下载。
3. **特征重要性**：三模型统一口径置换重要性条形图与明细表。
4. **误差归因分析**：预报云量分组与实际云量分组双口径白天误差表（后者用于复盘 NWP 漏报）、四季误差、预测值 vs 目标值 45° 散点图。
5. **数据导出与报告下载**：一键生成并下载 **预测明细 CSV**（UTF-8 BOM，含公式注入防护）、**多工作表 Excel（8 张表）**、**离线自包含中文 HTML 报告**（base64 内嵌高清 PNG，无外链，可直接浏览器打印成 PDF），以及**示例 CSV 模板下载**。

### 上传 CSV 模式（中英文列名自动识别）
- **必需列**（默认日前模式只需这 5 个）：`timestamp`（或 `时间`）、`temperature_2m`（`气温`）、`relative_humidity_2m`（`相对湿度`）、`wind_speed_10m`（`风速`，默认 km/h；若列名形如 `wind_ms`/`风速(m/s)` 自动识别为 m/s 并 ×3.6 转成 km/h）、`cloudcover`（`云量`）。
- **可选列**：`shortwave_radiation`（GHI）、`direct_normal_irradiance`（DNI）、`diffuse_radiation`（DHI）、`power_kw`（或 `实际功率`）。
- **数据清洗规则**：重复时间戳保留最后一条并报告计数；连续 ≤3 小时的内部缺口做线性插值（首尾缺口与 >3h 长缺口拒绝并提示，绝不跨大段天气凭空捏造）；湿度与云量越界值截断到 [0, 100]。
- **两种处理模式**：
  - **直接预测（默认）**：使用内置公开数据训练期训练好的模型直接推理，**绝不在上传数据上拟合参数**。有 `power_kw` 列就算真实误差指标；**没有功率真值时只输出预测功率曲线与下载文件，不计算也不编造 MAE/R²**。
  - **切分重训**：在上传数据内部按时间先后切分（默认前 80% 训练，剩余的一半验证、一半测试，要求总时长 ≥360 小时），重新训练全部 4 个模型并导出指标。
- **无缝闭环体验**：点击下载内置示例模板（2024-06 整月 **720 小时**，`pv_forecast_example_template_202406.csv`，气象输入取 JMA 提前 24h 预报、功率列为对应参考功率演示标签），原样传回平台“直接预测”，其预测误差指标与核心模型在同窗口完全对账一致（单元测试验证在相同样本掩码下差异 `<1e-11`；持续法在上传首段缺少前一日历史时按成对非缺失样本计算）。

---

## 5. 快速运行（一键启动）

环境要求：Python >= 3.11（pyproject.toml `requires-python`、CI Python 3.11 与依赖 wheel 要求三口径已对齐）。原因：主开发与快照生成在 Python 3.11.9 完成，且 `requirements.txt` 中 Streamlit ≥1.66、scikit-learn ≥1.8 的较新 wheel 本身要求 Python ≥3.11；此前声明 `>=3.10` 会导致 3.10 环境下 pip 回退到旧版 Streamlit/sklearn 引发兼容风险，故统一收紧为 `>=3.11`。

```bash
# 1. 克隆仓库后进入目录
cd pv-power-forecast

# 2. 创建并激活虚拟环境（可选但推荐）
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

# 3. 安装依赖并启动界面
pip install -r requirements.txt
streamlit run app.py
```

Windows 用户也可直接双击 `start.bat`（自动创建 `.venv`、按 requirements 哈希增量安装并启动 Streamlit），或使用 `scripts/start_windows.ps1`；Linux/macOS 使用 `bash start.sh`。

### 运行单元测试与代码检查

```bash
pip install -r requirements-dev.txt
ruff check .
python3 scripts/verify_data_sources.py --check
pytest -q

<!-- BEGIN:TEST_COUNT -->
> **测试计数声明（两种口径分开，勿混用）**：`pytest --collect-only` 实测收集测试项数 **89** 项；源码 AST 统计的 `test_*` 函数定义数为 **82** 个（差值 7 项来自参数化 `parametrize` 展开；含新增外部数据校验测试 8 个函数）。全量通过数以实跑 `pytest -q` 汇总行为准。
<!-- END:TEST_COUNT -->
```

> **跨平台数值可复现性说明（Windows MSVC vs Linux GCC 实测定量结果）**：本仓库默认参数训练 `RandomForest(n_estimators=100, max_depth=16, min_samples_leaf=2, random_seed=42)`。在相同依赖版本（scikit-learn 1.9.1 / scipy 1.17.1 / numpy 2.4.6 / pandas 3.1.2）下：
>
> - **Windows 11 + Python 3.11.9（MSVC 轮子，README 快照生成口径）**：随机森林 `MAE = 2.253118 kW`（显示 `2.25 kW`）、`RMSE = 5.118599 kW`（显示 `5.12 kW`）、`MAE 技巧评分 = +47.34%`（未舍入值 `47.338500%`）、测试样本 `8,784 h`。
> - **Ubuntu 22.04 云主机 + Python 3.11.13（manylinux GCC 轮子，相同版本包实跑）**：随机森林 `MAE = 2.253471 kW`（显示 `2.25 kW`）、`RMSE = 5.118904 kW`（显示 `5.12 kW`）、`MAE 技巧评分 = +47.33%`（未舍入值 `47.330237%`）、测试样本 `8,784 h`。
> - **差异机理与测试策略（工程解读）**：两套数值相差仅 **0.35 W（相对 0.0157%）**，根因是 MSVC 与 GCC 编译器的浮点归约顺序与树分裂平局打破实现微差，使技巧评分未舍入值跨过 `47.335` 两位小数舍入边界。仓库**不改模型算法、不篡改指标凑一致**，而是采用三层保障：① 界面测试断言首屏 4 个 KPI 与**本机实时模型输出逐字一致**；② `--check` 默认现场重训模式 A，断言 MAE/RMSE 相对偏差 `< 0.2%`、R² 绝对偏差 `< 0.0002`、技巧评分偏差 `< 0.05` 个百分点（实测跨 OS 偏差比容差低一个数量级以上），仅要求字符串在跨过分位边界时如实标注；③ 两份公开气象 CSV 锁定 SHA-256，上游数据本身零漂移。实测中 4 张 README PNG 在主指标 2 位小数/4 位小数粒度下跨 OS 视觉与指标表一致。
>
> 测试完全离线可运行：两份公开 CSV 已随仓库附带在 `data/public/` 并通过 `.meta.json` 中的 **SHA-256** 校验完整性。篡改任一字节都会触发单元测试报错。若需重新从官方 API 下载数据：`python scripts/fetch_public_weather.py --verify-only`（离线校验）或 `python scripts/fetch_public_weather.py --fetch`（明确联网重下，带重试与空值拒绝落盘保护）。

### 运行示例与复算 README 图表

```bash
# 示例1：默认基准复算并导出 CSV/Excel 到 examples/output/
python examples/run_public_benchmark.py

# 示例2：模拟上传 CSV 清洗、预训练模型直接预测与逐位对账
python examples/upload_predict_demo.py

# 重新生成 4 张 README PNG 与 benchmark_results.json，并自动核对 README + 现场重跑容差对账
python scripts/export_readme_figures.py
python scripts/export_readme_figures.py --check
# 仅做静态 README/JSON/PNG 校验（不重新训练模型，秒级完成）
python scripts/export_readme_figures.py --check --no-live-benchmark
```

---

## 6. 目录结构

```text
pv-power-forecast/
├── app.py                          # Streamlit 入口（streamlit run app.py）
├── run_app.py                      # python run_app.py 启动脚本（自动定位 Streamlit）
├── requirements.txt                # 运行依赖
├── requirements-dev.txt            # 测试与代码检查依赖（pytest, ruff）
├── pyproject.toml                  # pytest / ruff / 包配置（filterwarnings=error 严把警告关）
├── README.md / LICENSE             # 说明文档（MIT + Open-Meteo CC BY 4.0 署名声明）
├── start.bat / start.sh            # 一键启动脚本
├── pv_forecast/                    # 核心计算包（纯 Python，不 import streamlit）
│   ├── config.py                   # 特征清单（模式 A/B）、物理与模型参数 dataclass、调色板
│   ├── solar.py                    # 太阳几何（赤纬、时差方程、区间中点高度角）
│   ├── physics.py                  # POA 辐照、电池温度、参考功率、AR(1) 扰动、物理后处理投影
│   ├── data.py                     # SHA-256 校验加载、NWP/ERA5 双源特征、因果切分、上传 CSV 清洗与模板
│   ├── models.py                   # 训练、预测、指标、技巧评分、误差分解、置换重要性、run_benchmark
│   ├── plots.py                    # 4 张中文静态图（每个函数内部自带中文字体设置）
│   └── reporting.py                # CSV/Excel 导出（公式注入防护）、离线自包含 HTML 报告
├── ui/
│   ├── charts.py                   # Plotly 交互图工厂（不依赖 streamlit，可单测）
│   └── dashboard.py                # Streamlit 页面与缓存调度（核心与界面严格分离）
├── data/public/                    # 两份公开 CSV 快照 + 元数据 JSON（含来源 URL、许可、SHA-256）
├── scripts/
│   ├── export_readme_figures.py    # 导出 README 图片与可机器校验的基准 JSON
│   ├── fetch_public_weather.py     # 公开数据下载/离线校验脚本（默认离线，不自动联网）
│   └── start_windows.ps1 / start_unix.sh
├── examples/                       # 2 个可直接运行的示例脚本
├── tests/                          # 单元测试与 Streamlit AppTest 集成测试
└── docs/images/                    # README 中文结果图 PNG
```

---

### TOPCon 温度系数可选情景与光伏参数边界对照

- **默认温度系数不变**：本仓物理基准模型 `PhysicsParams.gamma_per_c` 保持 **−0.004 /°C（−0.40%/°C）**，手算示例 `1 − 0.004×(45−25) = 0.92` 与确定性参考功率基准完全不变。
- **TOPCon 可选情景接口（显式调用，绝不静默替换默认）**：`pv_forecast.config.TOPCON_GAMMA_SCENARIO_PER_C = -0.0029`（−0.29%/°C，经验区间 −0.28~−0.30%/°C），可通过 `gamma_scenario_per_c("topcon")` 查询作为敏感性/技术路线情景对照；`gamma_scenario_per_c("default")` 返回原默认值 −0.004。
- **厂商标称 L3 对照**（`used_in_model: false`）：晶科 Tiger Neo 官方页/规格书标称 γ(Pmax) −0.29%/°C、Voc −0.25%/°C、Isc +0.045%/°C、NOCT 45±2℃（NOCT 测试条件 800 W/m²、20℃、风速 1 m/s，与常规 25℃ STC 温度修正基准不同）；阿特斯 HJT 白皮书标称 γ −0.24%/°C（技术白皮书层级，非特定型号 datasheet 保证值）。
- **光伏包可用与待核验边界**：本仓 `docs/data_sources.json` 已收录 N 型衰减上限（引导性工信部规范条件，非强制准入）、IEC 61215 / GB/T 9535.1/.2-2025 方法边界（含 2021 版移除 NMOT 说明）、温度系数经验区间与若干待核验项，全部 `used_in_model: false`；GB/T 6495.4-1996 经国家标准全文公开系统实核为已废止状态，不作现行方法依据引用。

## 7. 数据来源、许可与未采用数据源的如实说明

### 实际采用的数据（均在仓库 `data/public/` 提供离线快照 + `.meta.json`）

| 角色 | 数据集与模型 | Open-Meteo 接口 | 字段与提前量 | 2022–2024 覆盖 | 许可与署名 |
|---|---|---|---|---|---|
| **模型输入特征**（日前预报气象） | JMA GSM 全球谱模式（日本气象厅） | Previous Runs API `https://previous-runs-api.open-meteo.com/v1/forecast`，`models=jma_gsm` | `temperature_2m_previous_day1`、`relative_humidity_2m_previous_day1`、`wind_speed_10m_previous_day1`、`cloudcover_previous_day1`（官方定义 `_previous_day1` 为**有效时间前 24 小时作出的预报值**） | 26,304 h，**4 个变量全部 0 缺失** | CC BY 4.0，`Weather data by Open-Meteo.com`；免费 API 非商业条款见 `https://open-meteo.com/en/terms` |
| **参考功率目标驱动气象**（实际天气） | ERA5 再分析（ECMWF，经 Open-Meteo 分发） | Historical Weather API `https://archive-api.open-meteo.com/v1/archive` | GHI、DNI、DHI、气温、相对湿度、风速、云量（逐时实际天气再分析） | 26,304 h，**0 缺失** | CC BY 4.0，`Weather data by Open-Meteo.com` |

官方文档参考链接：
- Previous Runs API 文档：`https://open-meteo.com/en/docs/previous-runs-api`
- Historical Weather（再分析）文档：`https://open-meteo.com/en/docs/historical-weather-api`
- Open-Meteo 许可说明：`https://open-meteo.com/en/licence`（CC BY 4.0）与服务条款：`https://open-meteo.com/en/terms`（免费接口面向非商业用途；仓库附带的是带 CC BY 4.0 署名的公开数据离线快照，商用部署前请核对最新 API 条款或改用商业订阅）。

> 其他已评估但未采用的光伏数据集与机构线索（DKASC 许可与断点证据等级、AEMO 4 秒单站序列口径纠正、PVOutput、GEFCom2014-Solar 等）已集中登记于 [`docs/已评估未采用数据集清单.md`](docs/已评估未采用数据集清单.md)（仅登记备查，不接入模型与基准）。

### 为什么不使用其他候选源（全部实测核实，非凭空判断）
- **欧盟 JRC PVGIS 光伏实测/功率库**：项目开发期间（2026 年 12 月下旬）PVGIS 官方服务停机维护，官网说明暂停至 1 月 4 日（维护说明页：`https://joint-research-centre.ec.europa.eu/temporary-unavailability-services_en`），因此未把 PVGIS 作为本仓库运行依赖，保证离线克隆即可复现。
- **Open-Meteo Historical Forecast API（不带 `_previous_dayN` 后缀）**：官方文档说明该序列是把每次起报后的最初几小时（提前量约 1–6h）拼接而成，官方原文称其精度“接近实测”（`nearly as accurate as direct measurements`，见 `https://open-meteo.com/en/docs/historical-forecast-api`）。拿它当日前预测输入会把预测任务变得过易，因此**刻意不用它充当日前输入**。
- **Previous Runs API 的辐射变量**：
  - 实测 `models=gfs_global` 的北京 2022–2024 快照：云量、GHI、DNI、DHI 等 `_previous_day1` 字段直到 `2024-01-19` 晚才有值（2022–2023 全为 null，累计缺失 17,972 小时）。
  - 实测 `models=jma_gsm` 的 `shortwave_radiation_previous_day1` 等 3 个辐射变量在 2022–2024 全部为空（26,304/26,304 为 null）。
  - 因此本平台**不下载、不插值编造 NWP 辐射预报**，只使用 JMA GSM 三年完整覆盖的云量/气温/湿度/风速 4 个 NWP 预报变量配合天文几何，这是完全诚实且符合数据现实的设计取舍。

---

### 数据占比、许可红线与防泄漏时间切分实跑证明（2026-12-29 核验补充）

1. **输入气象与目标功率口径占比**：本仓内置模型使用的数值天气预报（JMA GSM）与再分析参考气象（ERA5）**100% 为公开真实气象产品快照**（各 `26,304` 小时，覆盖 2022–2024 含闰年，SHA-256 由脚本与来源核验双重锁定）；而预测目标功率 `y_true_kw` 由光伏物理模型计算得出（**物理模型参考功率，非电站 SCADA 实测功率**）。若需衡量真实电站 SCADA 预测能力，可下载上方来源表中已复核 **CC BY 4.0** 许可的 **NREL PVDAQ** 公开实测数据集清洗为模板 CSV 后用上传重训功能评估。
2. **许可红线区分**：① Open-Meteo 返回的数据按 **CC BY 4.0** 授权（署名 `Weather data by Open-Meteo.com`），但其**免费 API 服务仅限非商业用途**（条款页明确每日 <10,000 次且非商业使用；商业产品/订阅网站调用须购买 API 订阅），本仓已下载快照按 CC BY 4.0 署名，但代码使用者自行调用免费 API 时需遵守该服务条款；② **WCPD/DKASC** 类数据集涉非商业限制且官方条款页本次未核到原文，本仓**不打包、不再分发**其数据；③ PVDAQ 官方页许可为 **CC BY 4.0**。
3. **防泄漏时间切分证明（代码实跑 `split_time_series` 输出）**：

切分池定义（与 `split_time_series` 源码逐行对应）：**历史池**为 `2024-01-01` 之前的全部样本，即 2022–2023 两个平年共 **17,520 h**（占总量 2/3），在池内按 `train_ratio=0.8` 顺序切前 80%（`int(17520×0.8)=14,016 h`）作训练、后 20%（3,504 h）作验证；**独立测试集**固定为 2024 闰年全年 8,784 h（占总量 1/3）。

| 子集 | 样本小时数 | 起始时间 | 结束时间 | 平均目标功率（kW，物理参考值） |
| --- | ---: | --- | --- | ---: |
| 训练集（历史池前 80%） | 14,016 | 2022-01-01 00:00 | 2023-08-07 23:00 | 15.361 |
| 验证集（历史池后 20%） | 3,504 | 2023-08-08 00:00 | 2023-12-31 23:00 | 13.989 |
| 独立测试集（完整 2024 闰年） | 8,784 | 2024-01-01 00:00 | 2024-12-31 23:00 | 14.782 |

- 三个子集**时间严格不重叠且顺序单调**：`train 结束 2023-08-07 23:00 < val 开始 2023-08-08 00:00 < val 结束 2023-12-31 23:00 < test 开始 2024-01-01 00:00`（含 `2024-02-29` 闰日共 8,784 h）。
- `split_time_series` 与 `split_uploaded_chronological` 均在代码中断言时间戳单调升序或子集区间严格递增，且由新增单元测试用掩码交集与最大/最小时间戳双重验证无未来样本混入训练/验证。

<!-- BEGIN:DATA_SOURCE_TABLE -->
<!-- 本表由 scripts/verify_data_sources.py 根据 docs/data_sources.json 自动生成，请勿手改。 -->
> **数据口径与演示占比说明**：模型气象输入 100% 来自公开真实气象快照（JMA GSM 日前预报与 ERA5 再分析各 26,304 小时，SHA-256 锁定），但光伏目标功率 y_true_kw 为物理模型参考功率（非 SCADA 电站实测）——占比与口径分开披露。
> **核验状态说明**：`已复核` 表示于 2026-12-29 在线打开官方来源页核对过原文文号、数值或许可条款；`演示参数` 表示模型人为设定的演示假设（非外部实测事实）；`待核验` 表示外部线索尚未核到官方原页原文，强制不进入基准模型。

| 名称 | 指标 / 口径与数值 | 版本 / 时点 | 许可与使用限制 | 核验状态 | 进基准模型 | 来源链接 | 下载方式 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| JMA GSM 日前数值天气预报公开快照（模型 NWP 输入） | Open-Meteo Previous Runs API 的 JMA GSM 24h 日前预报小时快照，占模型预报气象输入 100%（公开再预报非本站实测）｜26304 | 2022-01-01 至 2024-12-31（固定版本快照） | 气象数据 CC BY 4.0（署名 Weather data by Open-Meteo.com）；Open-Meteo 免费 API 服务仅限非商业用途 | 已复核 | 是 | [原页](https://open-meteo.com/en/docs/previous-runs-api) | python scripts/fetch_public_weather.py --verify-only 离线校验哈希；重新下载见脚本参数 |
| ERA5 再分析气象公开快照（历史气象/参考输入） | Open-Meteo Historical Archive API（ERA5）小时级辐照、温度、风、云量快照，占历史气象参考输入 100%｜26304 | 2022-01-01 至 2024-12-31（北京 39.9N, 116.4E） | 气象数据 CC BY 4.0（署名 Weather data by Open-Meteo.com）；免费 API 服务限非商业用途 | 已复核 | 是 | [原页](https://open-meteo.com/en/docs/historical-weather-api) | python scripts/fetch_public_weather.py --verify-only 离线校验哈希 |
| 光伏目标功率口径（y_true_kw 非 SCADA 实测） | 模型预测目标功率由光伏物理模型（辐照/温度→功率）计算生成，属于物理模型参考功率 | v0.1.0 当前公开版本口径 | MIT License（物理模型计算结果，非电站实测 SCADA 数据） | 演示参数 | 是 | [原页](https://github.com/LHC-0305/pv-power-forecast/blob/main/README.md) | 代码内 prepare_forecast_dataset 自动生成或用户上传含功率 CSV 重训 |
| NREL PVDAQ 公共光伏实测数据集（外部真实 SCADA 推荐源） | 美国 NREL 光伏数据获取计划公开数据集（含实验及商业电站系统元数据、性能时间序列与部分环境传感器数据）｜DOI 10.25984/1846021 | 2021-12-21 发布，2025-07-31 更新（DOI 10.25984/1846021） | CC BY 4.0（官方数据集详情页顶部标注 Publicly accessible，其挂载文字为 "License" 的超链接锚点 <a> 的 href 属性值直链 https://creativecommons.org/licenses/by/4.0/ ，旁附 CC BY 图标） | 已复核 | 否 | [原页](https://data.openei.org/submissions/4568) | 在线打开 OEDI 官方提交详情页 https://data.openei.org/submissions/4568 ，在页面文件列表区点击对应附件下载链接（5 个 NREL 光伏电站 SCADA 数据集附件，DOI 10.25984/1846021） |
| WCPD / DKASC 光伏阵列公开数据集（非商业许可红线提示） | 外部调研报告提及的澳大利亚光伏阵列公开数据集（许可与再分发受非商业条款约束） | 许可条款以官网当前版本为准（本次未核到原页） | 非商业许可线索（风险清单记 CC BY-NC-SA 4.0，非商业且需相同方式共享；官网原页待核） | 待核验 | 否 | [原页](https://dkasolarcentre.com.au/historical-data/download) | 仅人工访问官网阅读许可条款后自行下载使用，本仓不分发、不内置其数据 |
| 纯物理光伏功率手算例（关闭运行扰动、标准测试温度） | 100 kWp 装机、斜面辐照 POA=1000 W/m²、电池温度恰为 25°C、系统损耗 14% 时，手算功率 100×(1000/1000)×(1-0.004×0)×(1-0.14)=86.0 kW｜86.0 | v0.1.0（PhysicsParams 默认 gamma=-0.004、sys_loss=0.14） | MIT License（纯物理手算算例） | 演示参数 | 否 | [原页](https://github.com/LHC-0305/pv-power-forecast/blob/main/README.md) | 关闭 perturbation 后调用 clean_physics_ac_power_kw |
| 防泄漏切分样本小时数守恒手算（历史池 17,520 h = 训练 14,016 + 验证 3,504） | 训练 14,016 h + 验证 3,504 h + 独立测试 8,784 h 合计等于两年半+全年气象总样本 26,304 h，无重叠无遗漏｜17520 | v0.1.0 当前默认切分比例 | MIT License（切分对账） | 演示参数 | 否 | [原页](https://github.com/LHC-0305/pv-power-forecast/blob/main/README.md) | split_time_series 掩码计数求和 |
| 负结果记录：朴素全局 CQR 被夜间零点钉住，白天 PICP 欠覆盖 85.318%（目标 90%） | 未校准区间白天 PICP 85.318%（精确 85.3176%，总体 PICP 92.657% 掩盖白天缺口 4.682 pp）；朴素全局 CQR 校准偏移量 δ = 0.0000 kW，白天 PICP 仍为 85.318% 完全无改善；改用昼/夜分组 CQR 后白天 PICP 恢复至 91.805%｜85.318 | 当前版本冻结基准结果（docs/benchmark_results.json 之 advanced 段，与 README 7 节数值一致） | MIT License（模型演示口径基准负结果记录） | 演示参数 | 否 | [原页](https://github.com/LHC-0305/pv-power-forecast/blob/main/docs/benchmark_results.json) | 仓内文件 docs/benchmark_results.json 的 advanced.raw.interval_table 与 advanced.formatted；离线核验 python3 scripts/export_readme_figures.py --check（或重跑 scripts/ 下对应基准导出脚本） |
| IEC 61215-1:2021 地面光伏组件设计鉴定与定型方法边界（含移除NMOT旧概念说明） | #1：户外衰减率：标准未规定典型值（IEC 61215-1:2021（2021-02-23，Ed.2，含2021-05勘误））；#36：功率温度系数：标准未规定典型值；NMOT测试已移除（IEC 61215-1:2021）｜户外衰减率：标准未规定典型值；功率温度系数：标准未规定典型值；NMOT测试已移除 | IEC 61215-1:2021（2021-02-23，Ed.2，含2021-05勘误）；IEC 61215-1:2021 | 引用标准元数据/公开报告数值并注明来源（标准正文与报告全文版权受保护，不复制分发全文） | 已复核 | 否 | [原页](https://webstore.iec.ch/en/publication/61345) | 公开网页/官方PDF下载或标准平台元数据查询（仅引用公开参数与条款边界） |
| GB/T 9535.1/.2-2025 地面用光伏组件设计鉴定和定型国内采标方法边界 | #2：同上（国内采标）（GB/T 9535.1-2025《第1部分：测试要求》/9535.2-2025《第2部分：试验程序》，2025-10-05发布、2026-05-01实施，等同采用 IEC 61215-1/-2:2021）；#37：同上（国内定型）（GB/T 9535.1/.2-2025（采IEC 61215-1/-2:2021））｜同上（国内采标）；同上（国内定型） | GB/T 9535.1-2025《第1部分：测试要求》/9535.2-2025《第2部分：试验程序》，2025-10-05发布、2026-05-01实施，等同采用 IEC 61215-1/-2:2021；GB/T 9535.1/.2-2025（采IEC 61215-1/-2:2021） | 引用标准元数据/公开报告数值并注明来源（标准正文与报告全文版权受保护，不复制分发全文） | 已复核 | 否 | [原页](https://openstd.samr.gov.cn/bzgk/std/newGbInfo?hcno=A33BD53E6B625D650788ACB08848EBFD) | 公开网页/官方PDF下载或标准平台元数据查询（仅引用公开参数与条款边界） |
| 工信部光伏制造行业规范条件（2024年本）N型晶硅组件衰减上限（引导性非强制） | #4：N型晶硅衰减上限 首年≤1%/后续≤0.4%/年/25年≤11%（同上 §二（五））｜N型晶硅衰减上限 首年≤1%/后续≤0.4%/年/25年≤11% | 同上 §二（五） | 政府公开规范性文件（引用文号与限值参数并署名，未标开放内容许可） | 已复核 | 否 | [原页](http://gxj.zaozhuang.gov.cn/gxwj/202411/t20241125_1971068.html) | 公开网页/官方PDF下载或标准平台元数据查询（仅引用公开参数与条款边界） |
| Jordan & Kurtz NREL 实测现场衰减率统计分布（L2文献） | #8：户外实测衰减 中位0.5%/年、均值0.8%/年、78%样本<1%/年（Jordan & Kurtz, NREL/JA-5200-51664（2013，1920个报告速率））｜户外实测衰减 中位0.5%/年、均值0.8%/年、78%样本<1%/年 | Jordan & Kurtz, NREL/JA-5200-51664（2013，1920个报告速率） | 引用标准元数据/公开报告数值并注明来源（标准正文与报告全文版权受保护，不复制分发全文） | 已复核 | 否 | [原页](https://www.surgepv.com/blog/solar-panel-degradation-rates) | 公开网页/官方PDF下载或标准平台元数据查询（仅引用公开参数与条款边界） |
| 组件光致衰减（LID）工具默认值对照：PVWatts 1.5% 与 PVsyst 默认值边界 | #10：LID：无官方默认，显式输入建议2%（传统掺硼P型）（PVsyst官方帮助 LID Loss）；#72：LID默认1.5%（传统P型口径）（NREL PVWatts v8 LID）｜LID：无官方默认，显式输入建议2%（传统掺硼P型）；LID默认1.5%（传统P型口径） | PVsyst官方帮助 LID Loss；NREL PVWatts v8 LID | 引用标准元数据/公开报告数值并注明来源（标准正文与报告全文版权受保护，不复制分发全文） | 已复核 | 否 | [原页](https://www.pvsyst.com/help/project-design/array-and-system-losses/lid-loss.html) | 公开网页/官方PDF下载或标准平台元数据查询（仅引用公开参数与条款边界） |
| 阳光电源 SG320HX 组串逆变器最大效率与夜间自耗电对照（L3） | #34：阳光SG320HX 最大99.02%/欧洲98.8%（SG320HX datasheet）；#35：阳光SG320HX夜间自耗电<6W（同上 General Data）｜阳光SG320HX 最大99.02%/欧洲98.8%；阳光SG320HX夜间自耗电<6W | SG320HX datasheet；同上 General Data | 引用标准元数据/公开报告数值并注明来源（标准正文与报告全文版权受保护，不复制分发全文） | 已复核 | 否 | [原页](https://www.sungrowpower.com/en/products/string-inverter/b-sg320hx) | 公开网页/官方PDF下载或标准平台元数据查询（仅引用公开参数与条款边界） |
| 主流光伏电池技术功率温度系数 γ(Pmax) 经验区间对照组 | #40：P型PERC γ −0.32至−0.36%/°C（代表−0.35）（SolarStockUSA 2026基准汇总（L4））；#41：N型TOPCon γ −0.28至−0.30%/°C（常见−0.29至−0.30）（TaiyangNews H1 2023/SolarStockUSA 2026（L4））；#42：N型HJT γ −0.24至−0.26%/°C（常见−0.24）（SolarStockUSA 2026（L4））；#43：BC/IBC γ 见−0.26/−0.27%/°C（原始资料行首截断）（SolarStockUSA 2026（L4））；#44：CdTe γ 见−0.32%/°C（原始资料行首截断）（SolarStockUSA 2026（L4））｜P型PERC γ −0.32至−0.36%/°C（代表−0.35）；N型TOPCon γ −0.28至−0.30%/°C（常见−0.29至−0.30）；N型HJT γ −0.24至−0.26%/°C（常见−0.24） | SolarStockUSA 2026基准汇总（L4）；TaiyangNews H1 2023/SolarStockUSA 2026（L4）；SolarStockUSA 2026（L4） | 公开文献/公开网页引用（注明作者、机构、版本或日期与来源链接） | 已复核 | 否 | [原页](https://www.solarstockusa.com/research/module-efficiency-benchmark-2026) | 公开网页/官方PDF下载或标准平台元数据查询（仅引用公开参数与条款边界） |
| 阿特斯 HJT 技术白皮书功率温度系数 γ(Pmax) −0.24%/°C 对照（L3） | #46：阿特斯HJT γ(Pmax) −0.24%/°C（阿特斯HJT白皮书2025-09-15；HiHero+ datasheet同值、NMOT 41±3°C）｜阿特斯HJT γ(Pmax) −0.24%/°C | 阿特斯HJT白皮书2025-09-15；HiHero+ datasheet同值、NMOT 41±3°C | 引用标准元数据/公开报告数值并注明来源（标准正文与报告全文版权受保护，不复制分发全文） | 已复核 | 否 | [原页](https://static.csisolar.com/wp-content/uploads/sites/9/2025/09/24143409/%E9%98%BF%E7%89%B9%E6%96%AFHJT-%E7%BB%84%E4%BB%B6%E6%8A%80%E6%9C%AF%E7%99%BD%E7%9A%AE%E4%B9%A6.20250915.pdf) | 公开网页/官方PDF下载或标准平台元数据查询（仅引用公开参数与条款边界） |
| 晶科 Tiger Neo 系列组件温度系数与NOCT标称对照（L3） | #47：晶科Tiger Neo γ(Pmax) −0.29%/°C、Voc −0.25%/°C、Isc +0.045%/°C、NOCT 45±2°C（JKM615-635N-78HL4-(V)-F5-EN（©2023））｜晶科Tiger Neo γ(Pmax) −0.29%/°C、Voc −0.25%/°C、Isc +0.045%/°C、NOCT 45±2°C | JKM615-635N-78HL4-(V)-F5-EN（©2023） | 引用标准元数据/公开报告数值并注明来源（标准正文与报告全文版权受保护，不复制分发全文） | 已复核 | 否 | [原页](https://www.jinkosolar.com/en/site/tigerneo) | 公开网页/官方PDF下载或标准平台元数据查询（仅引用公开参数与条款边界） |
| GB/T 39857-2021《光伏发电效率技术规范》衰减/失配/线缆损耗限值组（现行） | #53：系统效率PR与损耗分项（原始资料待核验，审核补漏）（GB/T 39857-2021《光伏发电效率技术规范》，2021-03-09发布、2021-10-01实施，现行）｜系统效率PR与损耗分项（原始资料待核验，审核补漏） | GB/T 39857-2021《光伏发电效率技术规范》，2021-03-09发布、2021-10-01实施，现行 | 引用标准元数据/公开报告数值并注明来源（标准正文与报告全文版权受保护，不复制分发全文） | 已复核 | 否 | [原页](https://openstd.samr.gov.cn/bzgk/std/newGbInfo?hcno=766561393E08C9DA8C1B722918456395) | 公开网页/官方PDF下载或标准平台元数据查询（仅引用公开参数与条款边界） |
| IEC 61724-1:2021 光伏系统性能监测与积灰比/温修PR方法边界（无典型值） | #51：积灰比/温修PR/监测典型损耗：标准未规定典型值（Class A/B、传感器2年校准等方法要求）（IEC 61724-1:2021（Ed.2，取消Class C））｜积灰比/温修PR/监测典型损耗：标准未规定典型值（Class A/B、传感器2年校准等方法要求） | IEC 61724-1:2021（Ed.2，取消Class C） | 引用标准元数据/公开报告数值并注明来源（标准正文与报告全文版权受保护，不复制分发全文） | 已复核 | 否 | [原页](https://webstore.iec.ch/en/publication/65561) | 公开网页/官方PDF下载或标准平台元数据查询（仅引用公开参数与条款边界） |
| 光伏组件/组串失配损耗工具默认值与分档对照（PVsyst 与 PVWatts） | #59：组件失配默认2.0%（v7；v6曾1.0%）（PVsyst v7官方帮助）；#60：组串电压失配0.15%（传统组串/集中，微逆置0）（PVsyst官方帮助（原始资料经NEP手册转引））；#61：失配损耗默认2.0%（NREL PVWatts v8 Mismatch）｜组件失配默认2.0%（v7；v6曾1.0%）；组串电压失配0.15%（传统组串/集中，微逆置0）；失配损耗默认2.0% | PVsyst v7官方帮助；PVsyst官方帮助（原始资料经NEP手册转引）；NREL PVWatts v8 Mismatch | 引用标准元数据/公开报告数值并注明来源（标准正文与报告全文版权受保护，不复制分发全文） | 已复核 | 否 | [原页](https://pvwatts.nlr.gov/docs/help_system_sysloss.php) | 公开网页/官方PDF下载或标准平台元数据查询（仅引用公开参数与条款边界） |
| IEA-PVPS Task 13 全球光伏积灰损失对照（平均与历史报告口径） | #64：积灰损耗全球平均4–7%（上升趋势）（IEA PVPS Task 13/16联合简报2025-09，基于Ilse et al. 2019）；#65：积灰损耗 2018年≥3–4%/2023年预期4–5%（IEA-PVPS T13-21:2022（2022-12）执行摘要/第5章）｜积灰损耗全球平均4–7%（上升趋势）；积灰损耗 2018年≥3–4%/2023年预期4–5% | IEA PVPS Task 13/16联合简报2025-09，基于Ilse et al. 2019；IEA-PVPS T13-21:2022（2022-12）执行摘要/第5章 | 引用标准元数据/公开报告数值并注明来源（标准正文与报告全文版权受保护，不复制分发全文） | 已复核 | 否 | [原页](https://iea-pvps.org/wp-content/uploads/2025/09/Fact-Sheet-Task-1316-Soiling.pdf) | 公开网页/官方PDF下载或标准平台元数据查询（仅引用公开参数与条款边界） |
| 光伏参数待核验留痕 #11：分技术LID区间 PERC 1.0–2.0%/TOPCon 0.0–0.5%/HJT | 分技术LID区间 PERC 1.0–2.0%/TOPCon 0.0–0.5%/HJT 0.0–0.3%｜分技术LID区间 PERC 1.0–2.0%/TOPCon 0.0–0.5%/HJT 0.0–0.3% | Heaven Designs工程博客 | 引用公开网页/标准元数据参数作待核验线索登记，不复制分发原文 | 待核验 | 否 | [原页](https://heavendesigns.in/blog/pvsyst-loss-diagram-interpretation-guide/) | 公开网页/标准平台查询（部分原文受限或需购买，未下载正文） |
| 光伏参数待核验留痕 #30：CEC加权年损耗2.5–3%/25%负载94–96%/50%负载97–98% | CEC加权年损耗2.5–3%/25%负载94–96%/50%负载97–98%｜CEC加权年损耗2.5–3%/25%负载94–96%/50%负载97–98% | SurgePV博客（2026-11更新） | 引用公开网页/标准元数据参数作待核验线索登记，不复制分发原文 | 待核验 | 否 | [原页](https://www.surgepv.com/blog/solar-system-losses) | 公开网页/标准平台查询（部分原文受限或需购买，未下载正文） |
| 光伏参数待核验留痕 #31：PVsyst峰值97–99%/年加权损耗2–4% | PVsyst峰值97–99%/年加权损耗2–4%（效率96–98%）｜PVsyst峰值97–99%/年加权损耗2–4%（效率96–98%） | Heaven Designs博客 | 引用公开网页/标准元数据参数作待核验线索登记，不复制分发原文 | 待核验 | 否 | [原页](https://heavendesigns.in/blog/pvsyst-loss-diagram-interpretation-guide/) | 公开网页/标准平台查询（部分原文受限或需购买，未下载正文） |
| 光伏参数待核验留痕 #45：NOCT典型范围 常规单晶43–47°C/HJT·IBC 40–44°C/薄膜40– | NOCT典型范围 常规单晶43–47°C/HJT·IBC 40–44°C/薄膜40–45°C/低端单晶45–50°C｜NOCT典型范围 常规单晶43–47°C/HJT·IBC 40–44°C/薄膜40–45°C/低端单晶45–50°C | SolarPanelsNetwork博客2026（L4） | 引用公开网页/标准元数据参数作待核验线索登记，不复制分发原文 | 待核验 | 否 | [原页](https://us.solarpanelsnetwork.com/blog/solar-nominal-operating-cell-temperature-noct/) | 公开网页/标准平台查询（部分原文受限或需购买，未下载正文） |
| 光伏参数待核验留痕 #48：晶科Tiger Neo 78HL4-BDV γ −0.30%/°C | 晶科Tiger Neo 78HL4-BDV γ −0.30%/°C｜晶科Tiger Neo 78HL4-BDV γ −0.30%/°C | SolarStockUSA转引厂商列表 | 引用公开网页/标准元数据参数作待核验线索登记，不复制分发原文 | 待核验 | 否 | [原页](https://www.solarstockusa.com/research/module-efficiency-benchmark-2026) | 公开网页/标准平台查询（部分原文受限或需购买，未下载正文） |
| 光伏参数待核验留痕 #49：REC Alpha Pure-R/RX γ −0.24%/°C | REC Alpha Pure-R/RX γ −0.24%/°C｜REC Alpha Pure-R/RX γ −0.24%/°C | VoltNova评测转引 | 引用公开网页/标准元数据参数作待核验线索登记，不复制分发原文 | 待核验 | 否 | [原页](https://voltnovaenergy.com/reviews/best-solar-panels-2026) | 公开网页/标准平台查询（部分原文受限或需购买，未下载正文） |
| 光伏参数待核验留痕 #50：Sunpro SPDG585-600W γ −0.30%/°C | Sunpro SPDG585-600W γ −0.30%/°C｜Sunpro SPDG585-600W γ −0.30%/°C | GoSolar PH评测转引 | 引用公开网页/标准元数据参数作待核验线索登记，不复制分发原文 | 待核验 | 否 | [原页](https://gosolarph.com/reviews/sunpro-solar-review/) | 公开网页/标准平台查询（部分原文受限或需购买，未下载正文） |
| 光伏参数待核验留痕 #69：远方/近阴影需3D建模；平坦开阔远方遮挡≈0；国内冬至间距年化%待核 | 远方/近阴影需3D建模；平坦开阔远方遮挡≈0；国内冬至间距年化%待核｜远方/近阴影需3D建模；平坦开阔远方遮挡≈0；国内冬至间距年化%待核 | PVsyst官方文档/Heaven博客 | 引用公开网页/标准元数据参数作待核验线索登记，不复制分发原文 | 待核验 | 否 | [原页](https://www.pvsyst.com/help-pvsyst7/) | 公开网页/标准平台查询（部分原文受限或需购买，未下载正文） |
| 光伏参数待核验留痕 #70：积雪默认0%；高纬/高海拔12–2月可达10–30% | 积雪默认0%；高纬/高海拔12–2月可达10–30%｜积雪默认0%；高纬/高海拔12–2月可达10–30% | PVWatts v8 Snow/SurgePV转引NREL研究 | 引用公开网页/标准元数据参数作待核验线索登记，不复制分发原文 | 待核验 | 否 | [原页](https://pvwatts.nlr.gov/docs/help_system_sysloss.php) | 公开网页/标准平台查询（部分原文受限或需购买，未下载正文） |
| NREL PVDAQ（AWS OEDI 数据湖 Parquet 流）真实 SCADA 外部对照数据集 | Site 33（铭牌 2.4 kW，2018-2022）与 Site 10（铭牌 1.12 kW，2015-2019）小时级实测交流功率与 POA 辐照/温度；开发者自拉取，不混入原基准训练｜自拉取小时聚合子集 SHA-256 与选站熔断锁定（2 站均过熔断） | 数据拉取与许可核查日期 2026-12-30（DOI 10.25984/1846021） | 双许可并存：data.gov 页标 CC BY 4.0（https://creativecommons.org/licenses/by/4.0/）；AWS Open Data Registry 对 oedi-data-lake 标 CC BY 3.0 US（https://creativecommons.org/licenses/by/3.0/us/），NOTICE 双署名 | 已复核 | 否 | [原页](https://catalog.data.gov/dataset/photovoltaic-data-acquisition-pvdaq-public-datasets) | python scripts/fetch_pvdaq_external.py --out-dir data/external_cache/pvdaq（S3 免鉴权 HTTPS 自拉取；--verify-only 离线校验 SHA-256 与熔断），本体不入 git |
| PVOD v1.0 中国 10 站实测光伏功率数据集（ScienceDB，自拉取 blocked） | 中国 10 站光伏出力序列（元数据 271,968 条、15 min、UTC 时间戳、LMD 同址实测 7 特征 + NWP 7 特征）；仅允许 lmd_* 入特征｜官方 MD5 5cb8ebfb4cdc99973deacf1bea8bacc3，zip 7983824 B；当前下载状态 blocked（未出对照指标） | V5（v1.0，5.0.0；元数据核查日期 2026-12-30） | ScienceDB 原页明示 CC BY 4.0（https://creativecommons.org/licenses/by/4.0/）与正文 Note「only for scientific research purposes」科研注记并存；按更严者开发者自拉取 + 校验和 + 引用，不随仓镜像本体 | 待核验 | 否 | [原页](https://www.scidb.cn/en/detail?dataSetId=f8f3d7af144f441795c5781497e56b62) | 需登录 ScienceDB 账号并申请 ftp.scidb.cn:2121 只读 FTP 凭据人工下载 PVODatasets_v1.0.zip，放至 data/external_cache/pvod/ 后运行 scripts/fetch_pvod_external.py --zip <路径> 校验 MD5 |
<!-- END:DATA_SOURCE_TABLE -->

### 真实电站 SCADA 外部对照：PVDAQ（已实跑）与 PVOD（自拉取 + 当前 blocked）

> **口径隔离铁律**：本仓默认目标序列仍为**物理模型参考功率（非实测 SCADA）**，原基准指标（随机森林 **R² 0.9392** 等）**保持不动、不替换、不与外部对照指标混算**。以下对照表使用真实电站 SCADA 实测交流功率，与原基准**分表呈现、口径不同、不可直接比较高低**。合成/物理参考目标声明不撤。

#### PVDAQ（NREL / AWS OEDI 数据湖）：双许可署名、自拉取校验和与选站熔断

- **双许可并列与署名（原文链接）**：
  - data.gov 原页 `https://catalog.data.gov/dataset/photovoltaic-data-acquisition-pvdaq-public-datasets` 的 `license` 字段明示 **CC BY 4.0**：`https://creativecommons.org/licenses/by/4.0/`；
  - AWS Open Data Registry `https://registry.opendata.aws/oedi-data-lake/` 对 `oedi-data-lake` 明示 **Creative Commons Attribution 3.0 United States License（CC BY 3.0 US）**：`https://creativecommons.org/licenses/by/3.0/us/`。
  - 两处许可版本差异并存属实（核查与拉取访问日期均为 **2026-12-30**），双署名与两处许可链接已并列写入根目录 `NOTICE`。
- **引用格式（Deline et al. 2021）**：`Deline, C., Perry, K., Deceglie, M., Muller, M., Sekulic, W., & Jordan, D. (2021). Photovoltaic Data Acquisition (PVDAQ) Public Datasets. DOE Open Energy Data Initiative (OEDI)/NREL. DOI: 10.25984/1846021`。另附 AWS 页面要求的署名行：`Department of Energy's Open Energy Data Initiative (OEDI) was accessed on 2026-12-30 from https://registry.opendata.aws/oedi-data-lake.`
- **自拉取脚本与期望校验和（不往仓塞大数据本体）**：
  - 拉取命令：`python scripts/fetch_pvdaq_external.py --out-dir data/external_cache/pvdaq`（S3 免鉴权 HTTPS `https://oedi-data-lake.s3.amazonaws.com/pvdaq/parquet/pvdata/` 拉取日 parquet 聚合为本地小时 CSV，缓存目录已 `.gitignore`，**原始 parquet 与小时 CSV 均不入 git 分发**）。
  - 离线校验命令：`python scripts/fetch_pvdaq_external.py --out-dir data/external_cache/pvdaq --verify-only`（核对期望 SHA-256 与跨年熔断）。
  - 期望小时聚合 CSV SHA-256（脚本常量、manifest `model_values.sites`、结果 JSON 三处锁定）：Site 33 = `445682df316df9e422f7f52d7d176decefb4f281773b2326355860da366a7ab7`（1,779 个日文件，43,824 小时行）；Site 10 = `3488ada3864abf82a8ae1e1467793a57f8820c2b8e453adc0cea2e337e8355eb`（1,775 个日文件，43,450 小时行）。
- **选站记录与跨年峰值/铭牌比熔断结果**：
  - 熔断规则：单年小时交流功率 `p99.9 / 铭牌(W)` 落在 `[0.3, 1.15]` 之外，或相邻年该比值相对变化 `> 30%` 即熔断拒绝（原始 1 min 探针同步检查）；熔断后换站或如实上报，**严禁靠猜测 `/100` 或 `/10000` 单位换算把数据修到能用**。
  - 入选两站均含交流功率、POA 辐照、环境温度三类传感器且铭牌完整：
    - **Site 33**：铭牌 `2.4 kW`；metric `ac_power=584 (W)`、`poa_irradiance=582 (W/m²)`、`ambient_temp=589 (°C)`；窗口 **2018–2022**；1 min 探针年 `p99.9/铭牌` 比 `0.959 / 0.953 / 0.951 / 0.936 / 0.947`，小时级比值 `0.929 / 0.908 / 0.921 / 0.918 / 0.908`（相邻年最大相对变化 2.26%），**熔断通过**。注：原始 1 min 非零功率中位数 ~7.2 W 是逆变器夜间待机底噪（小时均值在 POA 辐照 `<5 W/m²` 时置零处理），白天出力曲线正常。
    - **Site 10**：铭牌 `1.12 kW`；metric `ac_power=423 (W)`、`poa_irradiance=421 (W/m²)`、`ambient_temp=428 (°C)`；窗口 **2015–2019**；1 min 探针年 `p99.9/铭牌` 比 `1.001 / 1.005 / 0.988 / 0.974 / 0.947`，小时级比值 `0.937 / 0.949 / 0.942 / 0.944 / 0.952`（相邻年最大相对变化 1.33%），**熔断通过**。
  - **熔断实证（探测中触发熔断被淘汰的站点）**：Site 1204（铭牌 78.645 kW）2014→2015 年 1 min 峰值比从 `0.858` 降至 `0.548`（相邻年骤降 **36.2% > 30%**）且 2016 年功率全 0，熔断；Site 1200（铭牌 51.84 kW）2019 年交流功率全 0（比值 `0.000`），熔断。
  - **Site 34 假设边界（未硬编码、未入模型）**：Site 34（容量约 13.4 kW）所谓 `ac_power_hw` 单位跳变（2018-08 前 /100、后 /10000）与 `−0.13%/年` 退化率均**仅引自单篇非同行评审诊断研究**，本仓只将其作为**待验证假设**记录于此，**未在代码中硬编码任何单位修正因子，也未将其作为事实写进模型指标**（Site 34 未入选对照站）。

#### PVOD v1.0（ScienceDB，中国 10 站）：自拉取指引、MD5 校验、特征隔离与当前 blocked 卡点

- **许可与引用（按更严口径执行）**：ScienceDB 原页 `https://www.scidb.cn/en/detail?dataSetId=f8f3d7af144f441795c5781497e56b62`（DOI `10.11922/sciencedb.01094`，Version **V5** / `5.0.0`）明示 **CC BY 4.0**（`https://creativecommons.org/licenses/by/4.0/`），但正文 Note 同时要求 **“only for scientific research purposes”（仅限科研用途）** 并引用 Yao et al., Solar Energy 2021。**CC BY 4.0 与科研注记并存时本仓按更严者执行：开发者自拉取 + 校验和 + 引用，不随仓镜像数据本体**。官方 zip 为 `PVODatasets_v1.0.zip`（`7,983,824` 字节），官方 MD5 为 `5cb8ebfb4cdc99973deacf1bea8bacc3`。
- **正式引用格式**：`Yao, T., Wang, J., Wu, H., Zhang, P., Li, S., & Wang, Y. (2021). A photovoltaic power output dataset: Multi-source photovoltaic power output dataset with Python toolkit. Solar Energy, 230, 122-130. DOI: 10.1016/j.solener.2021.09.050`。官方 Python 工具包 `https://github.com/yaotc/PVODataset`（注意工具仓代码许可不等同数据集许可）。
- **当前下载状态与卡点（blocked，未跑出 PVOD 指标、绝不合成或换源顶替）**：实测 ScienceDB 前端下载与文件 API 要求登录 token，未登录时报 `Please Login ScienceDB`，正式下载需在 ScienceDB 登录个人账号并申请 `ftp.scidb.cn:2121` 只读 FTP 账号凭据；本环境无该登录凭据。已尝试路径：官方详情页 JSON-LD 元数据与文件列表接口（成功核得官方 MD5 与大小）、前端下载接口与匿名 HTTP/FTP 路径（均被登录门槛拦截）。**人工获取步骤**：登录 ScienceDB 在页面申请 FTP 只读账号后下载 `PVODatasets_v1.0.zip` → 放到 `data/external_cache/pvod/PVODatasets_v1.0.zip`（git-ignored）→ 运行 `python scripts/fetch_pvod_external.py --zip data/external_cache/pvod/PVODatasets_v1.0.zip`，脚本先核对字节大小与 MD5 `5cb8ebfb4cdc99973deacf1bea8bacc3`，不符响亮抛错并打印指引，绝不生成合成数据。
- **B-04 特征因果隔离与单位/时区校验（均入 `tests/test_external_validation.py` 断言）**：
  - **只用 `lmd_*` 同址实测特征**：`nwp_*` 特征**禁用**（NWP 预报提前期未核，用作输入存在未来泄漏风险，README 明确注明未使用 `nwp_*`）；
  - **功率单位 MW ↔ 容量 kW（1000 倍）**：站文件 `power` 列单位为 MW，`metadata.csv` 的 `Capacity` 单位为 kW，预处理统一 `power_kW = power_MW × 1000` 后计算容量因子（测试断言 `1.0 MW → 1000 kW`，若漏乘 1000 导致 1000 倍偏差立即测试失败）；
  - **时间戳 UTC → UTC+8**：`date_time` 为 UTC 字符串，预处理统一平移 +8 小时转北京时间（测试断言 `00:00 UTC → 08:00` 与 `16:30 UTC → 次日 00:30` 跨日边界）。

#### 对照指标实跑结果（主对照因果输入 vs 单列上界对照）

复现生成命令：`python scripts/run_external_validation.py --pvdaq-csv-dir data/external_cache/pvdaq --out docs/external_validation_results.json`（生成文件 `docs/external_validation_results.json` 含来源 URL、SHA-256、拉取日期、站号容量、时段与样本数，verify 强制 README 下表与该文件逐字一致）。

<!-- BEGIN:EXTERNAL_VALIDATION -->
<!-- 本块由 scripts/verify_data_sources.py 根据 docs/external_validation_results.json 渲染，请勿手改 -->
#### 主对照：仅使用预测时点可得的因果输入（提前 1 h 预测实测交流功率）

输入特征：功率滞后 1/2/3 h 与 24 h 前同刻功率、过去 24 h 滚动均值、`t` 时刻实测辐照与温度（预测 `t+1` 时均已观测）、目标时刻确定性日周期/年周期正余弦。模型复用仓内 `fit_ml_models`（Ridge / RandomForest / HGB，`ModelParams` 默认参数）与 `regression_metrics`（容量归一化 `nRMSE = RMSE / 交流铭牌 × 100%`），另列持续法 `persistence_1h`（`P(t+1)=P(t)`）参照。

| 站点 | 铭牌容量 (kW) | 时段 | 测试样本数 n | 模型 | MAE (kW) | RMSE (kW) | R² | nRMSE (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PVDAQ site 10 | 1.12 | 2018-09-30 ~ 2019-12-16 | 7714 | 持续法 persistence_1h | 0.0698 | 0.1272 | 0.7944 | 11.35 |
| PVDAQ site 10 | 1.12 | 2018-09-30 ~ 2019-12-16 | 7714 | Ridge | 0.0610 | 0.0985 | 0.8766 | 8.80 |
| PVDAQ site 10 | 1.12 | 2018-09-30 ~ 2019-12-16 | 7714 | RandomForest | 0.0356 | 0.0819 | 0.9147 | 7.31 |
| PVDAQ site 10 | 1.12 | 2018-09-30 ~ 2019-12-16 | 7714 | HistGradientBoosting | 0.0362 | 0.0814 | 0.9157 | 7.27 |
| PVDAQ site 33 | 2.40 | 2022-02-04 ~ 2022-12-31 | 7926 | 持续法 persistence_1h | 0.1510 | 0.2731 | 0.8153 | 11.38 |
| PVDAQ site 33 | 2.40 | 2022-02-04 ~ 2022-12-31 | 7926 | Ridge | 0.1236 | 0.1998 | 0.9011 | 8.32 |
| PVDAQ site 33 | 2.40 | 2022-02-04 ~ 2022-12-31 | 7926 | RandomForest | 0.0692 | 0.1604 | 0.9363 | 6.68 |
| PVDAQ site 33 | 2.40 | 2022-02-04 ~ 2022-12-31 | 7926 | HistGradientBoosting | 0.0706 | 0.1589 | 0.9374 | 6.62 |

#### 上界对照（单独列示）：事后使用目标时刻实测辐照与温度作为输入（非可事前执行预测）

> 表注：下表在相同滞后特征基础上额外输入了预测时刻**尚不可得的**目标小时实测辐照/温度，仅作为模型在完美气象输入下的性能上界参照，严禁当作可执行日前/小时前预测能力。

| 站点 | 铭牌容量 (kW) | 测试样本数 n | 上界模型（含未来实测辐照/温度） | MAE (kW) | RMSE (kW) | R² | nRMSE (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PVDAQ site 10 | 1.12 | 7714 | Ridge（上界） | 0.0112 | 0.0252 | 0.9919 | 2.25 |
| PVDAQ site 10 | 1.12 | 7714 | RandomForest（上界） | 0.0110 | 0.0268 | 0.9908 | 2.40 |
| PVDAQ site 10 | 1.12 | 7714 | HistGradientBoosting（上界） | 0.0094 | 0.0221 | 0.9938 | 1.97 |
| PVDAQ site 33 | 2.40 | 7926 | Ridge（上界） | 0.0363 | 0.0900 | 0.9799 | 3.75 |
| PVDAQ site 33 | 2.40 | 7926 | RandomForest（上界） | 0.0162 | 0.0602 | 0.9910 | 2.51 |
| PVDAQ site 33 | 2.40 | 7926 | HistGradientBoosting（上界） | 0.0162 | 0.0532 | 0.9930 | 2.22 |

- **PVOD 对照状态（blocked，未跑出指标、绝不合成顶替）**：`blocked`。卡点：ScienceDB 页面与 API 匿名下载要求登录（前端检查 login token，报 'Please Login ScienceDB'）；需 ScienceDB 账号申请 ftp.scidb.cn:2121 只读 FTP 凭据下载，本环境无该凭据。已尝试路径：官方详情页 JSON-LD 元数据/文件列表接口确认 MD5、ScienceDB 前端下载接口、官方 toolkit 说明。 期望官方 MD5 `5cb8ebfb4cdc99973deacf1bea8bacc3`，自拉取脚本与预处理测试见 `scripts/fetch_pvod_external.py`。
- 结果溯源文件：`docs/external_validation_results.json`（生成脚本 `scripts/run_external_validation.py`）。
<!-- END:EXTERNAL_VALIDATION -->

## 8. 关键技术问题与口径说明（指标对应本仓库实跑输出）

1. **目标功率口径（非实测 SCADA）**：默认目标功率是由 ERA5 实际气象通过公开物理模型加固定种子云瞬变/降额扰动生成的参考功率，并非真实电站 SCADA 实测出力。免费公开渠道通常缺少同时配备真实 NWP 预报的电站功率标签；平台支持上传自有电站 `power_kw` 列直接训练和预测。
2. **线性回归原始输出为何弱于持续法**：夜间负功率外推与云量—功率非线性结构偏差所致；加入夜间置零与非负截断等物理后处理后 MAE 降低 29.66%，树模型则依靠非线性分裂天然拟合出力包络与云量交互。
3. **如何证明无未来信息泄漏**：分三层约束——时间上 `StandardScaler` 仅在训练集 fit 且 train/val/test 时间严格递增；特征上仅使用 `_previous_day1` 预报与天文几何量，夜间掩码由太阳高度角确定；测试上以“篡改未来 ERA5 辐照，断言模式 A 特征矩阵逐位不变”的防火墙单测验证。
4. **NWP 输入为何不包含预报辐照**：实测 Previous Runs API 中 GFS 辐射变量仅回溯到 2024-01-19、JMA 辐射子变量全空；为避免插值编造辐射或拿 1–6 小时短临场拼接冒充 24h 预报，模型统一采用三年零缺失的预报云量与天文几何特征。

---

---
## 9. 已知局限与假设（不隐瞒边界）

1. **参考目标非真实电站出力**：真实电站还有灰尘积雪突变、组件热斑/故障停机、限电弃光（电网调度限功率）、跟踪支架机械故障等非气象因素，本参考功率只模拟了系统综合损失率、云瞬变和 1% 随机降额，所以真实场站预测 MAE 通常高于本基准——工程应用中须按此口径理解精度上限。
2. **时间编码与 `2024` 测试锚定**：内置基准默认以自然年 2024 全年作测试集（适合跨年泛化演示）；上传非 2022–2024 时段数据时请使用“切分重训”或“直接预测”模式（内部走相对位置切分）。
3. **只做了固定朝南倾角、无跟踪支架模型**：暂未纳入单轴跟踪（1P 跟踪）支架几何，用户可通过修改倾角近似固定支架场景。
4. **站址单一**：内置公开快照固定为北京（39.90°N, 116.40°E），换地区使用请上传当地气象/功率 CSV（界面可同步修改纬度、经度与倾角）。
5. **未纳入 NWP 辐照直报与空间网格特征**：受限于公开归档接口覆盖期，本版本未使用 NWP 直接预报辐照（未来若接入商业 NWP 辐照预报，只需在 `prepare_forecast_dataset` 增加 `fc_ghi` 等输入列并在 `FEATURE_COLUMNS_NWP` 声明即可无缝扩展）。

<!-- ADVANCED_SECTION_START -->
## 深度方法升级：概率区间预测 · 保形校准（Split Conformal / CQR / Mondrian）· 爬坡预警（实测基准）

> **本节所有数字、表格与图片由 `python scripts/export_advanced_benchmark.py` 从核心代码实时计算生成并自动写入**，同时写入 `docs/benchmark_results.json` 的 `advanced` 键与下列 PNG；运行 `python scripts/export_advanced_benchmark.py --check` 可离线核验 JSON、README 与图片一致性（不影响上方原有确定性点预测基准）。

### 1. 方法链路与严格的防泄漏切分

1. **分位数回归森林梯度提升（Quantile HistGradientBoosting）**：使用 `loss='quantile'` 直接最小化 Pinball 损失训练 `τ ∈ {0.05, 0.5, 0.95}` 三个模型：
   \[ L_{\tau}(y, \hat{q}) = \max\big(\tau(y - \hat{q}),\; (\tau-1)(y - \hat{q})\big) \]
   **关键物理约束：只在训练集白天样本（`is_night == False`）上拟合分位数模型，夜间区间由物理常识直接锁死 `[0, 0]` kW**。
   原因：光伏序列含大量精确零值，若白天/夜间混训，某些窗口内零值占比超过 50% 会使 pinball 中位数常数初值塌陷为 0，导致梯度在零点原子处停滞、模型全时段输出 0。
2. **保形非一致性分数与有限样本精确分位数秩**：在独立校准集（验证集，2022–2023 历史池后段）上计算 CQR 非一致性分数 `s_i = max(l_i - y_i, y_i - u_i)`（允许负值，即自适应缩窄过宽区间！），取精确次序统计量秩：
   \[ \delta = s_{(k)}, \qquad k = \min\big(n_{cal},\; \max(1, \lceil (n_{cal}+1)(1-\alpha) \rceil)\big) \]
   校准后区间 `[l_i - δ, u_i + δ]` 由单调保形映射投影截断到 `[0, P_cap]`。在交换性假设下边际覆盖满足 `P(y ∈ C) >= 1 - α`（有限样本无分布假设保证）。
3. **Mondrian（分组）保形**：按昼/夜物理条件分组独立校准（夜间 `δ=0` 且区间 `[0,0]`，白天用白天校准子集算 `δ`），避免夜间大量真值=0 的样本贡献 `s=0` 原子质量、把全局 `δ` 钉死在 0（见下方实测反例）。
4. **切分纪律（无数据泄漏）**：按时间切分 `train < calibration(validation) < test(2024-01-01 ~ 2024-12-31)`，测试集标签只在最终评估时读取一次；事后气象特征（`posthoc`）不混入日前任务。滚动回测采用扩展窗（expanding window）：每一折严格满足拟合时间区间 < 保形校准区间 < 测试区间。

### 2. 实测核心结果：为什么『总体 PICP 达标』是光伏零膨胀场景最大的陷阱

- **测试集白天样本占比**：50.01%（另约一半小时是夜间物理零功率，任何把 `0` 包在区间内的模型夜间 PICP 自动为 100%）。
- **P50 点预测精度**：24h 持续法 MAE = **4.2791 kW**（RMSE 10.0993 kW，R² 0.7634）；白天分位数 HGB-P50 全测试集 MAE = **2.1733 kW**（RMSE **5.0997 kW**，R² **0.9397**，NRMSE **5.10%**），**MAE 相对持续法降低 49.21%**。

| 发现 | 实测证据 | 工程结论 |
| --- | --- | --- |
| 未校准区间看似达标实则白天欠覆盖 | 总体 PICP = 92.657%，但白天 PICP 仅 **85.318%**（距 90% 目标差 4.682 pp） | 评估光伏概率区间必须单独报告白天 PICP |
| 朴素全局 CQR 完全失效 | 校准 δ = **0.0000 kW**（被夜间 `s=0` 原子质量钉住），白天 PICP 仍为 85.318%，与未校准逐位相同 | 零膨胀场景下全局保形秩公式失效 |
| 朴素全局对称保形『凑数达标』但恶化白天精度 | 总体 PICP 凑到 90.392%（看似接近 90%），但白天 PICP 反跌至 **80.788%**，Winkler 从 12.498 恶化到 19.807 kW | 对称加宽只给中位数对称扩界，且受夜间零点挤压，反而牺牲白天覆盖 |
| **昼/夜分组 CQR（推荐默认）** | 白天 PICP 从 85.318% 校准至 **91.805%**（绝对偏差 4.682 → **1.805 pp**），且 **Winkler 区间得分 12.422 kW 为 6 种方法最低**（优于未校准 12.498 kW） | CQR 非对称自适应修正（δ = 0.826 kW）既提覆盖又不盲目加宽 |

![概率区间方法覆盖率与区间带对比](docs/images/05_conformal_interval_coverage.png)

六种区间方法完整对比表（名义目标覆盖率 90%）：

| 区间方法 | 总体PICP_pct | 白天PICP_pct | 白天PICP绝对偏差_pp | 夜间PICP_pct | 白天宽度(kW) | Winkler得分(kW) |
| --- | --- | --- | --- | --- | --- | --- |
| 未校准原始分位数区间 | 92.657 | 85.318 | 4.682 | 100.000 | 19.014 | 12.498 |
| 朴素全局 CQR（混入夜间零点） | 92.657 | 85.318 | 4.682 | 100.000 | 19.014 | 12.498 |
| 朴素全局对称 Split Conformal（混入夜间零点） | 90.392 | 80.788 | 9.212 | 100.000 | 14.497 | 19.807 |
| 昼/夜分组对称 Split Conformal | 96.095 | 92.192 | 2.192 | 100.000 | 25.053 | 17.541 |
| 昼/夜分组 CQR（白天边际校准，推荐默认） | 95.902 | 91.805 | 1.805 | 100.000 | 20.650 | 12.422 |
| 昼内天气分组 CQR（条件校准消融） | 95.799 | 91.600 | 1.600 | 100.000 | 20.590 | 12.440 |

#### 条件覆盖消融（如实披露一个『更复杂但实测更差』的负结果）

进一步在白天内部按 NWP 预报云量分为晴天（<25%）、多云（25%–70%）、阴天（>70%）三组独立校准 CQR（`δ_g` = 1.004, 0.292, 0.954 kW）：

| 白天天气分组 | 样本小时 | 原始PICP_pct | 昼间CQR_PICP_pct | 天气分组CQR_PICP_pct | 昼间CQR宽度_kW | 天气分组CQR宽度_kW |
| --- | --- | --- | --- | --- | --- | --- |
| 晴天（预报云量<25%） | 2226.00 | 85.49 | 92.77 | 93.49 | 15.02 | 15.37 |
| 多云（25%–70%） | 1212.00 | 87.46 | 91.83 | 89.27 | 25.91 | 24.85 |
| 阴天（云量>70%） | 955.00 | 82.20 | 89.53 | 90.16 | 27.10 | 27.35 |

- **静态切分上**：天气细分组把多云白天 PICP 从 91.83% 拉到 89.27%、阴天从 89.53% 拉到 90.16%（更接近 90%），但晴天过覆盖从 92.77% 升至 93.49%，三组平均绝对偏差仅从 1.69 pp 微降至 1.46 pp。
- **滚动回测上（跨时间泛化更关键）**：天气细分组首折白天 PICP 跌至 **87.38%**（低于 90%），3 折平均 91.12%；而简单稳健的**昼/夜两组 CQR** 3 折白天 PICP 范围为 **[89.69%, 94.02%]**，均值 **91.57%**，且滚动平均 Winkler 得分（13.668 kW）优于原始区间（14.011 kW）。
- **工程决策**：在样本量仅约千级白天校准小时、且气象漂移显著的日前场景中，**不盲目堆叠更细子组**（子组样本变少导致分位数方差增大、跨季不稳），因此仓库默认采用**昼/夜两组 Mondrian CQR**，把天气三组作为可复现的条件校准消融实验保留并公开其劣化证据。

### 3. 扩展窗滚动起点回测（3 折，零泄漏）与爬坡事件预警

| 折次 | 测试区间 | 拟合小时 | 校准小时 | 测试小时 | P50_MAE_kW | MAE技巧评分_pct | 原始白天PICP_pct | CQR白天PICP_pct | 天气分组CQR白天PICP_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1.000 | 2022-10-02 ~ 2023-07-02 | 5261.000 | 1315.000 | 6576.000 | 2.651 | 32.525 | 78.115 | 89.690 | 87.381 |
| 2.000 | 2023-07-03 ~ 2024-04-01 | 10522.000 | 2630.000 | 6576.000 | 2.234 | 43.323 | 83.667 | 90.994 | 91.285 |
| 3.000 | 2024-04-02 ~ 2024-12-31 | 15782.000 | 3946.000 | 6576.000 | 2.191 | 47.825 | 89.288 | 94.016 | 94.688 |

- 滚动汇总：平均 MAE **2.3585 kW**（标准差 0.2542 kW），平均 MAE 技巧评分 **+41.22%**（最低单折仍 +32.53%）。

**爬坡幅值与事件预警**（阈值 `ΔP > 0.20 × P_cap = 20.00 kW/h`，真实测试集共发生 **156** 次显著爬坡事件）：

| 模型 | 爬坡幅值MAE_kW每h | 真实爬坡事件数 | 预警事件数 | 事件Precision | 事件Recall | 事件F1 | 上行Recall | 下行Recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 24h 持续法基准 | 2.5473 | 156.0000 | 155.0000 | 0.2903 | 0.2885 | 0.2894 | 0.2400 | 0.3333 |
| 白天分位数 HGB-P50 | 1.6910 | 156.0000 | 71.0000 | 0.6056 | 0.2756 | 0.3789 | 0.2000 | 0.3457 |

- **解读**：P50 模型的**幅值预测 MAE 从 2.5473 降到 1.6910 kW/h（降低 33.62%）**，事件 Precision 从 0.2903 升至 **0.6056**、F1 从 0.2894 升至 **0.3789**，但总 Recall 为 0.2756（与持续法 0.2885 相当）——说明 HGB 输出更平滑、减少了虚警（少报但报得更准），对需要高 Recall 电网备用容量场景，应结合概率分位数（如 P90 上行分位触发预警）而非仅用 P50，这也是后续工作方向之一（不隐瞒当前阈值型 Recall 短板）。

![滚动回测稳定性与爬坡预警指标对比](docs/images/06_ramp_and_walkforward.png)

### 4. 复算命令、数据来源与边界

```bash
python scripts/export_advanced_benchmark.py          # 重算并导出 PNG / JSON(advanced) / README 本节
python scripts/export_advanced_benchmark.py --check  # 离线秒级一致性核验
python examples/run_probabilistic_demo.py             # 示例脚本：打印指标并导出 CSV 到 examples/output/
```

**数据来源与边界（重要）**：
1. 输入特征 NWP 为 Open-Meteo JMA GSM **提前 24 小时预报快照**（CC BY 4.0），目标功率为 **ERA5 再分析气象驱动物理链模型生成的参考功率**，**不是真实光伏电站 SCADA 实测出力**，因此也不包含组件积灰、逆变器故障、限电弃光等非气象扰动，预测精度会高于真实电站现场水平（对外说明时须如实披露）。
2. 保形校准的有限样本覆盖保证依赖校准样本与未来样本的**交换性（exchangeability）**。光伏时间序列具有自相关与季节漂移，严格意义上不满足完全交换性，因此本仓库同时给出 2024 独立测试与 3 折滚动起点回测的经验覆盖率范围，而不宣称数学上无条件保证 90.000% 覆盖。
3. 非交叉后处理（排序单调化）会把预测分位数重新排序，满足 `q05 <= q50 <= q95`；所有区间再截断到物理边界 `[0, P_cap]`。
<!-- ADVANCED_SECTION_END -->

<!-- QUANTILE_RAMP_SECTION_START -->
### 多分位残差校准（PIT 诊断）与直接一阶差分 ΔP 概率建模（爬坡预警跃迁）

> 数据口径与概率预测基线一致：NWP 采用 Open-Meteo JMA GSM 提前 24h 预报快照（CC BY 4.0），参考功率为 ERA5 实测气象驱动物理链模型输出（非电站 SCADA 实测）；测试集严格为 2024 年独立时段（白天样本 4393 h，白天零值占比 0.43%）。所有分位数模型用 `threadpool_limits(1)` 单线程拟合保证跨运行逐位确定性。

#### 1. 校准对象与可复算公式

- **残差分位偏移（只在训练后验证集白天子集计算，绝不触碰 2024 测试标签）**：对名义分位 $\tau$，残差 $r_i = y_i - \hat{q}_\tau(x_i)$ 升序排序后取第 $k = \min(n, \max(1, \lceil n\tau \rceil))$ 个次序统计量作为偏移量 $\delta_\tau = s_{(k)}$，修正分位 $\tilde{q}_\tau(x) = \hat{q}_\tau(x) + \delta_\tau$。
- **非交叉重排（Rearrangement）与物理边界**：对每一样本的 7 个分位值做跨分位升序排序（`np.sort`），再截断到 $[0, P_{\text{cap}}]$、夜间锁死为 $0$。注意排序重排只改变各位置上的值集合，**原 Q50 模型预测在未重排前与基线逐位相同**（差 `0.0`）。
- **PIT（概率积分变换）诊断**：由有序分位节点 $(\hat{q}_\tau, \tau)$ 在支撑 $[0, P_{\text{cap}}]$ 上分段线性插值估计条件 CDF $\hat{F}(y)$，计算 PIT 序列相对 $\text{Uniform}(0,1)$ 的双侧 Kolmogorov–Smirnov 距离 $D = \max_i \max\big(\frac{i}{n} - u_{(i)},\, u_{(i)} - \frac{i-1}{n}\big)$。若预测分布完全校准且条件连续，PIT 应服从均匀分布（$D \to 0$）。
- **直接爬坡事件概率**：直接对一阶差分目标 $\Delta P_t = P_t - P_{t-1}$（物理支撑 $[-P_{\text{cap}}, +P_{\text{cap}}]$）训练 7 个分位数 HGB 模型（训练样本要求 $t$ 与 $t-1$ 均在训练块内，杜绝跨切分边界泄漏）。由 CDF 插值直接估计双侧越限概率：
  \[
  \hat{p}_{\text{ramp},t} = \Pr(|\Delta P_t| \ge \tau_{\text{r}} \mid x_t) \approx \underbrace{\big[1 - \hat{F}_{\Delta P}(\tau_{\text{r}} \mid x_t)\big]}_{\text{上行 }{\ge +\tau_{\text{r}}}} + \underbrace{\hat{F}_{\Delta P}(-\tau_{\text{r}} \mid x_t)}_{\text{下行 }{\le -\tau_{\text{r}}}}
  \]

#### 2. 分位校准实测：覆盖率误差显著下降，但 PIT 距离未同步改善（如实报告）

原始未校准分位交叉率：全时段 **64.86%**、白天时段 **46.15%**（独立 HGB 分位模型存在严重交叉，重排消除交叉但会改变中间位置对应的原始分位模型值）。

| 名义分位tau | 原始白天经验覆盖 | 校准后白天经验覆盖 | 原始覆盖绝对误差 | 校准后覆盖绝对误差 | 校准偏移delta_kW |
| --- | --- | --- | --- | --- | --- |
| 0.0500 | 0.0788 | 0.0423 | 0.0288 | 0.0077 | -1.2512 |
| 0.1000 | 0.1480 | 0.0858 | 0.0480 | 0.0142 | -1.2791 |
| 0.2500 | 0.3050 | 0.2249 | 0.0550 | 0.0251 | -0.6015 |
| 0.5000 | 0.5313 | 0.4719 | 0.0313 | 0.0281 | -0.2138 |
| 0.7500 | 0.7435 | 0.7346 | 0.0065 | 0.0154 | -0.0226 |
| 0.9000 | 0.8903 | 0.9060 | 0.0097 | 0.0060 | 0.1910 |
| 0.9500 | 0.9504 | 0.9501 | 0.0004 | 0.0001 | -0.0424 |

| 汇总指标（白天测试集） | 实测值 |
| --- | --- |
| 7 分位平均覆盖绝对误差（校准前 → 校准后） | 0.025671 → 0.013801（相对下降 **46.24%**，6/7 个分位改善） |
| 平均白天 Pinball 损失（kW，越低越好） | 1.27603 → 1.27306（变化 -0.233%） |
| PIT KS 距离（相对 Uniform(0,1)，越低越均匀） | 0.05539 → 0.06067（**变差**，未掩盖） |

**诚实解释（为什么边际覆盖误差下降而 PIT KS 距离反而上升）**：平均绝对覆盖误差只度量 7 个孤立分位点的边际覆盖偏差；而 KS 距离对整个条件 CDF 的全区间形状敏感。各分位独立偏移（δ 范围约 -1.279 至 0.191 kW）在 $[0, P_{\text{cap}}]$ 边界截断、夜间零值原子质量与离散 7 节点分段线性 CDF 的共同作用下，会改变 $0$–$0.05$、$0.95$–$1.0$ 等尾部/原子区间的累积质量。因此“逐点覆盖率更接近名义值”并不等价于“整条条件 CDF 更接近真实分布”——这是具有代表性的统计诊断边界说明。

#### 3. 爬坡预警对比（固定物理阈值 20.00 kW，测试集真实事件 156 个）

PR-AUC 采用 **Average Precision（AP）** 口径（对所有阈值无关地综合排序质量）；除两个显式“固定物理阈值”行外，其余策略报警阈值只在验证集上按 F1 优选，再原封不动应用到 2024 测试集。P50 差分固定阈值基线与基线 `ramp_metrics` 的 Precision/Recall/F1 最大差 = `0.0`（逐位一致）。

| 爬坡策略 | 阈值规则 | 优选阈值 | PR_AUC平均精度 | 测试集Precision | 测试集Recall | 测试集F1 | 上行Recall | 下行Recall | TP | FP | FN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 24h持续法幅值(固定物理阈值) | 固定物理阈值(20.0kW) | 20.0000 | 0.1135 | 0.2903 | 0.2885 | 0.2894 | 0.2400 | 0.3333 | 45 | 110 | 111 |
| HGB-P50差分幅值(固定物理阈值, 上轮基线) | 固定物理阈值(20.0kW) | 20.0000 | 0.3244 | 0.6056 | 0.2756 | 0.3789 | 0.2000 | 0.3457 | 43 | 28 | 113 |
| 24h持续法幅值(验证集优选阈值消融) | 验证集F1优选阈值 | 20.0560 | 0.1135 | 0.2848 | 0.2756 | 0.2801 | 0.2267 | 0.3210 | 43 | 108 | 113 |
| HGB-P50差分幅值(验证集优选阈值消融) | 验证集F1优选阈值 | 18.6208 | 0.3244 | 0.3824 | 0.4167 | 0.3988 | 0.3467 | 0.4815 | 65 | 105 | 91 |
| 水平分位概率触发(验证集优选阈值, 消融) | 验证集F1优选阈值 | 0.3772 | 0.3339 | 0.4060 | 0.3462 | 0.3737 | 0.3067 | 0.3827 | 54 | 79 | 102 |
| 直接爬坡分位概率触发(验证集优选阈值) | 验证集F1优选阈值 | 0.0993 | 0.4035 | 0.3728 | 0.4038 | 0.3877 | 0.3733 | 0.4321 | 63 | 106 | 93 |

**首选 / 备选 / 避雷结论（按验证集规则一致性解读，不吹成全面碾压）**：
- **排序能力（PR-AUC）首选**：**直接爬坡分位概率** PR-AUC = **0.4035**，显著高于 P50 差分基线 **0.3244**（相对提升 **24.36%**），也高于水平分位概率消融（0.3339）与 24h 持续法。说明“直接建模差分分布尾部质量”比“对水平点预测求差”更能抓住真实突变，也解释了为什么水平分位概率不如直接差分概率：差分的不确定性远大于两个边际分布相减，且直接模型额外利用了变化率特征。
- **验证集阈值下 F1 首选（同规则消融口径）**：对同样用验证集优选 F1 阈值的策略，**P50 差分消融**测试 F1 = **0.3988**（P=0.3824、R=0.4167），略高于**直接概率策略**测试 F1 = **0.3877**（P=0.3728、R=0.4038）；但二者 Recall 都大幅高于未调阈值的 P50 固定物理阈值基线（0.2756 → 0.4038），直接概率的漏报 FN 从 113 降到 93（代价是 FP 从 28 增至 106）。
- **融合消融（α 在验证集按 PR-AUC 网格优选）**：验证集最优融合权重为 $\alpha^* = 1.0$（直接概率秩分权重），验证集 PR-AUC 网格 = {"0.0": 0.23392209420645643, "0.2": 0.2628490536802449, "0.4": 0.28006692037833725, "0.6": 0.30068770430283764, "0.8": 0.3174922114771578, "1.0": 0.32703570150082295}。$\alpha^* = 1.0$ 表明验证集独立偏好纯直接概率分数，因此不重复列出与直接概率完全等价的 $\alpha=1$ 行（`ramp_table` 保持 6 行互不重复策略）。
- **避雷**：不要把“固定阈值 Recall 很低”直接归咎于模型不会预测爬坡——未调阈值的固定 0.2 倍容量阈值对平滑的 HGB P50 差分天然偏严（Recall 仅 0.2756），必须同时看 PR-AUC 与同规则阈值消融，避免跨阈值规则比较造成误导。

#### 4. 结果图与复现命令

- 分位可靠性图、偏移量与 PIT 分布诊断：![分位校准与 PIT 诊断](docs/images/07_quantile_pit_calibration_reliability.png)
- 测试集 PR 曲线对比与 6 策略指标横向对照：![直接爬坡 PR 曲线与策略对比](docs/images/08_direct_ramp_precision_recall_and_strategies.png)

```bash
python scripts/export_quantile_ramp_deepening.py          # 实时重算（默认 max_iter=200）并更新 PNG/JSON/README 区块
python scripts/export_quantile_ramp_deepening.py --check  # 纯标准库离线核验混淆矩阵、F1 恒等式与一致性
```
<!-- QUANTILE_RAMP_SECTION_END -->

<!-- CDF_VECTOR_BENCHMARK_SECTION_START -->
## cdf_vector 性能实证：分位 CDF 与层蛋糕 E|X| 积分向量化（逐位无损）

> **口径声明**：分位数矩阵由固定种子随机生成并单调排序（合成演示分位数，非真实电站预测）；计时与差异为实跑结果。环境：16 逻辑核、Python 3.11.9、NumPy 2.4.6，3 次重复取中位数（原始秒数存 `docs/cdf_vector_benchmark_results.json`）。

| 函数与规模 | 旧逐点插值循环 (s) | 新批量插值 (s) | 实测提速 | 最大绝对差 | 逐位相等 |
|---|---:|---:|---:|---:|---|
| quantile_cdf_values（300×19，n_grid 不适用） | 0.0026 | 0.0009 | **2.74×** | 0.0 | 是 |
| expected_abs_deviation_survival_integral（n_grid=2001） | 10.7047 | 0.0330 | **324.2×** | 0.0 | 是 |

- **为什么能提速上百倍且数字逐位不变**：旧 `E|X|` 对 2001 个积分网格点每个点都调用两次 `quantile_cdf_values`，每次内部又对 300 行逐行拼接节点并调用 1 次 `np.interp`（合计约 1.2 百万次 Python 层 `np.interp` 调用）。新版预先把每行 `[lo, sorted(q), hi]` 节点矩阵算一次，每行只调用 **1 次** `np.interp` 批量插值整个查询向量（`[z_grid, -z_grid]` 拼接），插值点的数学位置与舍入完全不变，因此结果与旧参考逐位（bit-exact）相等。

![cdf_vector 向量化性能基准](docs/images/cdf_vector_performance.png)

```bash
python scripts/export_cdf_vector_benchmark.py
python scripts/export_cdf_vector_benchmark.py --check
```
<!-- CDF_VECTOR_BENCHMARK_SECTION_END -->
