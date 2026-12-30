# Changelog

## [0.2.0] - 2026-12-30

- 修复外部验证目标时间特征提取在 pandas 3.1.2 下的兼容性问题：将已弃用的 `DatetimeIndex.dt.dayofyear` 统一改为官方等价属性 `DatetimeIndex.dt.day_of_year`，特征语义与外部验证结果保持不变。
- 同步包版本号至 0.2.0，保持全部公开数据来源登记、单元测试与基准指标口径不变。
