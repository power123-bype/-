# 技术架构说明

## 总体结构
项目当前由 6 条主链构成：

1. `build-master-data`
2. `audit-entsoe-coverage`
3. `prepare-data`
4. `build-features`
5. `train-forecast`
6. `run-backtest`
7. `make-report-assets`

目标是把“数据拉取、特征构建、价格预测、储能套利、结果汇总”组织成可复现实验闭环。

## 模块职责
- `src/power_trading_research/config`
  - 负责加载项目配置、路径解析和固定实验口径
- `src/power_trading_research/data/contracts.py`
  - 负责原始主数据集字段契约与时间连续性校验
- `src/power_trading_research/data/entsoe.py`
  - 负责 ENTSO-E 接口拉取、XML 解析与标准化输出
- `src/power_trading_research/data/master.py`
  - 负责 OPSD 基线标准化、ENTSO-E 增强数据整合、双源比较和最终主数据集生成
- `src/power_trading_research/data/pipeline.py`
  - 负责把最终主数据集切分为训练/验证/常态测试/压力测试
- `src/power_trading_research/features`
  - 负责泄漏安全特征注册与特征表生成
- `src/power_trading_research/forecast`
  - 负责基线模型、线性基线和 LightGBM 预测训练与评估
- `src/power_trading_research/backtest`
  - 负责电池套利回测、风险敏感性和电池尺度敏感性分析
- `src/power_trading_research/analysis`
  - 负责汇总实验表格和论文笔记
- `src/power_trading_research/viz`
  - 负责图表资产命名约定
- `src/power_trading_research/cli.py`
  - 负责统一命令入口

## 关键调用关系
- `build-master-data`
  - `master.py` 调用 `entsoe.py` 拉 ENTSO-E
  - 同时读取 OPSD 宽表
  - 输出基线版、增强版、主数据集与比较报告
- `prepare-data`
  - 读取 `dk1_master_dataset.csv`
  - 调用 `contracts.py` 做契约校验
  - 输出建模表与 split 文件
- `build-features`
  - 读取建模表
  - 根据配置中的 `forecast_safe_columns` 生成预测输入表
- `train-forecast`
  - 读取 `forecast_dataset.csv`
  - 训练 naive / linear / LightGBM 模型
  - 输出预测文件与指标文件
- `run-backtest`
  - 读取 point forecast 与 quantile forecast
  - 生成逐小时调度和逐日收益
  - 加入电池衰减成本约束
- `make-report-assets`
  - 读取预测指标和回测结果
  - 输出汇总表与论文笔记

## 当前关键设计决定
- 双源主数据集采用“ENTSO-E 优先、OPSD 补缺”的字段级合并策略
- 正式预测输入固定为：
  - `负荷预测`
  - `太阳能 forecast`
  - `总风电 forecast`
- 评估体系固定为：
  - `train`
  - `validation`
  - `test`（常态测试）
  - `stress_test`（压力测试）
- 回测目标函数已加入 `degradation_cost_eur_per_mwh`
- `lightgbm_point` 和 `lightgbm_quantile` 优先使用真实 LightGBM；依赖缺失时才允许 fallback

## 当前已知边界
- 图表渲染仍是后续工作，当前仅固定图表文件名
- 报告资产生成逻辑已可运行，但论文最终表达仍需人工整理和收口
