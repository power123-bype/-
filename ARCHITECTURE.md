# 技术架构说明

## 总体结构
项目当前由 6 条主链构成：

1. `build-master-data`
2. `audit-entsoe-coverage`
3. `prepare-data`
4. `build-features`
5. `train-forecast`
6. `run-backtest`
7. `run-degradation-sensitivity`
8. `run-thesis-core-eval`
9. `run-thesis-gap-diagnosis`
10. `make-report-assets`

目标是把“数据拉取、特征构建、价格预测、储能套利、结果汇总”组织成可复现实验闭环。

## 模块职责
- `src/power_trading_research/config`
  - 负责加载项目配置、路径解析、固定实验口径与 validation 选参网格
- `src/power_trading_research/data/contracts.py`
  - 负责原始主数据集字段契约与时间连续性校验
- `src/power_trading_research/data/entsoe.py`
  - 负责 ENTSO-E 接口拉取、XML 解析与标准化输出
- `src/power_trading_research/data/master.py`
  - 负责 OPSD 基线标准化、ENTSO-E 增强数据整合、双源比较和最终主数据集生成
- `src/power_trading_research/data/pipeline.py`
  - 负责把最终主数据集切分为训练/验证/常态测试/压力测试
- `src/power_trading_research/features`
  - 负责泄漏安全特征注册与特征表生成，包括 lag / rolling / ramp / 周期编码 / 前一日形状特征
- `src/power_trading_research/forecast`
  - 负责基线模型、线性基线和 LightGBM 预测训练、validation 选参与交易相关预测指标评估
- `src/power_trading_research/backtest`
  - 负责电池套利回测、validation 策略选参、deployable 策略选择、风险敏感性和电池尺度敏感性分析
- `src/power_trading_research/degradation.py`
  - 负责统一 degradation 口径解析、手动/ CAPEX 派生系数换算，以及 backtest/forecast 共用的成本计算
- `src/power_trading_research/analysis`
  - 负责汇总实验表格、deployable 策略对比表、degradation sensitivity note、论文笔记和 `stress_test` 脆弱性诊断 note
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
  - 根据配置中的 `forecast_safe_columns` 与特征网格生成预测输入表
- `train-forecast`
  - 读取 `forecast_dataset.csv`
  - 训练 naive / linear / LightGBM 模型
  - 用 `validation` 做固定小网格选参与 early stopping
  - 输出预测文件、误差指标和交易相关预测指标
- `run-backtest`
  - 读取 point forecast 与 quantile forecast
  - 先在 `validation` 上为 `quantile_conservative` 和 `spread_threshold` 选择参数
  - 固定 deployable 参数后生成逐小时调度和逐日收益
  - 加入可切换的 degradation accounting（`discharge_only` / `both_side_throughput`）并输出 resolved cost 元数据
- `run-degradation-sensitivity`
  - 复用正式 backtest 内核，对 thesis base case / conservative case / no-degradation upper bound 做独立重跑和汇总
- `run-thesis-core-eval`
  - 复用 backtest 内部选择与评估逻辑，但压缩 opportunity 网格
  - 目标是在 full backtest 太慢时，先给 thesis 主情景一个可落盘、可比较的轻量结果
- `run-thesis-gap-diagnosis`
  - 在固定 thesis base case 与 upper bound 下，输出 split 级 gap 分解
  - 重点比较利润、throughput、交易天数和低价窗口利用率
- `make-report-assets`
  - 读取预测指标和回测结果
  - 输出汇总表、deployable 策略表、论文笔记，以及面向 `stress_test` 的脆弱性诊断 note

## 当前关键设计决定
- 双源主数据集采用“ENTSO-E 优先、OPSD 补缺”的字段级合并策略
- 正式预测输入固定为：
  - `负荷预测`
  - `太阳能 forecast`
  - `总风电 forecast`
- 特征层固定采用“外生 forecast + 多尺度历史价格 + ramp + 周期编码 + 前一日形状”的无泄漏设计
- 评估体系固定为：
  - `train`
  - `validation`
  - `test`（常态测试）
  - `stress_test`（压力测试）
- 回测目标函数已加入可切换 `degradation_accounting_mode`
- `lightgbm_point` 和 `lightgbm_quantile` 优先使用真实 LightGBM，并通过 validation 小网格选参；依赖缺失时才允许 fallback
- 当前默认论文主口径为 `discharge_only + 15 EUR/MWh`
- 保守情景保留 `both_side_throughput + 25 EUR/MWh`
- 当前已新增 `run-thesis-core-eval` 作为 thesis 阶段快速比较 harness
- 当前已新增 `run-thesis-gap-diagnosis` 作为 thesis 阶段的 upper-bound gap harness
- 当前轻量结果显示：`discharge_only + 15 EUR/MWh` 明显优于 `both_side_throughput + 25 EUR/MWh`
- 当前 gap 诊断显示：主导短板更像 qualified trading frequency 不足，而不是单纯 missed low-price hours
- deployable 策略仍在 validation 固定参数后再做 out-of-sample 评估

## 当前已知边界
- 图表渲染仍是后续工作，当前仅固定图表文件名
- 报告资产生成逻辑已可运行，但论文最终表达仍需人工整理和收口
