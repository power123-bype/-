# 切换研究市场到 `DK_1` 的完整调整计划

## Summary
- 保留当前已下载的 OPSD `time_series_60min_singleindex.csv`，不切换到新数据源。
- 正式将研究对象从 `DE_LU` 改为 `DK_1`，原因是 `DK_1` 在当前文件中从 `2015-01-01` 到 `2020-10-01` 的价格、负荷预测、风电、光伏字段几乎全程可用，更符合原始研究设计。
- 保留现有项目主线不变：`日前电价预测 -> 风险约束储能套利 -> 回测评估 -> 论文/答辩素材`。
- 保留当前“纯 Python 闭环”路线，不新增外部依赖；实现重点放在端到端研究产物，而不是依赖堆叠。

## Key Changes
- 配置中心改为 `DK_1` 口径：
  - `zone = "DK_1"`
  - `target_column = "DK_1_price_day_ahead"`
  - `load_forecast_column = "DK_1_load_forecast_entsoe_transparency"`
  - 分析字段统一改为 `DK_1_*`
- 文档与计划统一改写：
  - README、PLAN、配置、测试全部改成 `DK_1`
  - 研究背景改为丹麦东部单市场研究
  - 不再保留候选市场的开放项
- 时间切分保留原计划：
  - 训练集 `2015-01-01` 至 `2018-12-31`
  - 验证集 `2019-01-01` 至 `2019-12-31`
  - 测试集 `2020-01-01` 至 `2020-06-30`
- 端到端产物范围固定为：
  - 数据准备
  - 泄漏安全特征生成
  - 五个固定模型的预测产物
  - 三种固定策略的储能回测
  - 论文/答辩用汇总表与笔记

## Implementation Changes
- 已完成市场切换：
  - 更新 `configs/project.toml`
  - 更新 README 与 PLAN 的市场叙事和字段名
  - 更新测试模板与断言
- 已完成预测层：
  - `prepare-data`、`build-features`、`train-forecast` 可直接产出固定目录结构和模型结果
- 本轮新增完成：
  - `run-backtest` 实现单日储能套利回测
  - 固定三类策略：`oracle`、`point_forecast`、`quantile_conservative`
  - 生成逐小时调度、逐日收益、策略汇总、风险敏感性、电池尺度敏感性
  - `make-report-assets` 生成预测指标汇总表、策略回测汇总表和论文笔记

## Test Plan
- 配置测试：
  - 默认配置加载后市场必须是 `DK_1`
  - 目标列、负荷预测列和分析字段必须全部指向 `DK_1_*`
- 数据层测试：
  - `prepare-data` 能写出 `DK_1` 建模表和 train/validation/test 拆分
- 特征与预测层测试：
  - `build-features` 生成的预测输入中不包含 `*_actual` 泄漏字段
  - `train-forecast` 能对五个固定模型 ID 全部产出预测文件和指标文件
- 回测层测试：
  - `run-backtest` 输出逐日结果、收益指标和敏感性表
  - `oracle`、`point_forecast`、`quantile_conservative` 都能生成可比较产物
- 报告层测试：
  - `make-report-assets` 输出固定表格与笔记文件
- 回归验收：
  - 全量测试通过
  - 用真实 `DK_1` 数据能跑完整条命令链

## Assumptions
- 不切换到 ENTSO-E、SMARD 等新数据源，当前版本只使用已下载的 OPSD 文件。
- 默认正式市场锁定为 `DK_1`，不再保留 `DK_2` 或 `GB_GBN` 作为并行候选。
- 当前环境仍不安装 `numpy`、`pandas`、`lightgbm`、`scipy`、`cvxpy`、`pulp`。
- `lightgbm_point` 与 `lightgbm_quantile` 继续保留固定模型 ID，但在当前环境下使用无依赖回退后端。
- 图表文件名已固定，正式图像渲染可在后续可视化阶段继续补充。