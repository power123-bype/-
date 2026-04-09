# 项目当前已完成内容说明

## 1. 文档用途
本文件用于准确记录截至当前为止，这个项目已经完成了哪些内容、生成了哪些产物、当前结果是什么、还存在哪些已知限制。  
用途是便于后续导出、汇报、整理毕业论文初稿和答辩材料。

## 2. 当前项目目标
当前项目的研究主线已经固定为：

`日前电价预测 -> 风险约束储能套利 -> 回测评估 -> 论文/答辩素材`

当前研究对象配置为：

- 市场区域：`DK_1`
- 目标列：`DK_1_price_day_ahead`
- 数据源：`data/raw/time_series_60min_singleindex.csv`
- 时间粒度：小时级
- 预测任务：生成次日 24 小时价格信号
- 研究目标：验证预测改进是否能转化为储能套利收益提升，而不仅仅是改善误差指标

## 2.1 任务定义
当前项目对应的论文任务可以概括为：

**先预测下一交易日的逐小时电价，再将预测价格作为电池储能系统的决策输入，在容量、功率、效率和 SOC 约束下制定充放电套利策略，最后使用真实价格对该策略进行回测，评估收益、波动和回撤表现。**

这意味着当前项目研究的不是单独的预测问题，也不是单独的储能调度问题，而是：

**“日前电价预测 + 风险约束电池套利 + 真实价格回测验证” 的完整闭环。**

## 3. 已经完成的整体框架
目前项目已经完成了一个可以从原始数据一路跑到结果表和论文笔记的端到端研究框架，包含以下 5 个固定步骤：

1. `prepare-data`
2. `build-features`
3. `train-forecast`
4. `run-backtest`
5. `make-report-assets`

这 5 个步骤已经接入统一 CLI，命令入口已经完成，可以独立运行。

## 4. 已完成的配置与实验口径
项目当前已经固定了研究配置，主要包括：

- 训练集时间：`2015-01-01` 到 `2018-12-31`
- 验证集时间：`2019-01-01` 到 `2019-12-31`
- 测试集时间：`2020-01-01` 到 `2020-06-30`
- 预测模型集合：
  - `naive_24h`
  - `naive_168h`
  - `linear_baseline`
  - `lightgbm_point`
  - `lightgbm_quantile`
- 回测策略集合：
  - `oracle`
  - `point_forecast`
  - `quantile_conservative`
- 电池参数：
  - 容量：`1.0 MWh`
  - 功率：`0.5 MW`
  - 充电效率：`0.95`
  - 放电效率：`0.95`
  - 初始 SOC：`0.5 MWh`
  - 终端 SOC 策略：等于初始 SOC

## 5. 已完成的数据准备部分
### 5.1 数据契约校验
已经实现原始 CSV 的字段和时间连续性校验，校验内容包括：

- 必需列是否存在
- UTC 时间戳是否连续
- 本地时间戳是否合法
- 数据文件是否为空

### 5.2 建模表生成
已经实现从原始数据中提取目标市场字段，并写出统一建模表：

- `data/processed/modeling_table.csv`

### 5.3 数据集切分
已经按时间窗口写出训练、验证、测试 3 个拆分文件：

- `data/processed/splits/train.csv`
- `data/processed/splits/validation.csv`
- `data/processed/splits/test.csv`

### 5.4 当前数据准备结果
根据 `data/processed/prepare_data_summary.json`，当前结果为：

- 总样本数：`48191`
- 训练集行数：`35064`
- 验证集行数：`8760`
- 测试集行数：`4367`
- 本地时间范围：`2015-01-01T00:00:00+01:00` 到 `2020-06-30T23:00:00+02:00`

当前统计到的缺失值数量为：

- `DK_1_price_day_ahead`：`14`
- `DK_1_load_forecast_entsoe_transparency`：`2`
- `DK_1_solar_generation_actual`：`5`
- `DK_1_wind_generation_actual`：`2`
- `DK_1_wind_onshore_generation_actual`：`2`
- `DK_1_wind_offshore_generation_actual`：`2`

## 6. 已完成的特征工程部分
### 6.1 特征体系
已经实现可用于预测的数据集构造，并明确区分：

- 预测时可安全使用的字段
- 仅用于分析、不能进入预测输入的字段

当前允许进入预测输入的原始安全字段只有：

- `DK_1_load_forecast_entsoe_transparency`

当前被明确排除出预测输入、仅作为分析字段保留的有：

- `DK_1_solar_generation_actual`
- `DK_1_wind_generation_actual`
- `DK_1_wind_onshore_generation_actual`
- `DK_1_wind_offshore_generation_actual`

### 6.2 已实现的特征种类
已经实现以下特征：

- 日历特征：
  - `hour_of_day`
  - `day_of_week`
  - `month_of_year`
  - `is_weekend`
- 滞后特征：
  - `target_lag_24h`
  - `target_lag_168h`
- 滚动统计特征：
  - `target_rolling_mean_24h`
  - `target_rolling_std_24h`
  - `target_rolling_mean_168h`
  - `target_rolling_std_168h`

### 6.3 已生成的特征产物
已经生成以下文件：

- `data/processed/features/feature_table.csv`
- `data/processed/features/forecast_dataset.csv`
- `data/processed/features/splits/train_features.csv`
- `data/processed/features/splits/validation_features.csv`
- `data/processed/features/splits/test_features.csv`
- `data/processed/features/feature_summary.json`

### 6.4 当前特征结果
根据 `data/processed/features/feature_summary.json`，当前结果为：

- 特征表总行数：`48191`
- 模型可用行数：`47001`
- 训练集特征样本数：`34214`
- 验证集特征样本数：`8590`
- 测试集特征样本数：`4197`

这意味着，数据准备和特征构造阶段已经跑通，并形成了可以直接送入预测模型的标准输入数据集。

## 7. 已完成的预测建模部分
### 7.1 已实现的模型集合
目前已经实现并产出结果的模型包括：

- `naive_24h`
- `naive_168h`
- `linear_baseline`
- `lightgbm_point`
- `lightgbm_quantile`

### 7.2 当前模型后端实现状态
需要特别说明的是，模型 ID 已经固定，但其中两个 LightGBM 名称对应的是回退实现，而不是真正安装了 LightGBM 后的原生训练：

- `lightgbm_point` 当前后端：`fallback_linear_regression`
- `lightgbm_quantile` 当前后端：`fallback_residual_quantile`

也就是说，当前项目已经完成了预测流程和预测产物，但模型层还属于“无外部依赖版本”的实现。

### 7.3 已生成的预测产物
已经生成：

- `data/processed/forecast/train_forecast_summary.json`
- `data/processed/forecast/naive_24h/predictions.csv`
- `data/processed/forecast/naive_24h/metrics.json`
- `data/processed/forecast/naive_168h/predictions.csv`
- `data/processed/forecast/naive_168h/metrics.json`
- `data/processed/forecast/linear_baseline/predictions.csv`
- `data/processed/forecast/linear_baseline/metrics.json`
- `data/processed/forecast/lightgbm_point/predictions.csv`
- `data/processed/forecast/lightgbm_point/metrics.json`
- `data/processed/forecast/lightgbm_quantile/predictions.csv`
- `data/processed/forecast/lightgbm_quantile/metrics.json`

### 7.4 当前预测结果快照
当前汇总表 `reports/tables/forecast_metrics_summary.csv` 显示：

测试集上：

- `lightgbm_quantile`：MAE=`6.650906674`，RMSE=`8.557070653`
- `lightgbm_point`：MAE=`6.698658227`，RMSE=`8.596253437`
- `linear_baseline`：MAE=`6.698658227`，RMSE=`8.596253437`
- `naive_24h`：MAE=`8.763435787`，RMSE=`12.30181941`
- `naive_168h`：MAE=`9.272470812`，RMSE=`12.47001391`

验证集上：

- `lightgbm_point`：MAE=`5.980552517`，RMSE=`8.70040856`
- `lightgbm_quantile`：MAE=`5.983450479`，RMSE=`8.701151081`
- `naive_24h`：MAE=`8.071029104`，RMSE=`12.69814505`
- `naive_168h`：MAE=`9.069302678`，RMSE=`13.72256036`

从目前结果看，预测层已经能够明显优于 naive 基线。

## 8. 已完成的储能回测部分
### 8.1 已实现的策略
当前已经实现 3 类固定策略：

- `oracle`
  - 使用真实价格做决策，作为上界参考
- `point_forecast`
  - 使用点预测价格做买卖决策
- `quantile_conservative`
  - 结合分位数预测做更保守的买卖决策

### 8.2 已实现的回测方式
目前已实现的回测口径为：

- 单市场
- 单电池
- 离线回测
- 单日 24 小时调度
- 终端 SOC 回到初始 SOC
- 纯 Python 动态规划求解

### 8.3 风险与参数分析
已经实现两类敏感性分析：

- 风险倍率敏感性：`0.0`、`0.5`、`1.0`、`1.5`
- 电池尺度敏感性：`0.5`、`1.0`、`2.0`

### 8.4 已生成的回测产物
已经生成：

- `data/processed/backtest/hourly_dispatch.csv`
- `data/processed/backtest/daily_strategy_results.csv`
- `data/processed/backtest/strategy_summary.csv`
- `data/processed/backtest/risk_sensitivity.csv`
- `data/processed/backtest/battery_sensitivity.csv`
- `data/processed/backtest/backtest_summary.json`

### 8.5 当前回测结果快照
根据 `data/processed/backtest/backtest_summary.json`：

- 调度记录总行数：`140184`
- 日度结果总行数：`5841`
- 策略汇总行数：`9`
- 风险敏感性行数：`4`
- 电池尺度敏感性行数：`3`
- 因非 24 小时日被跳过的天数：`18`

当前 `reports/tables/strategy_backtest_summary.csv` 显示：

测试集：

- `oracle`：总收益=`4621.0495`，平均日收益=`26.55775575`，最大回撤=`0`
- `point_forecast`：总收益=`2599.311`，平均日收益=`14.93856897`，最大回撤=`3.461`
- `quantile_conservative`：总收益=`402.9835`，平均日收益=`2.315997126`，最大回撤=`0.2875`

验证集：

- `oracle`：总收益=`10053.0995`
- `point_forecast`：总收益=`6096.052`
- `quantile_conservative`：总收益=`1076.586`

训练集：

- `oracle`：总收益=`30571.05`
- `point_forecast`：总收益=`19298.0635`
- `quantile_conservative`：总收益=`3314.56`

这说明回测层已经完整实现，并且已经产出可比较的策略结果。

## 9. 已完成的报告资产部分
### 9.1 已生成的表格
已经生成论文/答辩可直接使用的汇总表：

- `reports/tables/forecast_metrics_summary.csv`
- `reports/tables/forecast_ablation_summary.csv`
- `reports/tables/strategy_backtest_summary.csv`
- `reports/tables/risk_sensitivity_summary.csv`
- `reports/tables/battery_sensitivity_summary.csv`

### 9.2 已生成的文字材料
已经自动生成 3 份说明类文档：

- `reports/notes/thesis_outline.md`
- `reports/notes/defense_storyline.md`
- `reports/notes/chapter_notes.md`

这些文件已经能作为论文结构、答辩讲述顺序和章节写作的初始素材。

### 9.3 图表状态
当前已经预留 13 个图表文件名和输出路径，但尚未真正生成正式图片文件。  
这意味着表格和笔记部分已经完成，正式图表渲染还没有完成。

## 10. 已完成的测试与验证
当前项目已经包含测试目录 `tests/`，覆盖了以下部分：

- 配置加载
- 数据契约校验
- 数据准备
- 特征工程
- 预测流程
- 回测流程
- CLI 冒烟测试
- 报告资产生成

当前已执行测试结果：

- `10` 个测试全部通过
- 当前没有发现测试失败

这说明项目当前处于“能运行、能出结果、基础功能有验证”的状态。

## 11. 当前已经明确存在的问题和限制
### 11.1 市场描述存在文档错误
当前多处文档把 `DK_1` 写成“丹麦东部”，这是不准确的。  
严格来说：

- `DK_1` = 丹麦西部
- `DK_2` = 丹麦东部

这个问题主要影响论文文字表述和答辩中的市场背景准确性。

### 11.2 LightGBM 还不是真实 LightGBM
虽然模型 ID 中保留了 `lightgbm_point` 和 `lightgbm_quantile`，但当前实现仍是回退后端，而不是正式依赖 `lightgbm` 的训练版本。  
这会影响方法部分的严谨性和答辩时的模型说服力。

### 11.3 图表尚未完成
当前项目已经有表格和说明文字，但还没有正式图形输出。  
如果目标是毕业论文终稿和答辩，这部分后续必须补齐。

### 11.4 论文终稿尚未形成
当前已生成的是提纲、答辩主线和章节笔记，不是完整论文正文。  
因此项目目前属于“研究结果和材料骨架已具备，但终稿表达层未完成”的状态。

## 12. 当前状态总结
截至目前，这个项目已经完成了以下关键内容：

- 已完成固定市场 `DK_1` 的研究配置
- 已完成原始数据校验、建模表生成和训练/验证/测试拆分
- 已完成泄漏安全的特征构造
- 已完成 5 个预测模型的结果产出
- 已完成储能套利回测
- 已完成风险敏感性和电池尺度敏感性分析
- 已完成论文/答辩用汇总表生成
- 已完成论文提纲、答辩主线、章节笔记生成
- 已完成基础测试，当前测试全部通过

因此，项目已经不是概念阶段，而是已经形成了一个可以支持论文撰写和答辩准备的研究原型。  
但如果目标是毕业论文终稿和正式答辩，当前还需要继续补强模型真实性、图表输出、文字严谨性和最终论文表达。
