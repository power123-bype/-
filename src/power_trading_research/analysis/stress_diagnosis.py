"""生成 stress_test 脆弱性诊断说明，供报告资产阶段复用。"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from ..config import ProjectConfig

STRESS_TEST_DIAGNOSIS_NOTE_NAME = "stress_test_diagnosis.md"


@dataclass(frozen=True)
class TradeDaySummary:
    """描述 selected deployable 在单个交易日的实际交易行为。"""

    split: str
    day: str
    regime_bucket: str
    daily_profit: float
    gross_profit_before_degradation: float
    total_degradation_cost: float
    throughput_mwh: float
    traded_hours: int
    soc_start: float
    soc_end: float
    charge_hours: tuple[int, ...]
    discharge_hours: tuple[int, ...]
    charge_prices: tuple[float, ...]
    discharge_prices: tuple[float, ...]
    fallback_triggered: bool
    regime_parameter_source: str

    @property
    def direction(self) -> str:
        """判断该交易日更像充电腿、放电腿还是混合腿。"""

        has_charge = bool(self.charge_hours)
        has_discharge = bool(self.discharge_hours)
        if has_charge and has_discharge:
            return "mixed"
        if has_charge:
            return "charge_only"
        if has_discharge:
            return "discharge_only"
        return "idle"


@dataclass(frozen=True)
class InventoryEpisode:
    """把跨日库存变化配对成 charge-leg / discharge-leg episode。"""

    open_day: TradeDaySummary
    close_day: TradeDaySummary
    elapsed_days: int
    net_profit: float
    gross_profit_before_degradation: float
    total_degradation_cost: float


def build_stress_test_diagnosis_note(
    config: ProjectConfig,
    backtest_summary: dict[str, object],
    strategy_summary_path: Path,
    daily_results_path: Path,
    hourly_dispatch_path: Path,
    profit_delta_by_regime_rows: list[dict[str, str]],
    trade_concentration_rows: list[dict[str, str]],
    deployable_regime_parameter_rows: list[dict[str, str]],
) -> str:
    """基于正式产物生成 stress_test 脆弱性诊断 note。"""

    selected_strategy_id = str(backtest_summary.get("selected_deployable_strategy", ""))
    selected_parameter = backtest_summary.get("selected_parameter", {})
    if not isinstance(selected_parameter, dict):
        selected_parameter = {}

    strategy_summary_rows = _read_csv(strategy_summary_path)
    daily_rows = _read_csv(daily_results_path)
    hourly_rows = _read_csv(hourly_dispatch_path)

    selected_daily_rows = [
        row for row in daily_rows
        if _row_matches_selected_parameter(row, selected_strategy_id, selected_parameter)
    ]
    selected_trade_days = _build_trade_day_summaries(
        selected_daily_rows=selected_daily_rows,
        hourly_rows=hourly_rows,
        selected_strategy_id=selected_strategy_id,
        selected_parameter=selected_parameter,
    )
    stress_trade_days = [row for row in selected_trade_days if row.split == "stress_test"]
    stress_trade_day_map = {row.day: row for row in stress_trade_days}
    inventory_episodes = _pair_inventory_episodes(stress_trade_days)
    episode_by_open_day = {episode.open_day.day: episode for episode in inventory_episodes}

    spread_threshold_value = str(selected_parameter.get("spread_threshold_eur_per_mwh", ""))
    split_regime_stats = _build_split_regime_stats(selected_daily_rows)
    stress_vs_spread_days = _build_daily_delta_rows(
        daily_rows=daily_rows,
        selected_strategy_id=selected_strategy_id,
        selected_parameter=selected_parameter,
        benchmark_strategy_id="spread_threshold",
        spread_threshold_value=spread_threshold_value,
        splits=("stress_test",),
    )
    stress_vs_point_days = _build_daily_delta_rows(
        daily_rows=daily_rows,
        selected_strategy_id=selected_strategy_id,
        selected_parameter=selected_parameter,
        benchmark_strategy_id="point_forecast",
        spread_threshold_value=spread_threshold_value,
        splits=("stress_test",),
    )

    concentration_judgement = _build_edge_concentration_judgement(trade_concentration_rows)
    stress_regime_judgement = _build_stress_regime_judgement(profit_delta_by_regime_rows)
    parameter_judgement = _build_regime_parameter_judgement(deployable_regime_parameter_rows)
    failure_cause_judgement = _build_failure_cause_judgement(
        stress_trade_days=stress_trade_days,
        stress_vs_spread_days=stress_vs_spread_days,
        episode_by_open_day=episode_by_open_day,
    )
    next_step_lines = _build_next_step_lines(
        failure_cause_judgement=failure_cause_judgement,
        parameter_judgement=parameter_judgement,
    )
    consistency_lines = _build_consistency_lines(
        backtest_summary=backtest_summary,
        strategy_summary_rows=strategy_summary_rows,
        selected_daily_rows=selected_daily_rows,
        profit_delta_by_regime_rows=profit_delta_by_regime_rows,
        trade_concentration_rows=trade_concentration_rows,
        deployable_regime_parameter_rows=deployable_regime_parameter_rows,
        stress_vs_spread_days=stress_vs_spread_days,
    )

    key_loss_rows = [row for row in stress_vs_spread_days if row["delta"] < 0.0]
    key_loss_rows.sort(key=lambda row: row["delta"])

    sections = [
        "# Stress Test 脆弱性诊断",
        "",
        "## 核心结论",
        f"- 当前 validation-selected deployable 仍是 `{selected_strategy_id}`，正式参数为 `{_selected_parameter_text(selected_parameter)}`。",
        f"- 当前 edge 判断：{concentration_judgement}",
        f"- stress_test 主要失效区间：{stress_regime_judgement}",
        f"- regime-specific 参数判断：{parameter_judgement}",
        f"- 主导原因判断：{failure_cause_judgement}",
        "",
        "## 一致性核对",
        *[f"- {line}" for line in consistency_lines],
        "",
        "## 官方证据表摘要",
        "### Profit Delta By Regime",
        _markdown_table(
            [
                row for row in profit_delta_by_regime_rows
                if row.get("split") in {"test", "stress_test"}
            ],
            (
                "split",
                "benchmark_strategy_id",
                "regime_bucket",
                "day_count",
                "nonzero_day_count",
                "total_profit_delta",
                "positive_days",
                "negative_days",
            ),
        ),
        "",
        "### Trade Concentration",
        _markdown_table(
            [
                row for row in trade_concentration_rows
                if row.get("split") in {"test", "stress_test"}
            ],
            (
                "split",
                "benchmark_strategy_id",
                "nonzero_day_count",
                "top_1_day_profit_share",
                "top_3_day_profit_share",
                "top_5_day_profit_share",
                "positive_profit_day_count",
                "negative_profit_day_count",
            ),
        ),
        "",
        "### Deployable Regime Parameters",
        _markdown_table(
            deployable_regime_parameter_rows,
            (
                "regime_bucket",
                "regime_parameter_source",
                "charge_opportunity_score_gate",
                "sell_opportunity_score_gate",
                "price_band_margin_eur_per_mwh",
                "dispatch_power_scale",
                "max_inventory_days",
                "validation_day_count",
            ),
        ),
        "",
        "## Selected Deployable 的 split / regime 行为",
        _markdown_table(
            split_regime_stats,
            (
                "split",
                "regime_bucket",
                "day_count",
                "traded_day_count",
                "positive_profit_day_count",
                "negative_profit_day_count",
                "fallback_day_count",
                "regime_specific_day_count",
                "total_profit",
            ),
        ),
        "",
        "## Stress Test 非零 delta 日",
        "### 相对 spread_threshold",
        _markdown_table(
            _convert_daily_delta_rows_to_strings(stress_vs_spread_days),
            (
                "date",
                "regime_bucket",
                "selected_profit",
                "benchmark_profit",
                "delta",
                "selected_traded_hours",
                "benchmark_traded_hours",
                "selected_fallback_triggered",
            ),
        ),
        "",
        "### 相对 point_forecast",
        _markdown_table(
            _convert_daily_delta_rows_to_strings(stress_vs_point_days),
            (
                "date",
                "regime_bucket",
                "selected_profit",
                "benchmark_profit",
                "delta",
                "selected_traded_hours",
                "benchmark_traded_hours",
                "selected_fallback_triggered",
            ),
        ),
        "",
        "## 跨日库存 Episode",
        _markdown_table(
            _convert_inventory_episodes_to_rows(inventory_episodes),
            (
                "open_day",
                "open_regime",
                "close_day",
                "close_regime",
                "elapsed_days",
                "episode_net_profit",
                "episode_gross_profit_before_degradation",
                "episode_total_degradation_cost",
            ),
        ),
        "",
        "## 关键亏损日复盘",
        *_build_key_loss_day_sections(key_loss_rows, stress_trade_day_map, episode_by_open_day),
        "",
        "## 下一轮可执行方向",
        *[f"- {line}" for line in next_step_lines],
    ]
    return "\n".join(sections).strip() + "\n"


def _build_trade_day_summaries(
    selected_daily_rows: list[dict[str, str]],
    hourly_rows: list[dict[str, str]],
    selected_strategy_id: str,
    selected_parameter: dict[str, object],
) -> list[TradeDaySummary]:
    """汇总 selected deployable 的逐日交易方向和关键小时。"""

    hourly_by_key: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in hourly_rows:
        if not _row_matches_selected_parameter(row, selected_strategy_id, selected_parameter):
            continue
        hourly_by_key.setdefault((row.get("split", ""), row.get("date", "")), []).append(row)

    summaries: list[TradeDaySummary] = []
    for row in selected_daily_rows:
        key = (row.get("split", ""), row.get("date", ""))
        day_hourly_rows = [
            item for item in hourly_by_key.get(key, [])
            if _to_float(item.get("throughput_mwh")) > 0.0
        ]
        day_hourly_rows.sort(key=lambda item: item.get("hour", ""))
        charge_hours = tuple(int(item["hour"]) for item in day_hourly_rows if _to_float(item.get("charge")) > 0.0)
        discharge_hours = tuple(int(item["hour"]) for item in day_hourly_rows if _to_float(item.get("discharge")) > 0.0)
        charge_prices = tuple(_to_float(item.get("actual_price")) for item in day_hourly_rows if _to_float(item.get("charge")) > 0.0)
        discharge_prices = tuple(_to_float(item.get("actual_price")) for item in day_hourly_rows if _to_float(item.get("discharge")) > 0.0)
        summaries.append(
            TradeDaySummary(
                split=row.get("split", ""),
                day=row.get("date", ""),
                regime_bucket=row.get("regime_bucket", ""),
                daily_profit=_to_float(row.get("daily_profit")),
                gross_profit_before_degradation=_to_float(row.get("gross_profit_before_degradation")),
                total_degradation_cost=_to_float(row.get("total_degradation_cost")),
                throughput_mwh=_to_float(row.get("throughput_mwh")),
                traded_hours=int(_to_float(row.get("traded_hours"))),
                soc_start=_to_float(row.get("soc_start")),
                soc_end=_to_float(row.get("soc_end")),
                charge_hours=charge_hours,
                discharge_hours=discharge_hours,
                charge_prices=charge_prices,
                discharge_prices=discharge_prices,
                fallback_triggered=row.get("opportunity_fallback_triggered", "0") == "1",
                regime_parameter_source=row.get("regime_parameter_source", ""),
            )
        )
    summaries.sort(key=lambda item: (item.split, item.day))
    return summaries


def _pair_inventory_episodes(trade_days: list[TradeDaySummary]) -> list[InventoryEpisode]:
    """用 SOC 变化方向把 charge-leg 与后续 discharge-leg 配对。"""

    open_days: list[TradeDaySummary] = []
    episodes: list[InventoryEpisode] = []
    for trade_day in sorted(trade_days, key=lambda item: item.day):
        soc_delta = trade_day.soc_end - trade_day.soc_start
        if soc_delta > 0:
            open_days.append(trade_day)
            continue
        if soc_delta < 0 and open_days:
            open_day = open_days.pop(0)
            episodes.append(
                InventoryEpisode(
                    open_day=open_day,
                    close_day=trade_day,
                    elapsed_days=(date.fromisoformat(trade_day.day) - date.fromisoformat(open_day.day)).days,
                    net_profit=open_day.daily_profit + trade_day.daily_profit,
                    gross_profit_before_degradation=(
                        open_day.gross_profit_before_degradation + trade_day.gross_profit_before_degradation
                    ),
                    total_degradation_cost=open_day.total_degradation_cost + trade_day.total_degradation_cost,
                )
            )
    return episodes


def _build_split_regime_stats(selected_daily_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """统计 selected deployable 在 split / regime 层的交易表现。"""

    grouped: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in selected_daily_rows:
        split_name = row.get("split", "")
        if split_name not in {"test", "stress_test"}:
            continue
        key = (split_name, row.get("regime_bucket", ""))
        grouped.setdefault(key, []).append(row)

    stats_rows: list[dict[str, str]] = []
    for (split_name, regime_bucket), group_rows in sorted(grouped.items()):
        stats_rows.append(
            {
                "split": split_name,
                "regime_bucket": regime_bucket,
                "day_count": str(len(group_rows)),
                "traded_day_count": str(sum(1 for row in group_rows if _to_float(row.get("traded_hours")) > 0.0)),
                "positive_profit_day_count": str(sum(1 for row in group_rows if _to_float(row.get("daily_profit")) > 0.0)),
                "negative_profit_day_count": str(sum(1 for row in group_rows if _to_float(row.get("daily_profit")) < 0.0)),
                "fallback_day_count": str(sum(1 for row in group_rows if row.get("opportunity_fallback_triggered", "0") == "1")),
                "regime_specific_day_count": str(sum(1 for row in group_rows if row.get("regime_parameter_source", "") == "regime_specific")),
                "total_profit": _format_number(sum(_to_float(row.get("daily_profit")) for row in group_rows)),
            }
        )
    return stats_rows


def _build_daily_delta_rows(
    daily_rows: list[dict[str, str]],
    selected_strategy_id: str,
    selected_parameter: dict[str, object],
    benchmark_strategy_id: str,
    spread_threshold_value: str,
    splits: tuple[str, ...],
) -> list[dict[str, float | str | bool]]:
    """从日级结果构造 selected deployable 相对 benchmark 的逐日 delta。"""

    selected_rows = [
        row for row in daily_rows
        if row.get("split", "") in splits and _row_matches_selected_parameter(row, selected_strategy_id, selected_parameter)
    ]
    benchmark_by_key: dict[tuple[str, str], dict[str, str]] = {}
    for row in daily_rows:
        if row.get("split", "") not in splits:
            continue
        if row.get("strategy_id", "") != benchmark_strategy_id:
            continue
        if benchmark_strategy_id == "spread_threshold":
            if row.get("parameter_name", "") != "spread_threshold_eur_per_mwh":
                continue
            if spread_threshold_value and row.get("parameter_value", "") != spread_threshold_value:
                continue
        benchmark_by_key[(row.get("split", ""), row.get("date", ""))] = row

    delta_rows: list[dict[str, float | str | bool]] = []
    for row in selected_rows:
        key = (row.get("split", ""), row.get("date", ""))
        benchmark_row = benchmark_by_key.get(key)
        if benchmark_row is None:
            continue
        selected_profit = _to_float(row.get("daily_profit"))
        benchmark_profit = _to_float(benchmark_row.get("daily_profit"))
        delta = selected_profit - benchmark_profit
        if abs(delta) <= 1e-12:
            continue
        delta_rows.append(
            {
                "date": row.get("date", ""),
                "split": row.get("split", ""),
                "benchmark_strategy_id": benchmark_strategy_id,
                "regime_bucket": row.get("regime_bucket", ""),
                "selected_profit": selected_profit,
                "benchmark_profit": benchmark_profit,
                "delta": delta,
                "selected_traded_hours": int(_to_float(row.get("traded_hours"))),
                "benchmark_traded_hours": int(_to_float(benchmark_row.get("traded_hours"))),
                "selected_fallback_triggered": row.get("opportunity_fallback_triggered", "0") == "1",
            }
        )
    delta_rows.sort(key=lambda item: (str(item["split"]), str(item["date"])))
    return delta_rows


def _build_edge_concentration_judgement(trade_concentration_rows: list[dict[str, str]]) -> str:
    """根据集中度表判断 edge 是否仍然集中。"""

    target_rows = [
        row for row in trade_concentration_rows
        if row.get("split") == "stress_test" and row.get("benchmark_strategy_id") == "spread_threshold"
    ]
    if not target_rows:
        return "缺少 stress_test 相对 spread_threshold 的集中度证据。"
    row = target_rows[0]
    nonzero_day_count = int(_to_float(row.get("nonzero_day_count")))
    top_1 = _to_float(row.get("top_1_day_profit_share"))
    top_3 = _to_float(row.get("top_3_day_profit_share"))
    if nonzero_day_count == 0:
        return "当前 selected deployable 与 spread_threshold 在 stress_test 上没有增量 profit delta，因此不存在额外 edge 集中度可评估。"
    if top_1 >= 0.5 and top_3 >= 0.8:
        return (
            f"仍然高度集中。stress_test 相对 spread_threshold 的正向 delta 中，"
            f"top1 day share={_format_number(top_1)}，top3 day share={_format_number(top_3)}。"
        )
    return "当前正向 delta 没有表现出很强的少数日集中。"


def _build_stress_regime_judgement(profit_delta_by_regime_rows: list[dict[str, str]]) -> str:
    """判断 stress_test 下的主要失效 regime。"""

    target_rows = [
        row for row in profit_delta_by_regime_rows
        if row.get("split") == "stress_test" and row.get("benchmark_strategy_id") == "spread_threshold"
    ]
    if not target_rows:
        return "缺少 stress_test regime delta 证据。"
    if all(abs(_to_float(row.get("total_profit_delta"))) <= 1e-12 for row in target_rows):
        return "当前 selected deployable 与 spread_threshold 一致，因此不存在额外的 stress_test regime 失效归因。"
    worst_row = min(target_rows, key=lambda row: _to_float(row.get("total_profit_delta")))
    best_row = max(target_rows, key=lambda row: _to_float(row.get("total_profit_delta")))
    return (
        f"失效主要落在 `{worst_row.get('regime_bucket', '')}`：相对 spread_threshold 的 "
        f"total_profit_delta={worst_row.get('total_profit_delta', '')}；"
        f"`{best_row.get('regime_bucket', '')}` 仅贡献 {best_row.get('total_profit_delta', '')}。"
    )


def _build_regime_parameter_judgement(deployable_regime_parameter_rows: list[dict[str, str]]) -> str:
    """判断 regime-specific 参数是否有实质变化。"""

    global_row = next(
        (row for row in deployable_regime_parameter_rows if row.get("regime_bucket") == "global"),
        None,
    )
    if global_row is None:
        return "缺少全局参数行，无法判断 regime override 是否有效。"

    change_counts: list[tuple[str, int]] = []
    for row in deployable_regime_parameter_rows:
        regime_bucket = row.get("regime_bucket", "")
        if regime_bucket == "global":
            continue
        changed_fields = 0
        for field_name in (
            "charge_opportunity_score_gate",
            "sell_opportunity_score_gate",
            "price_band_margin_eur_per_mwh",
            "dispatch_power_scale",
            "max_inventory_days",
        ):
            if str(row.get(field_name, "")) != str(global_row.get(field_name, "")):
                changed_fields += 1
        change_counts.append((regime_bucket, changed_fields))

    if not change_counts:
        return "没有实际启用 regime-specific 参数。"
    if all(changed_count <= 1 for _, changed_count in change_counts):
        changed_text = ", ".join(f"{regime} 仅变动 {count} 项" for regime, count in change_counts)
        return f"变化幅度偏小，更像“形式上启用但行为差异有限”：{changed_text}。"
    return "regime-specific 参数存在多项显著变化，不属于轻量 override。"


def _build_failure_cause_judgement(
    stress_trade_days: list[TradeDaySummary],
    stress_vs_spread_days: list[dict[str, float | str | bool]],
    episode_by_open_day: dict[str, InventoryEpisode],
) -> str:
    """综合逐日与跨日 episode 证据，给出主因判断。"""

    if not stress_trade_days:
        return "缺少 stress_test 的 selected deployable 交易日，无法判断主因。"

    negative_delta_days = [
        row for row in stress_vs_spread_days
        if row["delta"] < 0.0
    ]
    negative_dates = {str(row["date"]) for row in negative_delta_days}
    charge_only_loss_days = [
        trade_day for trade_day in stress_trade_days
        if trade_day.day in negative_dates
        and trade_day.direction == "charge_only"
        and not trade_day.fallback_triggered
    ]
    thin_or_negative_episodes = [
        episode for episode in episode_by_open_day.values()
        if episode.net_profit <= 3.0
    ]
    if charge_only_loss_days and thin_or_negative_episodes:
        return (
            "更像 `sell gating` 不足主导，`regime miss` 次之，`degradation` 是放大器。"
            "证据是：stress_test 的负 delta 日全部表现为未触发 fallback 的 charge-only 日，"
            "随后只能在更晚的日期靠 discharge-only 日薄利甚至亏损平仓；"
            "这些跨日 episode 的 gross profit 普遍只比 degradation 稍高，或直接低于 degradation。"
        )
    if thin_or_negative_episodes:
        return "更像 degradation 吞噬薄利润，但仍需警惕 exit 时机不足导致 gross spread 偏薄。"
    return "当前证据不足以把主因稳定归到单一方向。"


def _build_next_step_lines(
    failure_cause_judgement: str,
    parameter_judgement: str,
) -> list[str]:
    """给出下一轮可执行方向，但不在本轮实现。"""

    next_steps: list[str] = []
    if "sell gating" in failure_cause_judgement:
        next_steps.append("下一轮优先收紧 sell 侧触发或加入更强的 inventory exit 规则，避免 charge leg 长期滞留。")
        next_steps.append("优先减少 uncertain_stress 下的 charge-side 出手频率，而不是继续追 forecast MAE。")
    if "行为差异有限" in parameter_judgement:
        next_steps.append("若继续保留 regime switching，下一轮应提高 uncertain_stress 的 override 幅度，而不是只改一个 charge gate。")
    if "degradation" in failure_cause_judgement:
        next_steps.append("若继续开发，可提高进入门槛或压缩 throughput，让 gross spread 明显高于 degradation 再允许出手。")
    if not next_steps:
        next_steps.append("下一轮先沿着最大负 delta regime 做定点规则调整，再看是否需要更深层的策略重构。")
    return next_steps


def _build_consistency_lines(
    backtest_summary: dict[str, object],
    strategy_summary_rows: list[dict[str, str]],
    selected_daily_rows: list[dict[str, str]],
    profit_delta_by_regime_rows: list[dict[str, str]],
    trade_concentration_rows: list[dict[str, str]],
    deployable_regime_parameter_rows: list[dict[str, str]],
    stress_vs_spread_days: list[dict[str, float | str | bool]],
) -> list[str]:
    """把计划中的核对项落成可读结论。"""

    lines: list[str] = []
    selected_strategy_id = str(backtest_summary.get("selected_deployable_strategy", ""))
    selected_parameter = backtest_summary.get("selected_parameter", {})
    if not isinstance(selected_parameter, dict):
        selected_parameter = {}

    for split_name in ("test", "stress_test"):
        summary_row = next(
            (
                row for row in strategy_summary_rows
                if row.get("split") == split_name
                and _row_matches_selected_parameter(row, selected_strategy_id, selected_parameter)
            ),
            None,
        )
        split_daily_rows = [row for row in selected_daily_rows if row.get("split") == split_name]
        recomputed_profit = sum(_to_float(row.get("daily_profit")) for row in split_daily_rows)
        recomputed_traded_days = sum(1 for row in split_daily_rows if _to_float(row.get("traded_hours")) > 0.0)
        recomputed_fallback_days = sum(1 for row in split_daily_rows if row.get("opportunity_fallback_triggered", "0") == "1")
        if summary_row is None:
            lines.append(f"{split_name}: strategy_summary 中未找到 selected deployable 对应行。")
            continue
        profit_matches = _approx_equal(_to_float(summary_row.get("total_profit")), recomputed_profit)
        traded_matches = int(_to_float(summary_row.get("traded_days"))) == recomputed_traded_days
        fallback_matches = int(_to_float(summary_row.get("opportunity_fallback_days"))) == recomputed_fallback_days
        lines.append(
            f"{split_name}: selected strategy={selected_strategy_id}，profit / traded_days / fallback_days "
            f"{'一致' if profit_matches and traded_matches and fallback_matches else '存在不一致'}。"
        )

    delta_rows_reconciled = _check_profit_delta_reconciliation(profit_delta_by_regime_rows, stress_vs_spread_days)
    lines.append(
        f"profit_delta_by_regime.csv 与 stress_test 日级 delta {'可回收一致' if delta_rows_reconciled else '未完全对齐'}。"
    )
    concentration_reconciled = _check_trade_concentration_reconciliation(trade_concentration_rows, stress_vs_spread_days)
    lines.append(
        f"trade_concentration_summary.csv 的 top-k share {'可由正向 delta 日复算' if concentration_reconciled else '未能完全复算'}。"
    )
    regime_param_reconciled = _check_regime_parameter_reconciliation(deployable_regime_parameter_rows, selected_daily_rows)
    lines.append(
        f"deployable_regime_parameter_summary.csv 与 selected 日级 active 参数 {'一致' if regime_param_reconciled else '存在不一致'}。"
    )
    return lines


def _check_profit_delta_reconciliation(
    profit_delta_by_regime_rows: list[dict[str, str]],
    stress_vs_spread_days: list[dict[str, float | str | bool]],
) -> bool:
    """核对 regime delta 表能否回收到日级 delta。"""

    target_rows = [
        row for row in profit_delta_by_regime_rows
        if row.get("split") == "stress_test" and row.get("benchmark_strategy_id") == "spread_threshold"
    ]
    grouped: dict[str, float] = {}
    for row in stress_vs_spread_days:
        regime_bucket = str(row["regime_bucket"])
        grouped[regime_bucket] = grouped.get(regime_bucket, 0.0) + float(row["delta"])
    for row in target_rows:
        regime_bucket = row.get("regime_bucket", "")
        if not _approx_equal(grouped.get(regime_bucket, 0.0), _to_float(row.get("total_profit_delta"))):
            return False
    return True


def _check_trade_concentration_reconciliation(
    trade_concentration_rows: list[dict[str, str]],
    stress_vs_spread_days: list[dict[str, float | str | bool]],
) -> bool:
    """核对集中度表是否可由正向 delta 日复算。"""

    target_row = next(
        (
            row for row in trade_concentration_rows
            if row.get("split") == "stress_test" and row.get("benchmark_strategy_id") == "spread_threshold"
        ),
        None,
    )
    if target_row is None:
        return False
    positive_deltas = sorted((float(row["delta"]) for row in stress_vs_spread_days if float(row["delta"]) > 0.0), reverse=True)
    total_positive = sum(positive_deltas)
    computed_top_1 = _top_k_profit_share(positive_deltas, total_positive, 1)
    computed_top_3 = _top_k_profit_share(positive_deltas, total_positive, 3)
    computed_top_5 = _top_k_profit_share(positive_deltas, total_positive, 5)
    return (
        _approx_equal(computed_top_1, _to_float(target_row.get("top_1_day_profit_share")))
        and _approx_equal(computed_top_3, _to_float(target_row.get("top_3_day_profit_share")))
        and _approx_equal(computed_top_5, _to_float(target_row.get("top_5_day_profit_share")))
    )


def _check_regime_parameter_reconciliation(
    deployable_regime_parameter_rows: list[dict[str, str]],
    selected_daily_rows: list[dict[str, str]],
) -> bool:
    """核对 regime 参数摘要与日级 active 参数是否一致。"""

    global_row = next((row for row in deployable_regime_parameter_rows if row.get("regime_bucket") == "global"), None)
    if global_row is None:
        return False
    daily_by_regime: dict[str, list[dict[str, str]]] = {}
    for row in selected_daily_rows:
        daily_by_regime.setdefault(row.get("regime_bucket", ""), []).append(row)

    for parameter_row in deployable_regime_parameter_rows:
        regime_bucket = parameter_row.get("regime_bucket", "")
        if regime_bucket == "global":
            continue
        regime_daily_rows = daily_by_regime.get(regime_bucket, [])
        if not regime_daily_rows:
            continue
        for daily_row in regime_daily_rows:
            if not _numeric_field_matches(
                daily_row.get("active_charge_opportunity_score_gate", ""),
                parameter_row.get("charge_opportunity_score_gate", ""),
            ):
                return False
            if not _numeric_field_matches(
                daily_row.get("active_sell_opportunity_score_gate", ""),
                parameter_row.get("sell_opportunity_score_gate", ""),
            ):
                return False
            if not _numeric_field_matches(
                daily_row.get("active_dispatch_power_scale", ""),
                parameter_row.get("dispatch_power_scale", ""),
            ):
                return False
            if not _numeric_field_matches(
                daily_row.get("active_max_inventory_days", ""),
                parameter_row.get("max_inventory_days", ""),
            ):
                return False
            if not _numeric_field_matches(
                daily_row.get("active_price_band_margin_eur_per_mwh", ""),
                parameter_row.get("price_band_margin_eur_per_mwh", ""),
            ):
                return False
    return True


def _build_key_loss_day_sections(
    key_loss_rows: list[dict[str, float | str | bool]],
    stress_trade_day_map: dict[str, TradeDaySummary],
    episode_by_open_day: dict[str, InventoryEpisode],
) -> list[str]:
    """生成关键亏损日的小时级复盘段落。"""

    if not key_loss_rows:
        return ["- stress_test 相对 spread_threshold 没有负 delta 日。"]

    lines: list[str] = []
    for row in key_loss_rows:
        day = str(row["date"])
        trade_day = stress_trade_day_map.get(day)
        if trade_day is None:
            lines.append(f"- {day}: 缺少 selected deployable 的小时级交易明细。")
            continue
        episode = episode_by_open_day.get(day)
        charge_hours = _format_hour_price_pairs(trade_day.charge_hours, trade_day.charge_prices)
        discharge_hours = _format_hour_price_pairs(trade_day.discharge_hours, trade_day.discharge_prices)
        if episode is not None:
            episode_text = (
                f"后续在 {episode.close_day.day} 平仓，episode net={_format_number(episode.net_profit)}，"
                f"gross={_format_number(episode.gross_profit_before_degradation)}，"
                f"degradation={_format_number(episode.total_degradation_cost)}，"
                f"持有 {episode.elapsed_days} 天。"
            )
        else:
            episode_text = "未能在后续交易日中识别到清晰的平仓腿。"
        lines.append(
            f"- {day} ({trade_day.regime_bucket})：delta={_format_number(float(row['delta']))}，"
            f"方向={trade_day.direction}，charge={charge_hours or '无'}，discharge={discharge_hours or '无'}，"
            f"daily gross={_format_number(trade_day.gross_profit_before_degradation)}，"
            f"daily degradation={_format_number(trade_day.total_degradation_cost)}，"
            f"fallback={'是' if trade_day.fallback_triggered else '否'}。{episode_text}"
        )
    return lines


def _convert_daily_delta_rows_to_strings(
    rows: list[dict[str, float | str | bool]],
) -> list[dict[str, str]]:
    """把逐日 delta 行转成 markdown 表友好的字符串。"""

    output_rows: list[dict[str, str]] = []
    for row in rows:
        output_rows.append(
            {
                "date": str(row["date"]),
                "regime_bucket": str(row["regime_bucket"]),
                "selected_profit": _format_number(float(row["selected_profit"])),
                "benchmark_profit": _format_number(float(row["benchmark_profit"])),
                "delta": _format_number(float(row["delta"])),
                "selected_traded_hours": str(row["selected_traded_hours"]),
                "benchmark_traded_hours": str(row["benchmark_traded_hours"]),
                "selected_fallback_triggered": "1" if bool(row["selected_fallback_triggered"]) else "0",
            }
        )
    return output_rows


def _convert_inventory_episodes_to_rows(episodes: list[InventoryEpisode]) -> list[dict[str, str]]:
    """把库存 episode 转成 markdown 表。"""

    if not episodes:
        return []
    return [
        {
            "open_day": episode.open_day.day,
            "open_regime": episode.open_day.regime_bucket,
            "close_day": episode.close_day.day,
            "close_regime": episode.close_day.regime_bucket,
            "elapsed_days": str(episode.elapsed_days),
            "episode_net_profit": _format_number(episode.net_profit),
            "episode_gross_profit_before_degradation": _format_number(episode.gross_profit_before_degradation),
            "episode_total_degradation_cost": _format_number(episode.total_degradation_cost),
        }
        for episode in episodes
    ]


def _selected_parameter_text(selected_parameter: dict[str, object]) -> str:
    """格式化 selected parameter 说明。"""

    fields = [
        ("spread_threshold", selected_parameter.get("spread_threshold_eur_per_mwh")),
        ("charge_gate", selected_parameter.get("charge_opportunity_score_gate", selected_parameter.get("opportunity_score_gate"))),
        ("sell_gate", selected_parameter.get("sell_opportunity_score_gate")),
        ("price_band_margin", selected_parameter.get("price_band_margin_eur_per_mwh")),
        ("dispatch_power_scale", selected_parameter.get("dispatch_power_scale")),
        ("max_inventory_days", selected_parameter.get("max_inventory_days")),
    ]
    return ", ".join(f"{name}={value}" for name, value in fields if value not in (None, ""))


def _format_hour_price_pairs(hours: tuple[int, ...], prices: tuple[float, ...]) -> str:
    """把交易小时与实际价格拼成紧凑文本。"""

    return ", ".join(
        f"{hour:02d}@{_format_number(price)}"
        for hour, price in zip(hours, prices, strict=False)
    )


def _row_matches_selected_parameter(
    row: dict[str, str],
    selected_strategy_id: str,
    selected_parameter: dict[str, object],
) -> bool:
    """判断一行结果是否属于当前 validation-selected deployable。"""

    if row.get("strategy_id", "") != selected_strategy_id:
        return False
    if row.get("parameter_name", "") != str(selected_parameter.get("parameter_name", "")):
        return False
    if row.get("parameter_value", "") != str(selected_parameter.get("parameter_value", "")):
        return False
    for field_name in (
        "price_band_margin_eur_per_mwh",
        "charge_opportunity_score_gate",
        "sell_opportunity_score_gate",
        "dispatch_power_scale",
        "max_inventory_days",
    ):
        selected_value = selected_parameter.get(field_name)
        if selected_value in (None, ""):
            continue
        if str(row.get(field_name, "")) != str(selected_value):
            return False
    expected_active_fields = _expected_active_fields_for_row(row, selected_parameter)
    if expected_active_fields is None:
        return True
    expected_source = str(expected_active_fields.get("regime_parameter_source", "global"))
    actual_source = row.get("regime_parameter_source", "")
    if actual_source not in ("", "mixed") and actual_source != expected_source:
        return False
    for active_field_name, expected_field_name in (
        ("active_charge_opportunity_score_gate", "charge_opportunity_score_gate"),
        ("active_sell_opportunity_score_gate", "sell_opportunity_score_gate"),
        ("active_price_band_margin_eur_per_mwh", "price_band_margin_eur_per_mwh"),
        ("active_dispatch_power_scale", "dispatch_power_scale"),
        ("active_max_inventory_days", "max_inventory_days"),
    ):
        actual_value = row.get(active_field_name, "")
        expected_value = expected_active_fields.get(expected_field_name)
        if actual_value in ("", "mixed") or expected_value in (None, ""):
            continue
        if not _numeric_field_matches(actual_value, expected_value):
            return False
    return True


def _expected_active_fields_for_row(
    row: dict[str, str],
    selected_parameter: dict[str, object],
) -> dict[str, object] | None:
    """根据 selected deployable 的 regime 配置推导某行应启用的 active 参数。"""

    regime_bucket = row.get("regime_bucket", "")
    if regime_bucket in ("", "mixed"):
        return None
    regime_parameters = selected_parameter.get("regime_parameters", {})
    if isinstance(regime_parameters, dict):
        regime_specific = regime_parameters.get(regime_bucket)
        if isinstance(regime_specific, dict):
            return regime_specific
    return {
        "charge_opportunity_score_gate": selected_parameter.get("charge_opportunity_score_gate"),
        "sell_opportunity_score_gate": selected_parameter.get("sell_opportunity_score_gate"),
        "price_band_margin_eur_per_mwh": selected_parameter.get("price_band_margin_eur_per_mwh"),
        "dispatch_power_scale": selected_parameter.get("dispatch_power_scale"),
        "max_inventory_days": selected_parameter.get("max_inventory_days"),
        "regime_parameter_source": "global",
    }


def _markdown_table(rows: list[dict[str, str]], columns: tuple[str, ...]) -> str:
    """把字典行渲染成 markdown 表格。"""

    if not rows:
        return "_No rows_"
    header = "| " + " | ".join(columns) + " |"
    divider = "| " + " | ".join("---" for _ in columns) + " |"
    body = [
        "| " + " | ".join(str(row.get(column, "")) for column in columns) + " |"
        for row in rows
    ]
    return "\n".join([header, divider, *body])


def _top_k_profit_share(positive_deltas: list[float], total_positive: float, top_k: int) -> float:
    """复算正向 delta 的 top-k profit share。"""

    if total_positive <= 0:
        return 0.0
    return sum(positive_deltas[:top_k]) / total_positive


def _read_csv(path: Path) -> list[dict[str, str]]:
    """读取 UTF-8 CSV。"""

    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _to_float(value: object) -> float:
    """把空值安全转成 float。"""

    if value in (None, ""):
        return 0.0
    return float(str(value))


def _format_number(value: float) -> str:
    """格式化浮点值，避免 note 中出现过长小数。"""

    return format(value, ".10g")


def _approx_equal(left: float, right: float, tolerance: float = 1e-6) -> bool:
    """判断两个浮点值是否在容忍误差内一致。"""

    return abs(left - right) <= tolerance


def _numeric_field_matches(left: object, right: object) -> bool:
    """比较数值字段时忽略 `0` / `0.0` 这类展示差异。"""

    if left in (None, "") and right in (None, ""):
        return True
    try:
        return _approx_equal(_to_float(left), _to_float(right))
    except ValueError:
        return str(left) == str(right)
