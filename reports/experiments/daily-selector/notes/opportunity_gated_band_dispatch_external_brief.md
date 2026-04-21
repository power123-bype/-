# Opportunity-Gated Band Dispatch: External Brief

## 1. What this document is for

This note is a self-contained introduction to the strategy `opportunity_gated_band_dispatch` in the `daily-selector` sidecar line.

It is written for an external AI assistant or reviewer who has **not** read the whole repository but needs enough context to:

- understand what the strategy is trying to do;
- understand why it still loses to the current baselines;
- suggest concrete improvements that are more meaningful than small gate tuning.

## 2. Project context

This repository studies:

- **day-ahead electricity price forecasting**
- then **battery arbitrage dispatch**
- then **formal backtesting under degradation cost**

Market:

- `DK_1`

Fixed first-stage protocol:

- canonical shared `data/processed/` input
- `planning_horizon_hours = 48`
- `execution_horizon_hours = 24`
- degradation base case: `discharge_only + 15 EUR/MWh`
- tuning split: `validation`
- strategy selection metric: `net_profit_after_degradation`

The current sidecar branch is:

- worktree: `daily-selector`
- branch: `codex/strategy-daily-selector`

Important constraint:

- this sidecar line is allowed to improve the strategy logic and private sidecar outputs, but it should **not** invent a new public strategy family or change the shared evaluation protocol.

## 3. What `opportunity_gated_band_dispatch` is

`opportunity_gated_band_dispatch` is a dispatch strategy that combines:

- a point-price anchor
- quantile band information
- opportunity scores for charging and discharging
- separate charge/sell gates
- soft gates
- fallback protection
- regime-specific parameter overrides
- inventory-age pressure

In simple terms, the strategy is trying to do this:

1. identify hours that look like genuinely good charge opportunities;
2. identify hours that look like genuinely good sell opportunities;
3. only trade when enough evidence exists;
4. avoid weak charge entries that later cannot exit profitably;
5. fall back to a simpler benchmark strategy when the day structure looks unsafe.

It is therefore meant to be **smarter than a simple spread rule**, not just more aggressive.

## 4. How the scoring currently works

The strategy builds runtime scores from forecast-side `side_*_score` signals.

Core forecast-side signals include:

- `side_low_price_score`
- `side_negative_price_score`
- `side_profitable_cycle_score`
- `side_profitable_sell_score`
- `side_bottom3_score`
- `side_top3_score`
- `side_positive_spike_score`
- `side_negative_spike_score`

These are combined into runtime dispatch signals:

- `charge_opportunity_scores`
- `discharge_gate_scores`
- `discharge_bias_scores`
- `cycle_charge_scores`
- `cycle_discharge_scores`

The current charge-side logic is roughly:

- charge when the hour looks like a profitable future cycle, or a genuinely cheap/negative/bottom-ranked hour;
- strengthen or weaken the buy-side bias based on whether the signal clears a hard gate or only a soft gate.

The current sell-side logic is roughly:

- sell when the hour looks like a profitable sell, top-ranked price hour, or positive spike candidate;
- use separate sell-side gates and bias scores.

## 5. What protections already exist

This strategy has already gone through multiple rounds of protection-oriented refinement.

### Existing protection A: day-level fallback

The strategy falls back to a simpler `spread_threshold` style logic when a day looks like a low-price trap:

- enough low-price / charge-admissible hours appear;
- but future sell support is too weak; or
- supported cycle margin is too thin.

This is implemented around:

- `src/power_trading_research/backtest/pipeline.py`
- `_should_fallback_to_spread_threshold(...)`

### Existing protection B: soft-charge guardrail

The latest refinement adds an earlier hourly constraint:

- a **soft-only charge entry** is blocked if there is no downstream sell-side soft support.

The point of this change is:

- do not open inventory on weak marginal evidence;
- keep hard signals intact;
- stop relying only on later fallback to clean up a weak charge decision.

## 6. Current formal selected parameters

Under the latest formal namespaced backtest, the validation-selected parameter set for this strategy is:

- `charge_opportunity_score_gate = 0.7`
- `sell_opportunity_score_gate = 0.7`
- `spread_threshold = 3`
- `price_band_margin = 0`
- `dispatch_power_scale = 1`
- `max_inventory_days = 3`

This is the **formal validation-selected** parameter set, not simply the best-looking row from the full table.

## 7. Current formal results

Current formal selected deployable strategy:

- `quantile_conservative`
- with `risk_multiplier = 0.2`

### Validation

- `quantile_conservative = 1416.097`
- `spread_threshold (3) = 1407.641`
- `opportunity_gated_band_dispatch (0.7) = 1183.1735`

### Test

- `quantile_conservative = 1377.829`
- `spread_threshold (3) = 1367.7465`
- `opportunity_gated_band_dispatch (0.7) = 1066.783`

For `opportunity_gated_band_dispatch` on `test`:

- `traded_days = 132`
- `profit_per_traded_mwh = 5.799309595`
- `opportunity_fallback_days = 7`

### Stress test

- `quantile_conservative = 1173.1785`
- `spread_threshold (3) = 1155.4275`
- `opportunity_gated_band_dispatch (0.7) = 946.88`

For `opportunity_gated_band_dispatch` on `stress_test`:

- `traded_days = 125`
- `profit_per_traded_mwh = 5.905082632`
- `opportunity_fallback_days = 48`

## 8. The key problem

The strategy is no longer obviously broken, but it still does **not** beat the main baselines on the formal result surface.

The current diagnosis is:

- local gate and fallback fixes improve behavior quality;
- but they do **not** create a strong enough aggregate edge;
- the strategy still underperforms `quantile_conservative` and `spread_threshold` after proper validation-based selection.

In short:

- the idea is not useless;
- but its current implementation is **not yet competitively superior**.

## 9. My current interpretation

My current view is that the strategy has likely reached **diminishing returns from local rule tightening**.

Why I think that:

- we already tightened day-level fallback;
- we already added hourly soft-charge protection;
- the strategy is now more defensible, but still not winning;
- the remaining gap looks more structural than local.

I do **not** think the most promising next step is:

- slightly changing gates again;
- adding one more fallback heuristic;
- tweaking one more local score threshold.

I think the more promising next step is a **structural improvement**.

## 10. My leading hypotheses for why it still loses

### Hypothesis 1: the strategy is still too hour-local

It evaluates hourly opportunities reasonably well, but the real profit may require better **cycle-level** or **multi-hour / multi-day** planning.

This means:

- the strategy may identify local charge opportunities;
- but still fail to assemble them into the best full cycle decisions.

### Hypothesis 2: the dispatch structure is too day-bounded

Even with `planning_horizon_hours = 48`, the overall logic is still too close to a day-scoped decision process.

That likely hurts:

- cross-midnight inventory value;
- delayed exits;
- opportunities that become attractive only when the battery can hold state more intelligently.

### Hypothesis 3: the scores represent opportunity likelihood, not enough direct economic value

Current scores mostly answer:

- “does this hour look like a good charge/sell opportunity?”

But the strategy may need scores that answer:

- “if we enter here, what is the expected net value of the full cycle after degradation and inventory opportunity cost?”

### Hypothesis 4: `max(...)`-style score aggregation is too trigger-happy

The score combination often behaves like:

- if one pathway is strong enough, the hour is promoted.

That can be useful for recall, but weak for precision. The strategy may need stronger **signal agreement** before committing inventory.

## 11. The improvement directions I think are most worth exploring

### Direction A: rolling horizon / MPC-style dispatch

Highest-priority structural idea:

- optimize on `48h/72h`
- execute only the first `24h`
- pass ending `SOC` into the next day

Why this seems promising:

- it directly addresses cross-day value;
- it is more likely to improve real arbitrage quality than more gate tweaking;
- it gives the strategy a chance to outperform simple day-local baselines.

### Direction B: terminal SOC value instead of hard daily reset

If rolling horizon is too large a jump, a smaller structural variant is:

- do not force daily logic to act like all value must be realized immediately;
- give leftover battery inventory an explicit next-day value estimate.

This is less ambitious than full MPC, but may capture a large part of the same missing edge.

### Direction C: cycle-level opportunity scoring

Instead of only scoring hours, explicitly estimate:

- expected best future exit quality;
- expected net cycle value;
- whether the cycle is worth battery wear and inventory lock-up.

This would turn the strategy from:

- “hour opportunity detector”

into something closer to:

- “candidate cycle selector”

### Direction D: stricter signal agreement instead of more gates

Potential examples:

- require both low-price evidence and profitable-cycle evidence;
- require a charge signal to be supported by future sell feasibility before it is promoted;
- replace some `max(...)` aggregation with consistency-aware aggregation.

## 12. What I would like external AI help on

Please help evaluate the following:

### Question 1

Given the current design, which is more likely to create a real performance breakthrough:

- better local signal engineering;
- or a structural move to rolling horizon / terminal SOC value?

### Question 2

If the strategy should remain within roughly the same public interface, what is the strongest redesign of:

- charge opportunity scoring;
- sell opportunity scoring;
- and cycle feasibility filtering

that could realistically outperform `quantile_conservative` and `spread_threshold`?

### Question 3

How would you redesign this strategy so that it reasons in terms of **full profitable cycles**, not just attractive hours?

### Question 4

If you had to keep this as a single strategy family named `opportunity_gated_band_dispatch`, what is the most promising internal redesign that preserves the spirit of:

- opportunity-aware charging
- opportunity-aware selling
- fallback safety

but gives it a much stronger chance to win formally?

### Question 5

If the strategy is fundamentally too complex relative to the baselines, what simplification would make it **stronger**, not weaker?

## 13. My bottom-line assessment

I still think the strategy idea is worth pursuing.

But I do **not** think it will win by adding a third or fourth small protective rule.

My current bottom-line view is:

- if we want this strategy to truly beat the baselines, the next leap probably has to come from:
  - rolling horizon / MPC-like logic, or
  - terminal SOC value, or
  - cycle-level opportunity scoring
- not from more minor gate/fallback patching.

That is the main conclusion I would like external AI reviewers to challenge, refine, or replace with something stronger.
