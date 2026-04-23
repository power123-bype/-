# Forecast-to-Dispatch Audit

## Forecast Pattern
- audited_days=1906, negative_profit_days=375, missed_opportunity_days=6, fallback_days=1901, carry_days=382
- forecast pattern: mean_rank_corr=0.8704162319, mean_spread_capture=0.7919625282, mean_interval_width=5.985881824, mean_profitable_cycle_score=0.02483310844

## Learned Terminal Failure
- state_value_context: quality=True, online_gate=False, fallback=online_gate_failed
- learned terminal failure: learned terminal total delta=-25.2345; largest absolute day=stress_test/2020-04-13 delta=-24.4785

## Next Recommendation
- next recommendation: value injection redesign

## Bucket Coverage
- bucket_rows=50; use `forecast_dispatch_bucket_audit.csv` for regime/fallback/carry breakdown.