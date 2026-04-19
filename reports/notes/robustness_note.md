# Rolling Robustness Note

- Fold count: 3
- Test win rate vs spread_threshold: 0.667
- Average test profit delta vs spread_threshold: 14.5038
- Test non-negative delta folds: 2/3
- Stress win rate vs spread_threshold: 0.333
- Average stress profit delta vs spread_threshold: -5.6483
- Stress non-negative delta folds: 2/3

Interpretation:
- This robustness check re-trains the forecast stack and re-selects only the deployable strategy candidates on each fold validation window.
- Performance is then measured on fold-level unseen test windows, with spread_threshold kept as the benchmark deployable baseline.
- Use the fold table to distinguish broad out-of-sample persistence from a single-window lucky win or a single-regime gain.
