# Profit Delta Significance Note

- Selected deployable strategy: opportunity_gated_band_dispatch
- Block bootstrap: 7-day circular bootstrap, 5000 draws
- Significance diagnostic: paired sign-flip test on daily profit deltas

Comparisons:
- split=validation, benchmark=spread_threshold, total_delta=1.9295, nonzero_days=9/179, bootstrap95=[-0.1589441341, 0.1587849162], sign_flip_p=0.9296875
- split=validation, benchmark=point_forecast, total_delta=-34.716, nonzero_days=24/179, bootstrap95=[-0.7423324022, 0.2666955307], sign_flip_p=0.5512
- split=test, benchmark=spread_threshold, total_delta=20.691, nonzero_days=4/182, bootstrap95=[-0.2186703297, 0.522], sign_flip_p=0.625
- split=test, benchmark=point_forecast, total_delta=2.925, nonzero_days=2/182, bootstrap95=[-0.3280054945, 0.3762197802], sign_flip_p=1
- split=stress_test, benchmark=spread_threshold, total_delta=0, nonzero_days=0/177, bootstrap95=[0, 0], sign_flip_p=1
- split=stress_test, benchmark=point_forecast, total_delta=15.8235, nonzero_days=2/177, bootstrap95=[0, 0.2611186441], sign_flip_p=0.5

Interpretation:
- If the bootstrap interval still straddles zero, the current sample does not support a strong claim of stable average daily edge.
- If nonzero delta days are rare, the strategy edge is event-driven rather than uniformly distributed across the window.
- Use this note together with rolling robustness folds: folds test out-of-sample persistence, while this table tests concentration and daily significance on the official window.
