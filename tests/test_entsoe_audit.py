import csv
import json
import unittest

import tests  # noqa: F401

from power_trading_research.config import load_project_config
from power_trading_research.data.audit import (
    AUDIT_END_DATE,
    AUDIT_START_DATE,
    build_audit_window,
    find_longest_passing_window,
    run_entsoe_coverage_audit,
)
from datetime import datetime, timezone

from power_trading_research.data.entsoe import _aggregate_series_to_hourly, _parse_entsoe_payload, iter_entsoe_windows
from tests.helpers import create_temp_project, workspace_tempdir


class EntsoeAuditTests(unittest.TestCase):
    def test_iter_entsoe_windows_plans_yearly_chunks_for_2015_to_2025(self) -> None:
        with workspace_tempdir() as temp_root:
            config_path = create_temp_project(temp_root)
            config = load_project_config(config_path)
            start_utc, end_utc = build_audit_window(config)

            windows = iter_entsoe_windows(start_utc, end_utc)

            self.assertEqual(len(windows), 11)
            self.assertEqual(windows[0][0], start_utc)
            self.assertEqual(windows[-1][1], end_utc)
            self.assertEqual(AUDIT_START_DATE.isoformat(), '2015-01-01')
            self.assertEqual(AUDIT_END_DATE.isoformat(), '2025-12-31')
            for previous, current in zip(windows, windows[1:], strict=False):
                self.assertEqual(previous[1], current[0])

    def test_aggregate_series_to_hourly_averages_subhourly_points(self) -> None:
        quarter_hour_series = {
            'DK_1_price_day_ahead': {
                datetime(2025, 1, 1, 0, 0, tzinfo=timezone.utc): 10.0,
                datetime(2025, 1, 1, 0, 15, tzinfo=timezone.utc): 14.0,
                datetime(2025, 1, 1, 0, 30, tzinfo=timezone.utc): 18.0,
                datetime(2025, 1, 1, 0, 45, tzinfo=timezone.utc): 22.0,
            }
        }

        aggregated = _aggregate_series_to_hourly(quarter_hour_series)

        self.assertEqual(len(aggregated['DK_1_price_day_ahead']), 1)
        self.assertAlmostEqual(
            aggregated['DK_1_price_day_ahead'][datetime(2025, 1, 1, 0, 0, tzinfo=timezone.utc)],
            16.0,
        )

    def test_parse_entsoe_payload_supports_price_and_quantity_series(self) -> None:
        price_payload = b'''<?xml version="1.0" encoding="UTF-8"?>
<Publication_MarketDocument xmlns="urn:iec62325.351:tc57wg16:451-3:publicationdocument:7:0">
  <TimeSeries>
    <Period>
      <timeInterval>
        <start>2015-01-01T00:00Z</start>
        <end>2015-01-01T02:00Z</end>
      </timeInterval>
      <resolution>PT60M</resolution>
      <Point><position>1</position><price.amount>10.5</price.amount></Point>
      <Point><position>2</position><price.amount>11.5</price.amount></Point>
    </Period>
  </TimeSeries>
</Publication_MarketDocument>'''
        quantity_payload = b'''<?xml version="1.0" encoding="UTF-8"?>
<GL_MarketDocument xmlns="urn:iec62325.351:tc57wg16:451-6:generationloaddocument:3:0">
  <TimeSeries>
    <Period>
      <timeInterval>
        <start>2015-01-01T00:00Z</start>
        <end>2015-01-01T02:00Z</end>
      </timeInterval>
      <resolution>PT60M</resolution>
      <Point><position>1</position><quantity>3.0</quantity></Point>
      <Point><position>2</position><quantity>4.0</quantity></Point>
    </Period>
  </TimeSeries>
</GL_MarketDocument>'''

        price_series = _parse_entsoe_payload(price_payload)
        quantity_series = _parse_entsoe_payload(quantity_payload)

        self.assertEqual(len(price_series), 2)
        self.assertEqual(len(quantity_series), 2)
        self.assertAlmostEqual(sum(price_series.values()), 22.0)
        self.assertAlmostEqual(sum(quantity_series.values()), 7.0)

    def test_find_longest_passing_window_returns_longest_contiguous_block(self) -> None:
        yearly = {
            '2015': {'thesis_chain_pass': False},
            '2016': {'thesis_chain_pass': True},
            '2017': {'thesis_chain_pass': True},
            '2018': {'thesis_chain_pass': True},
            '2019': {'thesis_chain_pass': False},
            '2020': {'thesis_chain_pass': True},
        }

        longest = find_longest_passing_window(yearly)

        self.assertTrue(longest['exists'])
        self.assertEqual(longest['start_year'], 2016)
        self.assertEqual(longest['end_year'], 2018)
        self.assertEqual(longest['year_count'], 3)
        self.assertTrue(longest['meets_long_window_threshold'])

    def test_run_entsoe_coverage_audit_writes_artifacts_without_touching_baseline_master(self) -> None:
        with workspace_tempdir() as temp_root:
            config_path = create_temp_project(temp_root)
            config = load_project_config(config_path)
            baseline_master = config.dataset.raw_file.read_text(encoding='utf-8')

            result = run_entsoe_coverage_audit(config)

            self.assertTrue(result.standardized_path.exists())
            self.assertTrue(result.report_path.exists())
            self.assertTrue(result.summary_path.exists())
            self.assertEqual(config.dataset.raw_file.read_text(encoding='utf-8'), baseline_master)

            report = json.loads(result.report_path.read_text(encoding='utf-8'))
            self.assertIn('yearly_availability', report)
            self.assertIn('overall_verdict', report)
            self.assertIn('comparison_layers', report)
            self.assertTrue(report['baseline_preserved'])

            with result.standardized_path.open('r', encoding='utf-8', newline='') as handle:
                first_row = next(csv.DictReader(handle))
            self.assertEqual(
                float(first_row['DK_1_wind_generation_forecast_entsoe']),
                float(first_row['DK_1_wind_onshore_generation_forecast_entsoe'])
                + float(first_row['DK_1_wind_offshore_generation_forecast_entsoe']),
            )


if __name__ == '__main__':
    unittest.main()
