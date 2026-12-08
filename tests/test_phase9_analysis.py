from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from scripts.phase9.build_phase9_package import (
    METRIC_FIELDS,
    build_experiment_results,
    build_hardware_metrics,
    build_prediction_metrics,
    load_prediction_file,
    regression_metrics,
    build_package,
)
from scripts.phase9.pi_resource_monitor import FIELDNAMES


ROOT = Path(__file__).resolve().parents[1]


def test_regression_metrics_pooled_and_undefined_r2():
    actual = [1.0, 2.0, 4.0]
    predicted = [2.0, 2.0, 2.0]
    result = regression_metrics(actual, predicted)
    errors = np.asarray(predicted) - np.asarray(actual)
    assert result["n_test"] == 3
    assert result["mae_kwh_day"] == pytest.approx(np.mean(np.abs(errors)))
    assert result["rmse_kwh_day"] == pytest.approx(np.sqrt(np.mean(errors**2)))
    assert result["r2"] == pytest.approx(
        1 - np.sum(errors**2) / np.sum((np.asarray(actual) - np.mean(actual)) ** 2)
    )
    assert regression_metrics([5.0, 5.0], [4.0, 6.0])["r2"] is None
    assert regression_metrics([5.0], [4.0])["r2"] is None


@pytest.mark.parametrize(
    "actual,predicted,match",
    [
        ([], [], "zero observations"),
        ([1.0], [1.0, 2.0], "must align"),
        ([float("nan")], [1.0], "finite"),
    ],
)
def test_regression_metrics_reject_invalid_values(actual, predicted, match):
    with pytest.raises(ValueError, match=match):
        regression_metrics(actual, predicted)


def test_archived_prediction_rows_match_official_dates_and_ph5_targets():
    from src.training.data import load_buildings, load_split_dates

    scaler, buildings = load_buildings(
        ROOT / "Dataset" / "processed",
        ROOT / "docs" / "data_reports" / "step21_temporal_split.csv",
        list(range(6479, 6496)),
    )
    test_dates = set(
        load_split_dates(ROOT / "docs" / "data_reports" / "step21_temporal_split.csv")[
            "test"
        ]
    )
    actuals = {}
    for building_id, building in buildings.items():
        split = building.splits["test"]
        for target_date, value in zip(
            split.dates, scaler.inverse_target(split.y).reshape(-1)
        ):
            actuals[(building_id, target_date)] = float(value)
    path = (
        ROOT
        / "docs"
        / "phase9"
        / "forecasting"
        / "predictions"
        / "fedavg_cnn_17buildings_test.csv"
    )
    rows = load_prediction_file(
        path,
        method="fedavg_cnn",
        num_buildings=17,
        official_test_dates=test_dates,
        expected_actuals=actuals,
    )
    assert len(rows) == 17 * 45
    assert all(row["predicted_kwh"] >= 0 for row in rows)


def test_prediction_reader_rejects_duplicate_and_off_period_observations(tmp_path):
    path = tmp_path / "predictions.csv"
    row = {
        "method": "centralized_cnn",
        "num_buildings": 1,
        "building_id": 6479,
        "split": "test",
        "target_date": "2022-11-07",
        "actual_kwh": 10,
        "predicted_kwh": 12,
    }
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=row)
        writer.writeheader()
        writer.writerow(row)
        writer.writerow(row)
    with pytest.raises(ValueError, match="duplicates"):
        load_prediction_file(
            path,
            method="centralized_cnn",
            num_buildings=1,
            official_test_dates={"2022-11-07"},
            expected_actuals={(6479, "2022-11-07"): 10.0},
        )


def test_archived_metrics_have_pooled_and_macro_rows():
    from scripts.phase9.build_phase9_package import (
        ARCHIVE,
        BUILDINGS,
        PREDICTION_FILES,
        _build_prediction_groups,
    )
    from src.training.data import load_buildings

    scaler, buildings = load_buildings(
        ROOT / "Dataset" / "processed",
        ROOT / "docs" / "data_reports" / "step21_temporal_split.csv",
        list(BUILDINGS),
    )
    actuals = {}
    for bid, building in buildings.items():
        split = building.splits["test"]
        actuals.update(
            {
                (bid, target_date): float(value)
                for target_date, value in zip(
                    split.dates, scaler.inverse_target(split.y).reshape(-1)
                )
            }
        )
    groups = _build_prediction_groups(actuals, buildings, scaler)
    rows = build_prediction_metrics(groups)
    assert len(rows[0]) == len(METRIC_FIELDS)
    centralized = next(
        row
        for row in rows
        if row["method"] == "centralized_cnn" and row["building_id"] == "ALL"
    )
    archived = next(
        row
        for row in csv.DictReader(
            (ARCHIVE / "forecasting_metrics_complete.csv").open(
                newline="", encoding="utf-8-sig"
            )
        )
        if row["method"] == "centralized_cnn"
    )
    assert centralized["n_test"] == int(archived["n_test"]) == 180
    assert centralized["mae_kwh_day"] == pytest.approx(
        float(archived["mae_kwh_day"]), abs=1e-4
    )
    assert centralized["rmse_kwh_day"] == pytest.approx(
        float(archived["rmse_kwh_day"]), abs=1e-4
    )
    assert centralized["r2"] == pytest.approx(float(archived["r2"]), abs=1e-6)
    assert centralized["macro_mean_rmse_kwh_day"] != pytest.approx(
        centralized["rmse_kwh_day"]
    )


def test_experiment_catalog_points_to_real_checkpoint_and_explicit_gaps():
    rows = build_experiment_results()
    fedavg_four = next(
        row for row in rows if row["experiment_id"] == "step44-physical-4clients"
    )
    fedavg_two = next(
        row for row in rows if row["experiment_id"] == "step43-physical-2clients"
    )
    assert fedavg_four["checkpoint_available"] is True
    assert fedavg_four["successful_clients"] == 4
    assert fedavg_four["failed_clients"] == 0
    assert fedavg_two["checkpoint_available"] is False
    assert fedavg_two["round_seconds"] == ""
    local_only = next(
        row for row in rows if row["method"] == "local_only_cnn"
    )
    assert local_only["checkpoint_available"] is True


def test_hardware_parser_keeps_unmeasured_cpu_and_memory_blank():
    rows = build_hardware_metrics(ROOT / "results" / "phase9" / "hardware_monitor_logs")
    client_rows = [
        row
        for row in rows
        if row["stage"] == "client_train" and row["client_count"] == 17
    ]
    assert len(client_rows) == 17
    assert all(row["client_training_seconds"] != "" for row in client_rows)
    assert all(row["process_cpu_percent_one_core"] == "" for row in client_rows)
    assert all(row["process_rss_mib"] == "" for row in client_rows)
    round_row = next(
        row
        for row in rows
        if row["experiment_id"] == "step44-physical-17clients"
        and row["stage"] == "federated_round"
    )
    assert float(round_row["elapsed_seconds"]) == pytest.approx(20.54290369618684)


def test_monitor_csv_summarizes_cpu_ram_and_network_counter_deltas(tmp_path):
    from scripts.phase9.build_phase9_package import _read_monitor_rows

    path = tmp_path / "node-52.csv"
    samples = [
        {
            "timestamp_utc": "2026-12-08T10:00:00.000Z",
            "monotonic_seconds": "100.0",
            "experiment_id": "test-run",
            "learning_method": "fedavg_cnn",
            "physical_pi_id": "node-52",
            "logical_client_id": "client-01",
            "building_id": "6479",
            "round": "1",
            "stage": "train",
            "pid": "321",
            "process_cpu_percent_one_core": "",
            "host_cpu_percent": "",
            "logical_cpu_cores": "4",
            "process_rss_mib": "10",
            "system_ram_total_mib": "4000",
            "system_ram_available_mib": "2000",
            "network_rx_bytes_system": "1000",
            "network_tx_bytes_system": "2000",
            "network_interface_scope": "all_non_loopback_interfaces_system_wide",
            "monitor_cpu_seconds": "0.001",
        },
        {
            **{
                "timestamp_utc": "2026-12-08T10:00:01.000Z",
                "monotonic_seconds": "101.0",
                "process_cpu_percent_one_core": "50",
                "host_cpu_percent": "30",
                "process_rss_mib": "12",
                "system_ram_available_mib": "1900",
                "network_rx_bytes_system": "1075",
                "network_tx_bytes_system": "2080",
                "monitor_cpu_seconds": "0.002",
            },
            **{
                key: value
                for key, value in {
                    "experiment_id": "test-run",
                    "learning_method": "fedavg_cnn",
                    "physical_pi_id": "node-52",
                    "logical_client_id": "client-01",
                    "building_id": "6479",
                    "round": "1",
                    "stage": "train",
                    "pid": "321",
                    "logical_cpu_cores": "4",
                    "system_ram_total_mib": "4000",
                    "network_interface_scope": "all_non_loopback_interfaces_system_wide",
                }.items()
            },
        },
    ]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(samples)
    rows = _read_monitor_rows(path)
    summary = rows[-1]
    assert len(rows) == 3
    assert summary["network_rx_bytes"] == 75
    assert summary["network_tx_bytes"] == 80
    assert float(summary["process_cpu_avg_percent_one_core"]) == 50
    assert float(summary["process_peak_rss_mib"]) == 12
    assert float(summary["system_ram_available_min_mib"]) == 1900
    assert summary["measurement_sample_count"] == 2


def test_phase9_package_csvs_and_figures_are_reproducible(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    first_files = build_package(first)
    second_files = build_package(second)
    for filename in (
        "experiment_results.csv",
        "prediction_metrics.csv",
        "hardware_metrics.csv",
    ):
        assert (first / filename).read_bytes() == (second / filename).read_bytes()
    first_figure = first / "figures" / "comparison_pooled_test_metrics.png"
    second_figure = second / "figures" / "comparison_pooled_test_metrics.png"
    assert hashlib.sha256(first_figure.read_bytes()).digest() == hashlib.sha256(
        second_figure.read_bytes()
    ).digest()
    assert [path.name for path in first_files] == [path.name for path in second_files]
