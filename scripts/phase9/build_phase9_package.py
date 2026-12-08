"""Validate archived Phase 9 evidence and build reproducible tables/figures."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from src.training.data import load_buildings, load_split_dates


ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "docs" / "phase9" / "forecasting"
STEP44 = ROOT / "docs" / "phase8" / "step44"
PHASE6 = ROOT / "results" / "phase6"
PROCESSED = ROOT / "Dataset" / "processed"
SPLIT_FILE = ROOT / "docs" / "data_reports" / "step21_temporal_split.csv"
BUILDINGS = tuple(range(6479, 6496))
PREDICTION_FILES = {
    ("single_building_cnn", 1): "single_building_cnn_1buildings_test.csv",
    ("centralized_cnn", 4): "centralized_cnn_4buildings_test.csv",
    ("local_only_cnn", 4): "local_only_cnn_4buildings_test.csv",
    ("fedavg_cnn", 4): "fedavg_cnn_4buildings_test.csv",
    ("fedavg_cnn", 8): "fedavg_cnn_8buildings_test.csv",
    ("fedavg_cnn", 17): "fedavg_cnn_17buildings_test.csv",
}
PREDICTION_FIELDS = (
    "method",
    "num_buildings",
    "building_id",
    "split",
    "target_date",
    "actual_kwh",
    "predicted_kwh",
)
METRIC_FIELDS = (
    "experiment_id",
    "method",
    "building_id",
    "training_building_count",
    "evaluation_split",
    "n_test",
    "mae_kwh_day",
    "rmse_kwh_day",
    "r2",
    "macro_mean_mae_kwh_day",
    "macro_mean_rmse_kwh_day",
    "macro_mean_r2",
    "mae_improvement_vs_persistence_pct",
    "rmse_improvement_vs_persistence_pct",
    "random_seed",
    "client_count",
    "evaluation_period_start",
    "evaluation_period_end",
    "checkpoint_reference",
)
EXPERIMENT_FIELDS = (
    "experiment_id",
    "method",
    "client_count",
    "building_ids",
    "training_samples",
    "validation_samples",
    "test_samples",
    "random_seed",
    "initial_model_sha256",
    "architecture",
    "features",
    "input_shape",
    "optimizer",
    "loss",
    "learning_rate",
    "batch_size",
    "epoch_limit",
    "selected_epochs",
    "communication_rounds",
    "local_epochs",
    "checkpoint_selection",
    "checkpoint_reference",
    "checkpoint_available",
    "run_status",
    "duration_seconds",
    "duration_scope",
    "round_seconds",
    "clientapp_compute_seconds",
    "successful_clients",
    "failed_clients",
    "validation_mae_kwh_day",
    "validation_rmse_kwh_day",
    "flower_reported_inbound_kb",
    "flower_reported_outbound_kb",
    "source",
    "notes",
)
HARDWARE_FIELDS = (
    "experiment_id",
    "learning_method",
    "client_count",
    "physical_pi_id",
    "logical_client_id",
    "building_id",
    "round",
    "stage",
    "timestamp_utc",
    "monotonic_seconds",
    "elapsed_seconds",
    "client_training_seconds",
    "server_aggregation_seconds",
    "process_cpu_percent_one_core",
    "host_cpu_percent",
    "process_cpu_avg_percent_one_core",
    "process_cpu_peak_percent_one_core",
    "host_cpu_avg_percent",
    "host_cpu_peak_percent",
    "logical_cpu_cores",
    "process_rss_mib",
    "process_peak_rss_mib",
    "system_ram_total_mib",
    "system_ram_available_mib",
    "system_ram_available_min_mib",
    "network_rx_bytes",
    "network_tx_bytes",
    "network_scope",
    "measurement_sample_count",
    "reported_inbound_kb",
    "reported_outbound_kb",
    "successful_clients",
    "failed_clients",
    "client_status",
    "error",
    "retry_count",
    "source",
    "notes",
)


def regression_metrics(
    actual: list[float] | np.ndarray,
    predicted: list[float] | np.ndarray,
) -> dict[str, float | int | None]:
    """Compute pooled MAE/RMSE and R² in original kWh/day units."""
    y = np.asarray(actual, dtype=np.float64).reshape(-1)
    y_hat = np.asarray(predicted, dtype=np.float64).reshape(-1)
    if y.size == 0:
        raise ValueError("Cannot score zero observations")
    if y.shape != y_hat.shape:
        raise ValueError("Actual and predicted observations must align")
    if not np.isfinite(y).all() or not np.isfinite(y_hat).all():
        raise ValueError("Actual and predicted values must be finite")
    errors = y_hat - y
    sse = float(np.sum(np.square(errors)))
    sst = float(np.sum(np.square(y - np.mean(y))))
    r2 = None if y.size < 2 or sst == 0 else 1.0 - sse / sst
    return {
        "n_test": int(y.size),
        "mae_kwh_day": float(np.mean(np.abs(errors))),
        "rmse_kwh_day": math.sqrt(sse / y.size),
        "r2": r2,
    }


def load_prediction_file(
    path: Path,
    *,
    method: str,
    num_buildings: int,
    official_test_dates: set[str],
    expected_actuals: dict[tuple[int, str], float],
) -> list[dict[str, Any]]:
    """Read a prediction archive, validating dates, values, and duplicates."""
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None or set(PREDICTION_FIELDS) - set(reader.fieldnames):
            raise ValueError(f"{path} lacks required prediction columns")
        rows = list(reader)
    expected_ids = set(range(6479, 6479 + num_buildings))
    records: list[dict[str, Any]] = []
    seen: set[tuple[int, str]] = set()
    for line_number, row in enumerate(rows, start=2):
        building_id = int(row["building_id"])
        target_date = date.fromisoformat(row["target_date"]).isoformat()
        key = (building_id, target_date)
        if row["method"] != method or int(row["num_buildings"]) != num_buildings:
            raise ValueError(f"{path}:{line_number} has inconsistent experiment labels")
        if row["split"] != "test" or building_id not in expected_ids:
            raise ValueError(f"{path}:{line_number} is not in its declared test population")
        if target_date not in official_test_dates:
            raise ValueError(f"{path}:{line_number} is outside the Phase 5 test period")
        if key in seen:
            raise ValueError(f"{path}:{line_number} duplicates building/date {key}")
        seen.add(key)
        actual = float(row["actual_kwh"])
        predicted = float(row["predicted_kwh"])
        if not math.isfinite(actual) or not math.isfinite(predicted):
            raise ValueError(f"{path}:{line_number} has non-finite target/prediction")
        if key not in expected_actuals:
            raise ValueError(f"{path}:{line_number} has no corresponding Phase 5 target")
        if not math.isclose(actual, expected_actuals[key], rel_tol=1e-7, abs_tol=1e-4):
            raise ValueError(f"{path}:{line_number} actual target differs from Phase 5")
        records.append(
            {
                "method": method,
                "num_buildings": num_buildings,
                "building_id": building_id,
                "target_date": target_date,
                "actual_kwh": actual,
                "predicted_kwh": predicted,
                "key": key,
            }
        )
    expected_keys = {
        (building_id, target_date)
        for building_id in expected_ids
        for target_date in official_test_dates
    }
    if seen != expected_keys:
        raise ValueError(
            f"{path} has {len(seen)} observations; expected {len(expected_keys)}"
        )
    return records


def _build_prediction_groups(
    expected_actuals: dict[tuple[int, str], float],
    buildings: dict[int, Any],
    scaler: Any,
) -> dict[tuple[str, int], list[dict[str, Any]]]:
    official_dates = set(load_split_dates(SPLIT_FILE)["test"])
    groups: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for (method, count), filename in PREDICTION_FILES.items():
        groups[(method, count)] = load_prediction_file(
            ARCHIVE / "predictions" / filename,
            method=method,
            num_buildings=count,
            official_test_dates=official_dates,
            expected_actuals=expected_actuals,
        )

    for baseline, history_index in (
        ("persistence", -1),
        ("weekly_seasonal_naive", 0),
    ):
        records = []
        for building_id in range(6479, 6483):
            split = buildings[building_id].splits["test"]
            x = split.X
            actual = scaler.inverse_target(split.y).reshape(-1)
            lag = (
                x[:, 0, history_index] * scaler.feature_std[0]
                + scaler.feature_mean[0]
            )
            for target_date, observed, predicted in zip(split.dates, actual, lag):
                records.append(
                    {
                        "method": baseline,
                        "num_buildings": 4,
                        "building_id": building_id,
                        "target_date": target_date,
                        "actual_kwh": float(observed),
                        "predicted_kwh": float(predicted),
                        "key": (building_id, target_date),
                    }
                )
        groups[(baseline, 4)] = records

    # Verify all five methods use the exact same observations for the primary comparison.
    primary = [
        groups[(method, 4)]
        for method in (
            "centralized_cnn",
            "local_only_cnn",
            "fedavg_cnn",
            "persistence",
            "weekly_seasonal_naive",
        )
    ]
    primary_keys = {record["key"] for record in primary[0]}
    primary_actuals = {
        record["key"]: record["actual_kwh"] for record in primary[0]
    }
    for records in primary[1:]:
        if {record["key"] for record in records} != primary_keys:
            raise ValueError("Primary four-building comparison has mismatched test dates")
        for record in records:
            if not math.isclose(
                record["actual_kwh"],
                primary_actuals[record["key"]],
                rel_tol=1e-7,
                abs_tol=1e-4,
            ):
                raise ValueError("Primary comparison target values do not match")
    return groups


def _experiment_id(method: str, building_count: int) -> str:
    if method == "centralized_cnn":
        return "step33-centralized-4buildings-seed42"
    if method == "local_only_cnn":
        return "step34-local-only-4buildings-seed42"
    if method == "single_building_cnn":
        return "step32-building-6479-seed42"
    if method == "fedavg_cnn":
        return f"step{43 if building_count == 2 else 44}-physical-{building_count}clients"
    return f"step30-{method}-4buildings"


def build_prediction_metrics(
    groups: dict[tuple[str, int], list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Build per-building, pooled and macro metric rows from aligned observations."""
    metadata = {
        "single_building_cnn": (42, "", "results/phase6/step32_building_6479/best_model.pt"),
        "centralized_cnn": (42, "", "results/phase6/step33/best_model.pt"),
        "local_only_cnn": (42, "", "results/phase6/step34/building_<id>/best_model.pt"),
        "fedavg_cnn": (42, None, "docs/phase8/step44/artifacts/<n>-clients/checkpoints/global_best.pt"),
        "persistence": ("", "", ""),
        "weekly_seasonal_naive": ("", "", ""),
    }
    baseline_by_key = {
        count: {
            record["key"]: record
            for record in records
        }
        for (method, count), records in groups.items()
        if method == "persistence"
    }
    rows = []
    for (method, count), records in sorted(groups.items()):
        by_building: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for record in records:
            by_building[record["building_id"]].append(record)
        per_building = {
            building_id: regression_metrics(
                [item["actual_kwh"] for item in values],
                [item["predicted_kwh"] for item in values],
            )
            for building_id, values in by_building.items()
        }
        macro = {
            key: statistics.mean(
                value[key] for value in per_building.values() if value[key] is not None
            )
            if any(value[key] is not None for value in per_building.values())
            else None
            for key in ("mae_kwh_day", "rmse_kwh_day", "r2")
        }
        seed, clients, checkpoint = metadata[method]
        date_values = sorted(item["target_date"] for item in records)

        def append_row(building_label: str, selected: list[dict[str, Any]]) -> None:
            score = regression_metrics(
                [item["actual_kwh"] for item in selected],
                [item["predicted_kwh"] for item in selected],
            )
            baseline_scores = None
            if count == 4 and method != "persistence":
                reference = baseline_by_key[4]
                reference_records = [reference[item["key"]] for item in selected]
                baseline_scores = regression_metrics(
                    [item["actual_kwh"] for item in reference_records],
                    [item["predicted_kwh"] for item in reference_records],
                )
            def improvement(base: float | None, value: float) -> float | None:
                if base is None or base == 0:
                    return None
                return (base - value) / base * 100

            rows.append(
                {
                    "experiment_id": _experiment_id(method, count),
                    "method": method,
                    "building_id": building_label,
                    "training_building_count": count,
                    "evaluation_split": "test",
                    "n_test": score["n_test"],
                    "mae_kwh_day": score["mae_kwh_day"],
                    "rmse_kwh_day": score["rmse_kwh_day"],
                    "r2": score["r2"],
                    "macro_mean_mae_kwh_day": (
                        macro["mae_kwh_day"] if building_label == "ALL" else ""
                    ),
                    "macro_mean_rmse_kwh_day": (
                        macro["rmse_kwh_day"] if building_label == "ALL" else ""
                    ),
                    "macro_mean_r2": macro["r2"] if building_label == "ALL" else "",
                    "mae_improvement_vs_persistence_pct": (
                        improvement(
                            baseline_scores["mae_kwh_day"], score["mae_kwh_day"]
                        )
                        if baseline_scores
                        else 0.0 if method == "persistence" else ""
                    ),
                    "rmse_improvement_vs_persistence_pct": (
                        improvement(
                            baseline_scores["rmse_kwh_day"], score["rmse_kwh_day"]
                        )
                        if baseline_scores
                        else 0.0 if method == "persistence" else ""
                    ),
                    "random_seed": seed,
                    "client_count": count if method == "fedavg_cnn" else "",
                    "evaluation_period_start": min(date_values),
                    "evaluation_period_end": max(date_values),
                    "checkpoint_reference": checkpoint,
                }
            )

        for building_id, items in sorted(by_building.items()):
            append_row(str(building_id), items)
        append_row(
            "ALL",
            [item for _, items in sorted(by_building.items()) for item in items],
        )
    return rows


def build_experiment_results() -> list[dict[str, Any]]:
    """Create run records from Phase 6 metrics and archived Step 44 evidence."""
    feature_names = (
        "HtSpace_kWh_day;Tout_mean_C;SolGlob_kWh_m2_day;WindSpd_mean_m_s"
    )
    rows: list[dict[str, Any]] = []

    def add(
        experiment_id: str,
        method: str,
        building_ids: list[int],
        train_samples: Any,
        validation_samples: Any,
        test_samples: Any,
        *,
        client_count: Any = "",
        seed: Any = "",
        initial_hash: Any = "",
        optimizer: Any = "",
        loss: Any = "",
        learning_rate: Any = "",
        batch_size: Any = "",
        epoch_limit: Any = "",
        selected_epochs: Any = "",
        rounds: Any = "",
        local_epochs: Any = "",
        checkpoint_selection: Any = "",
        checkpoint: Any = "",
        run_status: str,
        duration: Any = "",
        duration_scope: str = "",
        round_seconds: Any = "",
        clientapp_compute_seconds: Any = "",
        success: Any = "",
        failures: Any = "",
        val_mae: Any = "",
        val_rmse: Any = "",
        inbound_kb: Any = "",
        outbound_kb: Any = "",
        source: str,
        notes: str = "",
    ) -> None:
        rows.append(
            {
                "experiment_id": experiment_id,
                "method": method,
                "client_count": client_count,
                "building_ids": ";".join(str(value) for value in building_ids),
                "training_samples": train_samples,
                "validation_samples": validation_samples,
                "test_samples": test_samples,
                "random_seed": seed,
                "initial_model_sha256": initial_hash,
                "architecture": "DailyHeatingCNN (Step 31)" if "cnn" in method else "",
                "features": feature_names if "cnn" in method else "",
                "input_shape": "4x7" if "cnn" in method else "",
                "optimizer": optimizer,
                "loss": loss,
                "learning_rate": learning_rate,
                "batch_size": batch_size,
                "epoch_limit": epoch_limit,
                "selected_epochs": selected_epochs,
                "communication_rounds": rounds,
                "local_epochs": local_epochs,
                "checkpoint_selection": checkpoint_selection,
                "checkpoint_reference": checkpoint,
                "checkpoint_available": _all_checkpoints_exist(checkpoint),
                "run_status": run_status,
                "duration_seconds": duration,
                "duration_scope": duration_scope,
                "round_seconds": round_seconds,
                "clientapp_compute_seconds": clientapp_compute_seconds,
                "successful_clients": success,
                "failed_clients": failures,
                "validation_mae_kwh_day": val_mae,
                "validation_rmse_kwh_day": val_rmse,
                "flower_reported_inbound_kb": inbound_kb,
                "flower_reported_outbound_kb": outbound_kb,
                "source": source,
                "notes": notes,
            }
        )

    for step, filename, method, count in (
        ("step32", "step32_building_6479/metrics.json", "single_building_cnn", 1),
        ("step33", "step33/metrics.json", "centralized_cnn", 4),
        ("step34", "step34/metrics.json", "local_only_cnn", 4),
    ):
        metrics = json.loads((PHASE6 / filename).read_text(encoding="utf-8"))
        config = metrics["training_config"]
        buildings = metrics["building_ids"]
        selected_epochs = (
            metrics.get("best_epoch", "")
            if step != "step34"
            else ";".join(
                f"{building}:{metrics['per_building'][str(building)]['best_epoch']}"
                for building in buildings
            )
        )
        if step == "step32":
            checkpoint = "results/phase6/step32_building_6479/best_model.pt"
            training_samples = 203
            validation_samples = 59
            test_samples = 45
            validation = metrics.get("best_validation_rmse_kwh", "")
            val_mae = metrics.get("best_validation_mae_kwh", "")
            val_rmse = validation
        else:
            checkpoint = (
                "results/phase6/step33/best_model.pt"
                if step == "step33"
                else ";".join(
                    f"results/phase6/step34/building_{building}/best_model.pt"
                    for building in buildings
                )
            )
            training_samples = sum(
                item["training_samples"] for item in metrics["per_building"].values()
            )
            validation_samples = sum(
                item["validation_samples"] for item in metrics["per_building"].values()
            )
            test_samples = sum(
                item["test_samples"] for item in metrics["per_building"].values()
            )
            val_mae = metrics["aggregate"]["validation"]["mae_kwh"]
            val_rmse = metrics["aggregate"]["validation"]["rmse_kwh"]
        add(
            f"{step}-{method}-{count}buildings-seed{config['seed']}",
            method,
            buildings,
            training_samples,
            validation_samples,
            test_samples,
            client_count=count if step == "step34" else "",
            seed=config["seed"],
            optimizer=config["optimizer"],
            loss=config["loss"],
            learning_rate=config["learning_rate"],
            batch_size=config["batch_size"],
            epoch_limit=config["epochs"],
            selected_epochs=selected_epochs,
            checkpoint_selection=config["checkpoint_selection"],
            checkpoint=checkpoint,
            run_status="completed_local_training",
            duration=metrics.get("duration_seconds", ""),
            duration_scope="Phase 6 local pipeline; not Raspberry Pi timing",
            val_mae=val_mae,
            val_rmse=val_rmse,
            source=f"results/phase6/{filename}",
            notes=(
                "CPU environment and start/end timestamps are not recorded."
                if step in {"step32", "step33", "step34"}
                else ""
            ),
        )

    manifest = json.loads((STEP44 / "run_manifest.json").read_text(encoding="utf-8"))
    mapping = json.loads(
        (ROOT / "configs" / "raspberry-pi-clients.json").read_text(encoding="utf-8")
    )
    for run in manifest["runs"]:
        count = int(run["clients"])
        buildings = [
            item["building_id"]
            for item in mapping["profiles"][str(count)]
        ]
        config_path = (
            ROOT / "configs" / "federated-training.json"
            if count == 2
            else STEP44
            / "controller_snapshot"
            / "configs"
            / f"federated-training-step44-physical-{count}clients.json"
        )
        config = json.loads(config_path.read_text(encoding="utf-8"))
        checkpoint = (
            ""
            if count == 2
            else f"docs/phase8/step44/artifacts/{count}-clients/checkpoints/global_best.pt"
        )
        add(
            f"step{43 if count == 2 else 44}-physical-{count}clients",
            "fedavg_cnn",
            buildings,
            run["train_examples"],
            run["validation_examples"],
            45 * count,
            client_count=count,
            seed=config["random_seed"],
            initial_hash=run.get("initial_model_sha256") or "",
            optimizer="Adam",
            loss="MSE on Phase 5 normalized targets",
            learning_rate=config["learning_rate"],
            batch_size=config["batch_size"],
            rounds=config["num_rounds"],
            local_epochs=config["local_epochs"],
            checkpoint_selection="lowest global validation RMSE"
            if count > 2
            else "",
            checkpoint=checkpoint,
            run_status="completed_physical_run",
            round_seconds=run.get("round_seconds") or "",
            clientapp_compute_seconds=run.get(
                "clientapp_compute_seconds_reported", ""
            ),
            success=run.get("successful_clients", count),
            failures=run.get("client_failures", 0),
            val_mae=run["mae_kwh_day"],
            val_rmse=run["rmse_kwh_day"],
            inbound_kb=run.get("inbound_kb_reported") or "",
            outbound_kb=run.get("outbound_kb_reported") or "",
            source=run["result_source"],
            notes=(
                "Two-client checkpoint and round duration are not archived; "
                "reported network units are retained as KB, not converted."
                if count == 2
                else (
                    "One physical round; run metadata incorrectly says "
                    "physical_deployment=false. Local training budget differs "
                    "from Phase 6."
                )
            ),
        )

    for method, display in (
        ("persistence", "Step 30 previous-day persistence"),
        ("weekly_seasonal_naive", "Step 30 weekly seasonal naive"),
    ):
        add(
            f"step30-{method}-4buildings-test",
            method,
            [6479, 6480, 6481, 6482],
            "",
            "",
            180,
            run_status="evaluated_existing_baseline",
            checkpoint_selection="not applicable; deterministic lag rule",
            source="results/phase6/step33/comparison.csv",
            notes=display,
        )
    return rows


def build_hardware_metrics(monitor_directory: Path) -> list[dict[str, Any]]:
    """Normalize archived physical timings and optional /proc sample logs."""
    rows: list[dict[str, Any]] = []
    manifest = json.loads((STEP44 / "run_manifest.json").read_text(encoding="utf-8"))
    for run in manifest["runs"]:
        count = int(run["clients"])
        experiment_id = (
            "step43-physical-2clients"
            if count == 2
            else f"step44-physical-{count}clients"
        )
        if count == 2:
            rows.append(
                _hardware_row(
                    experiment_id=experiment_id,
                    client_count=count,
                    stage="experiment_summary",
                    elapsed_seconds="",
                    reported_inbound_kb=run.get("inbound_kb_reported", ""),
                    reported_outbound_kb=run.get("outbound_kb_reported", ""),
                    client_status="completed",
                    successful_clients=run.get("successful_clients", count),
                    failed_clients=run.get("client_failures", 0),
                    source=run["result_source"],
                    notes=(
                        "ClientApp compute time and aggregate network KB are reported "
                        "in experiment_results.csv; no per-client timings, CPU/RAM "
                        "samples, exact network byte counts, or comparable round time."
                    ),
                )
            )
            continue
        artifact_dir = STEP44 / "artifacts" / f"{count}-clients"
        client_path = artifact_dir / "client_metrics.jsonl"
        round_path = artifact_dir / "round_metrics.jsonl"
        clients = _read_jsonl(client_path)
        rounds = _read_jsonl(round_path)
        train_records = [
            item
            for item in clients
            if item.get("phase") == "train" and item.get("round") == 1
        ]
        for item in clients:
            rows.append(
                _hardware_row(
                    experiment_id=experiment_id,
                    client_count=count,
                    physical_pi_id=item.get("physical_pi_id", ""),
                    logical_client_id=item.get("logical_client_id", ""),
                    building_id=item.get("building_id", ""),
                    round_number=item.get("round", ""),
                    stage=f"client_{item.get('phase', 'unknown')}",
                    client_training_seconds=(
                        item.get("training_seconds", "")
                        if item.get("phase") == "train"
                        else ""
                    ),
                    client_status=item.get("status", ""),
                    error=item.get("error", ""),
                    retry_count=item.get("retry_count", ""),
                    successful_clients=(
                        1 if item.get("status") == "succeeded" else 0
                    ),
                    failed_clients=(0 if item.get("status") == "succeeded" else 1),
                    source=f"docs/phase8/step44/artifacts/{count}-clients/client_metrics.jsonl",
                    notes=(
                        "training_seconds is only the ClientApp local training loop "
                        "plus final train-loss pass; excludes data loading, model "
                        "serialization, network and validation."
                        if item.get("phase") == "train"
                        else "No per-client evaluation duration was recorded."
                    ),
                )
            )
        if len(rounds) != 1:
            raise ValueError(f"Expected one archived round for {count} clients")
        round_record = rounds[0]
        rows.append(
            _hardware_row(
                experiment_id=experiment_id,
                client_count=count,
                round_number=round_record["round"],
                stage="federated_round",
                elapsed_seconds=round_record.get("total_round_seconds", ""),
                server_aggregation_seconds=round_record.get("aggregation_seconds", ""),
                client_status=round_record.get("aggregation_status", ""),
                error="",
                retry_count=0,
                successful_clients=len(round_record.get("successful_clients", [])),
                failed_clients=len(round_record.get("failures", [])),
                source=f"docs/phase8/step44/artifacts/{count}-clients/round_metrics.jsonl",
                notes=(
                    f"{len(train_records)} successful training clients; "
                    f"{len(round_record.get('validation_clients', []))} successful "
                    "validation clients. Total round time includes orchestration and "
                    "communication; phase timings are not fully instrumented."
                ),
            )
        )

    if monitor_directory.is_dir():
        for path in sorted(monitor_directory.glob("*.csv")):
            rows.extend(_read_monitor_rows(path))
    return rows


def _hardware_row(
    *,
    experiment_id: str,
    client_count: int,
    physical_pi_id: Any = "",
    logical_client_id: Any = "",
    building_id: Any = "",
    round_number: Any = "",
    stage: str,
    elapsed_seconds: Any = "",
    client_training_seconds: Any = "",
    server_aggregation_seconds: Any = "",
    client_status: Any = "",
    error: Any = "",
    retry_count: Any = "",
    reported_inbound_kb: Any = "",
    reported_outbound_kb: Any = "",
    successful_clients: Any = "",
    failed_clients: Any = "",
    source: str,
    notes: str,
) -> dict[str, Any]:
    return {
        "experiment_id": experiment_id,
        "learning_method": "fedavg_cnn",
        "client_count": client_count,
        "physical_pi_id": physical_pi_id,
        "logical_client_id": logical_client_id,
        "building_id": building_id,
        "round": round_number,
        "stage": stage,
        "timestamp_utc": "",
        "monotonic_seconds": "",
        "elapsed_seconds": elapsed_seconds,
        "client_training_seconds": client_training_seconds,
        "server_aggregation_seconds": server_aggregation_seconds,
        "process_cpu_percent_one_core": "",
        "host_cpu_percent": "",
        "process_cpu_avg_percent_one_core": "",
        "process_cpu_peak_percent_one_core": "",
        "host_cpu_avg_percent": "",
        "host_cpu_peak_percent": "",
        "logical_cpu_cores": "",
        "process_rss_mib": "",
        "process_peak_rss_mib": "",
        "system_ram_total_mib": "",
        "system_ram_available_mib": "",
        "system_ram_available_min_mib": "",
        "network_rx_bytes": "",
        "network_tx_bytes": "",
        "network_scope": "",
        "measurement_sample_count": "",
        "reported_inbound_kb": reported_inbound_kb,
        "reported_outbound_kb": reported_outbound_kb,
        "successful_clients": successful_clients,
        "failed_clients": failed_clients,
        "client_status": client_status,
        "error": error,
        "retry_count": retry_count,
        "source": source,
        "notes": notes,
    }


def _read_monitor_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {
            "timestamp_utc",
            "monotonic_seconds",
            "experiment_id",
            "learning_method",
            "physical_pi_id",
            "logical_client_id",
            "building_id",
            "round",
            "stage",
            "process_cpu_percent_one_core",
            "host_cpu_percent",
            "logical_cpu_cores",
            "process_rss_mib",
            "system_ram_total_mib",
            "system_ram_available_mib",
            "network_rx_bytes_system",
            "network_tx_bytes_system",
            "network_interface_scope",
        }
        if reader.fieldnames is None or required - set(reader.fieldnames):
            raise ValueError(f"Unsupported resource-monitor CSV schema: {path}")
        samples = list(reader)
        if not samples:
            raise ValueError(f"Resource-monitor CSV has no samples: {path}")
        normalized = []
        prior_rx = prior_tx = None
        process_cpu_values = []
        host_cpu_values = []
        rss_values = []
        available_values = []
        rx_total = tx_total = 0
        for item in samples:
            rx = int(item["network_rx_bytes_system"])
            tx = int(item["network_tx_bytes_system"])
            rx_delta = "" if prior_rx is None else rx - prior_rx
            tx_delta = "" if prior_tx is None else tx - prior_tx
            if (rx_delta != "" and rx_delta < 0) or (tx_delta != "" and tx_delta < 0):
                raise ValueError(f"Network counters decreased in {path}")
            if rx_delta != "":
                rx_total += rx_delta
                tx_total += tx_delta
            prior_rx, prior_tx = rx, tx
            process_cpu = _optional_float(item["process_cpu_percent_one_core"])
            host_cpu = _optional_float(item["host_cpu_percent"])
            rss = float(item["process_rss_mib"])
            available = float(item["system_ram_available_mib"])
            if process_cpu is not None:
                process_cpu_values.append(process_cpu)
            if host_cpu is not None:
                host_cpu_values.append(host_cpu)
            rss_values.append(rss)
            available_values.append(available)
            normalized.append(
                {
                    "experiment_id": item["experiment_id"],
                    "learning_method": item["learning_method"],
                    "client_count": "",
                    "physical_pi_id": item["physical_pi_id"],
                    "logical_client_id": item["logical_client_id"],
                    "building_id": item["building_id"],
                    "round": item["round"],
                    "stage": f"resource_sample_{item['stage']}",
                    "timestamp_utc": item["timestamp_utc"],
                    "monotonic_seconds": item["monotonic_seconds"],
                    "elapsed_seconds": "",
                    "client_training_seconds": "",
                    "server_aggregation_seconds": "",
                    "process_cpu_percent_one_core": item[
                        "process_cpu_percent_one_core"
                    ],
                    "host_cpu_percent": item["host_cpu_percent"],
                    "logical_cpu_cores": item["logical_cpu_cores"],
                    "process_rss_mib": item["process_rss_mib"],
                    "system_ram_total_mib": item["system_ram_total_mib"],
                    "system_ram_available_mib": item["system_ram_available_mib"],
                    "network_rx_bytes": rx_delta,
                    "network_tx_bytes": tx_delta,
                    "network_scope": item["network_interface_scope"],
                    "measurement_sample_count": 1,
                    "reported_inbound_kb": "",
                    "reported_outbound_kb": "",
                    "successful_clients": "",
                    "failed_clients": "",
                    "client_status": "sampled",
                    "error": "",
                    "retry_count": "",
                    "source": _source_reference(path),
                    "notes": (
                        "System-wide interface counters; not attributable to "
                        "this process. Process CPU is normalized to one core."
                    ),
                }
            )
        elapsed = float(samples[-1]["monotonic_seconds"]) - float(
            samples[0]["monotonic_seconds"]
        )
        normalized.append(
            {
                **{field: "" for field in HARDWARE_FIELDS},
                "experiment_id": samples[0]["experiment_id"],
                "learning_method": samples[0]["learning_method"],
                "physical_pi_id": samples[0]["physical_pi_id"],
                "logical_client_id": samples[0]["logical_client_id"],
                "building_id": samples[0]["building_id"],
                "round": samples[0]["round"],
                "stage": f"resource_summary_{samples[0]['stage']}",
                "timestamp_utc": samples[-1]["timestamp_utc"],
                "monotonic_seconds": samples[-1]["monotonic_seconds"],
                "elapsed_seconds": f"{elapsed:.6f}",
                "client_training_seconds": "",
                "process_cpu_avg_percent_one_core": (
                    f"{statistics.mean(process_cpu_values):.6f}"
                    if process_cpu_values
                    else ""
                ),
                "process_cpu_peak_percent_one_core": (
                    f"{max(process_cpu_values):.6f}" if process_cpu_values else ""
                ),
                "host_cpu_avg_percent": (
                    f"{statistics.mean(host_cpu_values):.6f}" if host_cpu_values else ""
                ),
                "host_cpu_peak_percent": (
                    f"{max(host_cpu_values):.6f}" if host_cpu_values else ""
                ),
                "logical_cpu_cores": samples[-1]["logical_cpu_cores"],
                "process_peak_rss_mib": f"{max(rss_values):.6f}",
                "system_ram_total_mib": samples[-1]["system_ram_total_mib"],
                "system_ram_available_min_mib": f"{min(available_values):.6f}",
                "network_rx_bytes": rx_total,
                "network_tx_bytes": tx_total,
                "network_scope": samples[-1]["network_interface_scope"],
                "measurement_sample_count": len(samples),
                "client_status": "summarized",
                "retry_count": "",
                "source": _source_reference(path),
                "notes": (
                    "Network byte totals are system-wide non-loopback interface "
                    "counter deltas over the sampled interval; not process-attributed."
                ),
            }
        )
        return normalized


def _optional_float(value: str) -> float | None:
    if value == "":
        return None
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("Monitor CSV contains a non-finite numeric value")
    return result


def _source_reference(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return path.name


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _all_checkpoints_exist(references: Any) -> bool:
    if not references:
        return False
    paths = [Path(value) for value in str(references).split(";")]
    return all(
        (ROOT / path).is_file() if not path.is_absolute() else path.is_file()
        for path in paths
    )


def _write_csv(path: Path, fields: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing result: {path}")
    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def create_figures(
    metric_rows: list[dict[str, Any]],
    prediction_groups: dict[tuple[str, int], list[dict[str, Any]]],
    hardware_rows: list[dict[str, Any]],
    figure_dir: Path,
) -> list[Path]:
    """Create labeled accuracy and physical-runtime plots from observed data."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []
    metric_by_key = {
        (row["method"], row["training_building_count"], row["building_id"]): row
        for row in metric_rows
    }
    primary_methods = (
        "persistence",
        "centralized_cnn",
        "local_only_cnn",
        "fedavg_cnn",
        "weekly_seasonal_naive",
    )
    labels = (
        "Persistence",
        "Centralized CNN",
        "Local-only CNN",
        "FedAvg CNN (4)",
        "Weekly seasonal naive",
    )
    colors = ("#6b7280", "#2563eb", "#059669", "#dc2626", "#7c3aed")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, metric, ylabel, title in zip(
        axes,
        ("mae_kwh_day", "rmse_kwh_day", "r2"),
        ("MAE (kWh/day)", "RMSE (kWh/day)", "R² (dimensionless)"),
        ("Pooled test MAE", "Pooled test RMSE", "Pooled test R²"),
    ):
        values = [
            metric_by_key[
                (method, 4 if method != "single_building_cnn" else 1, "ALL")
            ][metric]
            for method in primary_methods
        ]
        ax.bar(labels, values, color=colors)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", labelrotation=25)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Four-building test comparison · 180 matched dates · seed 42 CNN runs")
    fig.tight_layout()
    generated.append(_save_figure(fig, figure_dir / "comparison_pooled_test_metrics.png"))

    building_ids = [6479, 6480, 6481, 6482]
    building_methods = (
        "persistence",
        "centralized_cnn",
        "local_only_cnn",
        "fedavg_cnn",
        "weekly_seasonal_naive",
    )
    fig, ax = plt.subplots(figsize=(11, 5.5))
    positions = np.arange(len(building_ids))
    width = 0.15
    for index, method in enumerate(building_methods):
        values = [
            metric_by_key[(method, 4, str(building_id))]["mae_kwh_day"]
            for building_id in building_ids
        ]
        ax.bar(
            positions + (index - 2) * width,
            values,
            width,
            label=labels[index],
            color=colors[index],
        )
    ax.set_xticks(positions, [str(value) for value in building_ids])
    ax.set_xlabel("Building ID")
    ax.set_ylabel("Test MAE (kWh/day)")
    ax.set_title("Per-building test MAE · same 45 target dates per building")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    generated.append(_save_figure(fig, figure_dir / "comparison_per_building_mae.png"))

    plot_building = 6479
    fig, ax = plt.subplots(figsize=(12, 5.5))
    actual_records = sorted(
        prediction_groups[("centralized_cnn", 4)],
        key=lambda item: item["target_date"],
    )
    dates = [date.fromisoformat(item["target_date"]) for item in actual_records if item["building_id"] == plot_building]
    actual = [item["actual_kwh"] for item in actual_records if item["building_id"] == plot_building]
    ax.plot(dates, actual, label="Actual", color="black", linewidth=2)
    for method, label, color in zip(primary_methods, labels, colors):
        records = prediction_groups[(method, 4)]
        building_records = sorted(
            [item for item in records if item["building_id"] == plot_building],
            key=lambda item: item["target_date"],
        )
        ax.plot(
            dates,
            [item["predicted_kwh"] for item in building_records],
            label=label,
            color=color,
            linewidth=1.4,
        )
    ax.set_xlabel("Target date")
    ax.set_ylabel("Heating demand (kWh/day)")
    ax.set_title("Test forecasts · building 6479 · 2022-11-07 to 2022-12-21")
    ax.legend(ncol=2)
    ax.grid(alpha=0.25)
    fig.autofmt_xdate()
    fig.tight_layout()
    generated.append(_save_figure(fig, figure_dir / "forecasts_building_6479.png"))

    round_rows = [
        row
        for row in hardware_rows
        if row["stage"] == "federated_round" and row["elapsed_seconds"] not in ("", None)
    ]
    if round_rows:
        round_rows.sort(key=lambda row: int(row["client_count"]))
        client_counts = [int(row["client_count"]) for row in round_rows]
        round_seconds = [float(row["elapsed_seconds"]) for row in round_rows]
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(client_counts, round_seconds, marker="o", label="Recorded total round time")
        ax.set_xlabel("Participating Raspberry Pis (count)")
        ax.set_ylabel("Total round time (s)")
        ax.set_title("Physical FedAvg round runtime · one round per configuration")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        generated.append(_save_figure(fig, figure_dir / "physical_round_runtime.png"))

        fig, ax = plt.subplots(figsize=(9, 5))
        for count in (4, 8, 17):
            train_times = [
                float(row["client_training_seconds"])
                for row in hardware_rows
                if row["client_count"] == count
                and row["stage"] == "client_train"
                and row["client_training_seconds"] not in ("", None)
            ]
            ax.scatter([count] * len(train_times), train_times, alpha=0.75, label=f"{count} clients")
        ax.set_xlabel("Participating Raspberry Pis (count)")
        ax.set_ylabel("ClientApp local training loop (s)")
        ax.set_title("Observed per-client training time · physical Step 44")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        generated.append(_save_figure(fig, figure_dir / "physical_client_training_time.png"))

        validation_counts = [4, 8, 17]
        validation_rmse = [
            _validation_rmse_for_count(count) for count in validation_counts
        ]
        test_rmse = [
            metric_by_key[("fedavg_cnn", count, "ALL")]["rmse_kwh_day"]
            for count in validation_counts
        ]
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(
            validation_counts,
            validation_rmse,
            marker="o",
            label="Global validation RMSE",
        )
        ax.plot(
            validation_counts,
            test_rmse,
            marker="s",
            label="Held-out test RMSE",
        )
        ax.set_xlabel("Participating Raspberry Pis (count; buildings also increase)")
        ax.set_ylabel("RMSE (kWh/day)")
        ax.set_title("FedAvg results by nested building/client profile · one round")
        ax.legend()
        ax.grid(alpha=0.25)
        fig.tight_layout()
        generated.append(
            _save_figure(fig, figure_dir / "fedavg_validation_test_by_profile.png")
        )

        fig, ax = plt.subplots(figsize=(8, 5))
        successes = [
            int(row["successful_clients"] or 0) for row in round_rows
        ]
        failures = [int(row["failed_clients"] or 0) for row in round_rows]
        ax.bar(client_counts, successes, label="Successful clients", color="#059669")
        ax.bar(
            client_counts,
            failures,
            bottom=successes,
            label="Failed clients",
            color="#dc2626",
        )
        ax.set_xlabel("Configured Raspberry Pis (count)")
        ax.set_ylabel("Clients (count)")
        ax.set_title("Physical run participation · one round per configuration")
        ax.legend()
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        generated.append(
            _save_figure(fig, figure_dir / "physical_client_participation.png")
        )

    resource_samples = [
        row
        for row in hardware_rows
        if str(row["stage"]).startswith("resource_sample_")
    ]
    if resource_samples:
        clients = sorted(
            {row["physical_pi_id"] for row in resource_samples if row["physical_pi_id"]}
        )
        fig, ax = plt.subplots(figsize=(10, 5))
        for client in clients:
            samples = sorted(
                [row for row in resource_samples if row["physical_pi_id"] == client],
                key=lambda row: float(row["monotonic_seconds"]),
            )
            times = [
                float(row["monotonic_seconds"])
                - float(samples[0]["monotonic_seconds"])
                for row in samples
            ]
            cpu = [
                _optional_float(row["process_cpu_percent_one_core"])
                for row in samples
            ]
            host_cpu = [
                _optional_float(row["host_cpu_percent"])
                for row in samples
            ]
            ax.plot(times, cpu, label=f"{client} ClientApp process")
            ax.plot(
                times,
                host_cpu,
                linestyle="--",
                alpha=0.65,
                label=f"{client} whole host",
            )
        ax.set_xlabel("Elapsed monitoring time (s)")
        ax.set_ylabel("ClientApp process CPU (% of one core; may exceed 100%)")
        ax.set_title("Raspberry Pi ClientApp CPU utilization during monitored stages")
        ax.legend(title="Physical Pi")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        generated.append(_save_figure(fig, figure_dir / "physical_cpu_over_time.png"))

        fig, ax = plt.subplots(figsize=(10, 5))
        for client in clients:
            samples = sorted(
                [row for row in resource_samples if row["physical_pi_id"] == client],
                key=lambda row: float(row["monotonic_seconds"]),
            )
            times = [
                float(row["monotonic_seconds"])
                - float(samples[0]["monotonic_seconds"])
                for row in samples
            ]
            rss = [float(row["process_rss_mib"]) for row in samples]
            ax.plot(times, rss, label=f"{client} process RSS")
        first = resource_samples[0]
        available = [
            row
            for row in resource_samples
            if row["physical_pi_id"] == first["physical_pi_id"]
        ]
        if available:
            start = float(available[0]["monotonic_seconds"])
            ax.plot(
                [
                    float(row["monotonic_seconds"]) - start
                    for row in available
                ],
                [float(row["system_ram_available_mib"]) for row in available],
                linestyle="--",
                label=f"{first['physical_pi_id']} host available RAM",
            )
        ax.set_xlabel("Elapsed monitoring time (s)")
        ax.set_ylabel("Memory (MiB)")
        ax.set_title("Raspberry Pi process RSS and host available RAM")
        ax.legend(title="Scope")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        generated.append(_save_figure(fig, figure_dir / "physical_memory_over_time.png"))

    return generated


def _validation_rmse_for_count(count: int) -> float:
    records = _read_jsonl(
        STEP44 / "artifacts" / f"{count}-clients" / "round_metrics.jsonl"
    )
    return float(records[0]["global_validation"]["global_val_rmse_kwh_day"])


def _save_figure(fig: Any, path: Path) -> Path:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing figure: {path}")
    fig.savefig(path, dpi=220, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)
    return path


def build_package(output_dir: Path) -> list[Path]:
    """Validate existing evidence and create the Phase 9 tables and figures."""
    scaler, building_data = load_buildings(PROCESSED, SPLIT_FILE, list(BUILDINGS))
    expected_actuals: dict[tuple[int, str], float] = {}
    for building_id, building in building_data.items():
        split = building.splits["test"]
        actual = scaler.inverse_target(split.y).reshape(-1)
        expected_actuals.update(
            {
                (building_id, target_date): float(value)
                for target_date, value in zip(split.dates, actual)
            }
        )
    groups = _build_prediction_groups(expected_actuals, building_data, scaler)
    metrics = build_prediction_metrics(groups)
    experiments = build_experiment_results()
    hardware = build_hardware_metrics(output_dir / "hardware_monitor_logs")

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "experiment_results.csv", EXPERIMENT_FIELDS, experiments)
    _write_csv(output_dir / "prediction_metrics.csv", METRIC_FIELDS, metrics)
    _write_csv(output_dir / "hardware_metrics.csv", HARDWARE_FIELDS, hardware)
    figures = create_figures(metrics, groups, hardware, output_dir / "figures")
    return [
        output_dir / "experiment_results.csv",
        output_dir / "prediction_metrics.csv",
        output_dir / "hardware_metrics.csv",
        *figures,
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results" / "phase9",
        help="Destination for generated CSVs/figures; existing output files are not overwritten",
    )
    args = parser.parse_args()
    for path in build_package(args.output_dir):
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
