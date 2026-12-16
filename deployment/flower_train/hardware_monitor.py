"""Opt-in hardware monitoring around physical Flower ClientApp stages."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path


def _safe_label(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}", value
    ):
        raise ValueError(f"Invalid monitoring identifier: {value!r}")
    return value


@contextmanager
def monitor_stage(
    *,
    experiment_id: str | None,
    physical_pi_id: str,
    building_id: int,
    mapping_profile: int,
    round_number: int,
    stage: str,
):
    """Monitor a ClientApp stage when explicitly enabled."""

    if os.environ.get("FEDEMS_MONITOR_ENABLED") != "1":
        yield
        return

    if not sys.platform.startswith("linux"):
        raise RuntimeError("Physical monitoring requires Linux /proc")

    if experiment_id is None:
        raise ValueError("Monitoring requires an experiment ID")

    experiment_id = _safe_label(experiment_id)
    physical_pi_id = _safe_label(physical_pi_id)

    if stage not in {"train", "evaluate"}:
        raise ValueError("Unsupported monitoring stage")

    if round_number < 1:
        raise ValueError("Monitoring round must be positive")

    mapping_path = Path(
        os.environ.get(
            "FEDEMS_MAPPING_FILE",
            "configs/raspberry-pi-clients.json",
        )
    )
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))

    matches = [
        item
        for item in mapping["profiles"][str(mapping_profile)]
        if item["physical_pi_id"] == physical_pi_id
        and item["building_id"] == building_id
    ]

    if len(matches) != 1:
        raise ValueError("Cannot identify a unique monitored client")

    logical_client_id = _safe_label(matches[0]["logical_client_id"])

    root = Path(__file__).resolve().parents[2]
    script = root / "scripts/phase9/pi_resource_monitor.py"

    if not script.is_file():
        raise FileNotFoundError(f"Monitoring script unavailable: {script}")

    output_base = Path(
        os.environ.get(
            "FEDEMS_MONITOR_OUTPUT_DIR",
            "results/phase9/hardware_monitor_logs",
        )
    )

    directory = output_base / experiment_id
    directory.mkdir(parents=True, exist_ok=True)

    output = directory / (
        f"{physical_pi_id}_round-{round_number:03d}_{stage}.csv"
    )
    stop_file = output.with_suffix(".csv.stop")

    if output.exists() or stop_file.exists():
        raise FileExistsError(
            f"Monitoring output or stop file already exists: {output}"
        )

    interval = float(
        os.environ.get("FEDEMS_MONITOR_INTERVAL_SECONDS", "0.25")
    )
    if not 0 < interval <= 5:
        raise ValueError("Monitoring interval must be within (0, 5] seconds")

    command = [
        sys.executable,
        str(script),
        "--pid", str(os.getpid()),
        "--experiment-id", experiment_id,
        "--physical-pi-id", physical_pi_id,
        "--logical-client-id", logical_client_id,
        "--building-id", str(building_id),
        "--round", str(round_number),
        "--stage", stage,
        "--interval-seconds", str(interval),
        "--duration-seconds", "7200",
        "--output", str(output),
        "--stop-file", str(stop_file),
    ]

    process = subprocess.Popen(
        command,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )

    try:
        deadline = time.monotonic() + 5.0

        while not (output.is_file() and output.stat().st_size > 0):
            if process.poll() is not None:
                _, error = process.communicate()
                raise RuntimeError(
                    f"Hardware monitor failed to start: {error}"
                )
            if time.monotonic() >= deadline:
                raise RuntimeError("Hardware monitor startup timed out")
            time.sleep(0.02)

        yield

    finally:
        stop_file.touch()

        try:
            _, error = process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                _, error = process.communicate(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                _, error = process.communicate()

        stop_file.unlink(missing_ok=True)

        if process.returncode != 0 and sys.exc_info()[0] is None:
            raise RuntimeError(
                f"Hardware monitor exited unsuccessfully: {error}"
            )
