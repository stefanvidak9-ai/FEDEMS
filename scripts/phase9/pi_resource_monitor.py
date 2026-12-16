"""Lightweight Linux /proc sampler for a FEDEMS client process and host."""

from __future__ import annotations

import argparse
import csv
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


FIELDNAMES = (
    "timestamp_utc",
    "monotonic_seconds",
    "experiment_id",
    "learning_method",
    "physical_pi_id",
    "logical_client_id",
    "building_id",
    "round",
    "stage",
    "pid",
    "process_cpu_percent_one_core",
    "host_cpu_percent",
    "logical_cpu_cores",
    "process_rss_mib",
    "system_ram_total_mib",
    "system_ram_available_mib",
    "network_rx_bytes_system",
    "network_tx_bytes_system",
    "network_interface_scope",
    "monitor_cpu_seconds",
)


def parse_cpu_counters(text: str) -> tuple[int, int]:
    """Return total and idle Linux CPU ticks from the aggregate /proc/stat row."""
    first_line = text.splitlines()[0].split()
    if not first_line or first_line[0] != "cpu" or len(first_line) < 5:
        raise ValueError("Expected the aggregate cpu row in /proc/stat")
    values = [int(value) for value in first_line[1:]]
    # Guest and guest_nice are already included in user/nice in /proc/stat.
    total = sum(values[:8])
    idle = values[3] + (values[4] if len(values) > 4 else 0)
    return total, idle


def parse_process_stat(text: str) -> tuple[int, int]:
    """Return process CPU ticks and resident pages from /proc/<pid>/stat."""
    closing_parenthesis = text.rfind(")")
    if closing_parenthesis < 0:
        raise ValueError("Malformed process stat: missing command terminator")
    fields = text[closing_parenthesis + 1 :].split()
    if len(fields) <= 21:
        raise ValueError("Malformed process stat: missing CPU or RSS fields")
    return int(fields[11]) + int(fields[12]), int(fields[21])


def parse_meminfo(text: str) -> tuple[float, float]:
    """Return total and available RAM in MiB from /proc/meminfo."""
    values: dict[str, int] = {}
    for line in text.splitlines():
        key, separator, remainder = line.partition(":")
        if not separator:
            continue
        parts = remainder.split()
        if parts and key in {"MemTotal", "MemAvailable"}:
            values[key] = int(parts[0])
    if "MemTotal" not in values or "MemAvailable" not in values:
        raise ValueError("/proc/meminfo must include MemTotal and MemAvailable")
    return values["MemTotal"] / 1024, values["MemAvailable"] / 1024


def parse_network_counters(text: str) -> tuple[int, int]:
    """Sum received/transmitted bytes over non-loopback interfaces."""
    received = 0
    transmitted = 0
    for line in text.splitlines()[2:]:
        interface, separator, counters = line.partition(":")
        if not separator:
            continue
        if interface.strip() == "lo":
            continue
        values = counters.split()
        if len(values) < 9:
            raise ValueError("Malformed interface counters in /proc/net/dev")
        received += int(values[0])
        transmitted += int(values[8])
    return received, transmitted


def read_snapshot(
    pid: int,
    proc_root: str | Path = "/proc",
    *,
    clock_ticks: int | None = None,
    page_size: int | None = None,
) -> dict[str, Any]:
    """Read one process/host snapshot without requiring third-party packages."""
    root = Path(proc_root)
    process_ticks, resident_pages = parse_process_stat(
        (root / str(pid) / "stat").read_text(encoding="utf-8")
    )
    total_ram_mib, available_ram_mib = parse_meminfo(
        (root / "meminfo").read_text(encoding="utf-8")
    )
    received, transmitted = parse_network_counters(
        (root / "net" / "dev").read_text(encoding="utf-8")
    )
    total_cpu_ticks, idle_cpu_ticks = parse_cpu_counters(
        (root / "stat").read_text(encoding="utf-8")
    )
    return {
        "process_ticks": process_ticks,
        "process_rss_mib": resident_pages
        * (page_size or os.sysconf("SC_PAGE_SIZE"))
        / (1024 * 1024),
        "total_ram_mib": total_ram_mib,
        "available_ram_mib": available_ram_mib,
        "network_rx_bytes": received,
        "network_tx_bytes": transmitted,
        "total_cpu_ticks": total_cpu_ticks,
        "idle_cpu_ticks": idle_cpu_ticks,
        "logical_cpu_cores": os.cpu_count() or 1,
        "clock_ticks": clock_ticks or os.sysconf("SC_CLK_TCK"),
    }


def calculate_cpu_percentages(
    previous: dict[str, Any],
    current: dict[str, Any],
    elapsed_seconds: float,
) -> tuple[float | None, float | None]:
    """Return process CPU (% of one core) and host CPU (% of total capacity)."""
    if elapsed_seconds <= 0:
        raise ValueError("elapsed_seconds must be positive")
    process_delta = current["process_ticks"] - previous["process_ticks"]
    total_delta = current["total_cpu_ticks"] - previous["total_cpu_ticks"]
    idle_delta = current["idle_cpu_ticks"] - previous["idle_cpu_ticks"]
    if process_delta < 0 or total_delta <= 0 or idle_delta < 0:
        raise ValueError("CPU counters decreased or did not advance")
    process_percent = (
        100.0 * process_delta / current["clock_ticks"] / elapsed_seconds
    )
    host_percent = 100.0 * (total_delta - idle_delta) / total_delta
    return process_percent, min(100.0, max(0.0, host_percent))


def sample_process(
    *,
    pid: int,
    experiment_id: str,
    physical_pi_id: str,
    logical_client_id: str,
    building_id: int,
    round_number: int,
    stage: str,
    interval_seconds: float,
    duration_seconds: float,
    output: str | Path,
    proc_root: str | Path = "/proc",
    stop_file: str | Path | None = None,
) -> None:
    """Write timestamped resource samples; existing output files are preserved."""
    if pid < 1:
        raise ValueError("pid must be positive")
    if interval_seconds <= 0 or duration_seconds <= 0:
        raise ValueError("sampling interval and duration must be positive")
    if not all((experiment_id, physical_pi_id, logical_client_id, stage)):
        raise ValueError("experiment, Pi, client and stage labels are required")

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    stop_path = Path(stop_file) if stop_file is not None else None
    start = time.monotonic()
    monitor_cpu_start = time.process_time()
    previous = read_snapshot(pid, proc_root)

    with output_path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerow(
            _sample_row(
                previous,
                None,
                None,
                start,
                monitor_cpu_start,
                pid,
                experiment_id,
                physical_pi_id,
                logical_client_id,
                building_id,
                round_number,
                stage,
            )
        )
        file.flush()

        while True:
            if stop_path is not None and stop_path.exists():
                break
            remaining = duration_seconds - (time.monotonic() - start)
            if remaining <= 0:
                break
            time.sleep(min(interval_seconds, remaining))
            if stop_path is not None and stop_path.exists():
                break
            now = time.monotonic()
            current = read_snapshot(pid, proc_root)
            process_cpu, host_cpu = calculate_cpu_percentages(
                previous,
                current,
                now - (previous["_sample_monotonic"] if "_sample_monotonic" in previous else start),
            )
            previous = current
            previous["_sample_monotonic"] = now
            writer.writerow(
                _sample_row(
                    current,
                    process_cpu,
                    host_cpu,
                    now,
                    monitor_cpu_start,
                    pid,
                    experiment_id,
                    physical_pi_id,
                    logical_client_id,
                    building_id,
                    round_number,
                    stage,
                )
            )
            file.flush()


def _sample_row(
    snapshot: dict[str, Any],
    process_cpu: float | None,
    host_cpu: float | None,
    monotonic_seconds: float,
    monitor_cpu_start: float,
    pid: int,
    experiment_id: str,
    physical_pi_id: str,
    logical_client_id: str,
    building_id: int,
    round_number: int,
    stage: str,
) -> dict[str, Any]:
    return {
        "timestamp_utc": datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z"),
        "monotonic_seconds": f"{monotonic_seconds:.6f}",
        "experiment_id": experiment_id,
        "learning_method": "fedavg_cnn",
        "physical_pi_id": physical_pi_id,
        "logical_client_id": logical_client_id,
        "building_id": building_id,
        "round": round_number,
        "stage": stage,
        "pid": pid,
        "process_cpu_percent_one_core": _format_optional(process_cpu),
        "host_cpu_percent": _format_optional(host_cpu),
        "logical_cpu_cores": snapshot["logical_cpu_cores"],
        "process_rss_mib": f"{snapshot['process_rss_mib']:.6f}",
        "system_ram_total_mib": f"{snapshot['total_ram_mib']:.6f}",
        "system_ram_available_mib": f"{snapshot['available_ram_mib']:.6f}",
        "network_rx_bytes_system": snapshot["network_rx_bytes"],
        "network_tx_bytes_system": snapshot["network_tx_bytes"],
        "network_interface_scope": "all_non_loopback_interfaces_system_wide",
        "monitor_cpu_seconds": f"{time.process_time() - monitor_cpu_start:.6f}",
    }


def _format_optional(value: float | None) -> str:
    return "" if value is None else f"{value:.6f}"


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", type=int, required=True, help="ClientApp worker process PID")
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--physical-pi-id", required=True)
    parser.add_argument("--logical-client-id", required=True)
    parser.add_argument("--building-id", type=int, required=True)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--stage", choices=("train", "evaluate", "round"), required=True)
    parser.add_argument("--interval-seconds", type=float, default=1.0)
    parser.add_argument("--duration-seconds", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stop-file", type=Path)
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    sample_process(
        pid=args.pid,
        experiment_id=args.experiment_id,
        physical_pi_id=args.physical_pi_id,
        logical_client_id=args.logical_client_id,
        building_id=args.building_id,
        round_number=args.round,
        stage=args.stage,
        interval_seconds=args.interval_seconds,
        duration_seconds=args.duration_seconds,
        output=args.output,
        stop_file=args.stop_file,
    )


if __name__ == "__main__":
    main()
