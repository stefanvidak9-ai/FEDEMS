from __future__ import annotations

import csv
from pathlib import Path

import pytest

from scripts.phase9.pi_resource_monitor import (
    calculate_cpu_percentages,
    parse_cpu_counters,
    parse_meminfo,
    parse_network_counters,
    parse_process_stat,
    read_snapshot,
)


def test_proc_parsers_cpu_memory_network_and_process():
    assert parse_cpu_counters("cpu  10 2 3 80 5 0 0 0\ncpu0 1 0 0 8 0\n") == (
        100,
        85,
    )
    assert parse_meminfo("MemTotal: 2048000 kB\nMemAvailable: 1024000 kB\n") == (
        2000.0,
        1000.0,
    )
    assert parse_network_counters(
        "Inter-| Receive | Transmit\n"
        " face |bytes packets errs drop fifo frame compressed multicast|bytes packets errs drop fifo colls carrier compressed\n"
        " lo: 100 1 0 0 0 0 0 0 100 1 0 0 0 0 0 0\n"
        " eth0: 1000 2 0 0 0 0 0 0 2000 3 0 0 0 0 0 0\n"
    ) == (1000, 2000)
    # Linux stat's command field may contain spaces and parentheses.
    stat = "42 (worker (client)) R " + " ".join(
        str(value) for value in ([0] * 10 + [12, 8] + [0] * 8 + [64])
    )
    assert parse_process_stat(stat) == (20, 64)


def test_cpu_percentages_are_per_core_for_process_and_host_normalized():
    previous = {
        "process_ticks": 10,
        "total_cpu_ticks": 100,
        "idle_cpu_ticks": 80,
        "clock_ticks": 100,
    }
    current = {
        "process_ticks": 60,
        "total_cpu_ticks": 200,
        "idle_cpu_ticks": 150,
        "clock_ticks": 100,
    }
    process_percent, host_percent = calculate_cpu_percentages(
        previous, current, 1.0
    )
    assert process_percent == pytest.approx(50.0)
    assert host_percent == pytest.approx(30.0)
    current["process_ticks"] = 210
    process_percent, _ = calculate_cpu_percentages(previous, current, 1.0)
    assert process_percent == pytest.approx(200.0)


def test_read_snapshot_uses_linux_proc_layout(tmp_path):
    process_dir = tmp_path / "321"
    process_dir.mkdir()
    (process_dir / "stat").write_text(
        "321 (client app) R " + " ".join(
            str(value) for value in ([0] * 10 + [12, 8] + [0] * 8 + [64])
        ),
        encoding="utf-8",
    )
    (tmp_path / "stat").write_text("cpu 10 2 3 80 5 0 0 0\n", encoding="utf-8")
    (tmp_path / "meminfo").write_text(
        "MemTotal: 2048000 kB\nMemAvailable: 1024000 kB\n",
        encoding="utf-8",
    )
    net = tmp_path / "net"
    net.mkdir()
    (net / "dev").write_text(
        "Inter-| Receive | Transmit\n"
        " face |bytes packets errs drop fifo frame compressed multicast|bytes packets errs drop fifo colls carrier compressed\n"
        " eth0: 1000 2 0 0 0 0 0 0 2000 3 0 0 0 0 0 0\n",
        encoding="utf-8",
    )
    snapshot = read_snapshot(
        321,
        tmp_path,
        clock_ticks=100,
        page_size=4096,
    )
    assert snapshot["process_ticks"] == 20
    assert snapshot["process_rss_mib"] == pytest.approx(0.25)
    assert snapshot["total_ram_mib"] == pytest.approx(2000)
    assert snapshot["network_rx_bytes"] == 1000
    assert snapshot["network_tx_bytes"] == 2000
