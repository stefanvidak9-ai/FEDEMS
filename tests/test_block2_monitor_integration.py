"""Tests for Block 2 automatic hardware monitoring."""

from pathlib import Path
import ast

import pytest

from deployment.flower_train import hardware_monitor as monitor


ARGS = {
    "experiment_id": "block2-test",
    "physical_pi_id": "node-52",
    "building_id": 6479,
    "mapping_profile": 4,
    "round_number": 1,
    "stage": "train",
}


class FakeProcess:
    def __init__(self, command, **kwargs):
        self.command = command
        self.returncode = None
        self.stopped = False
        self.stop_detected = False

        self.output = Path(
            command[command.index("--output") + 1]
        )
        self.stop_file = Path(
            command[command.index("--stop-file") + 1]
        )
        self.output.write_text("timestamp_utc\nfake-sample\n")

    def poll(self):
        return None

    def communicate(self, timeout=None):
        self.stopped = True
        self.stop_detected = self.stop_file.exists()
        self.returncode = 0
        return "", ""

    def terminate(self):
        self.returncode = -15

    def kill(self):
        self.returncode = -9


def setup_monitor(monkeypatch, tmp_path):
    monkeypatch.setenv("FEDEMS_MONITOR_ENABLED", "1")
    monkeypatch.setenv(
        "FEDEMS_MONITOR_OUTPUT_DIR", str(tmp_path)
    )
    monkeypatch.setenv(
        "FEDEMS_MAPPING_FILE",
        str(Path("configs/raspberry-pi-clients.json").resolve()),
    )
    monkeypatch.setattr(monitor.sys, "platform", "linux")

    processes = []

    def fake_popen(command, **kwargs):
        process = FakeProcess(command, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(monitor.subprocess, "Popen", fake_popen)
    return processes


def test_monitor_disabled_by_default(monkeypatch, tmp_path):
    monkeypatch.delenv("FEDEMS_MONITOR_ENABLED", raising=False)
    monkeypatch.setenv(
        "FEDEMS_MONITOR_OUTPUT_DIR", str(tmp_path)
    )

    with monitor.monitor_stage(**ARGS):
        pass

    assert list(tmp_path.iterdir()) == []


def test_monitor_start_stop_and_csv(monkeypatch, tmp_path):
    processes = setup_monitor(monkeypatch, tmp_path)

    with monitor.monitor_stage(**ARGS):
        assert len(processes) == 1

    process = processes[0]
    assert process.stopped
    assert process.stop_detected
    assert process.output.exists()
    assert not process.stop_file.exists()
    assert process.output.read_text().endswith("fake-sample\n")

    command = process.command
    assert command[command.index("--pid") + 1].isdigit()
    assert command[command.index("--experiment-id") + 1] == "block2-test"
    assert command[command.index("--logical-client-id") + 1] == "client-01"


def test_monitor_preserves_csv_on_training_failure(monkeypatch, tmp_path):
    processes = setup_monitor(monkeypatch, tmp_path)

    with pytest.raises(ValueError, match="training failed"):
        with monitor.monitor_stage(**ARGS):
            raise ValueError("training failed")

    assert processes[0].stopped
    assert processes[0].output.exists()
    assert not processes[0].stop_file.exists()


def test_both_client_stages_have_monitoring():
    path = Path("deployment/flower_train/client_app.py")
    tree = ast.parse(path.read_text())

    for function_name in ("train", "evaluate"):
        function = next(
            n for n in tree.body
            if isinstance(n, ast.FunctionDef)
            and n.name == function_name
        )
        assert any(
            isinstance(n, ast.With)
            and isinstance(n.items[0].context_expr, ast.Call)
            and isinstance(n.items[0].context_expr.func, ast.Name)
            and n.items[0].context_expr.func.id == "monitor_stage"
            for n in ast.walk(function)
        )
