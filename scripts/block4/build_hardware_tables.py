import csv
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "results/phase9/block4"
TARGET = ROOT / "docs/phase9/block4"

TABLES = {
    "physical_hardware_by_seed_node.csv": ("hardware_metrics.csv", 12),
    "physical_hardware_by_node.csv": ("hardware_by_node.csv", 4),
    "physical_timing_by_seed.csv": ("round_timing_by_seed.csv", 4),
    "physical_communication_estimate.csv": ("communication_estimate.csv", 3),
    "historical_scalability_metrics.csv": ("scalability_metrics.csv", 4),
}

TARGET.mkdir(parents=True, exist_ok=True)

for original, (final, expected) in TABLES.items():
    source = SOURCE / original
    target = TARGET / final

    with source.open() as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == expected

    if target.exists():
        if target.read_bytes() != source.read_bytes():
            raise ValueError(f"Existing table differs: {target}")
    else:
        shutil.copyfile(source, target)

    print(f"VERIFIED: {target.relative_to(ROOT)} ({len(rows)} records)")
