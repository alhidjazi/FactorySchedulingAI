"""Linux process resource monitoring for reproducible benchmarks."""

from __future__ import annotations

import csv
import math
import statistics
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import ClassVar


@dataclass(frozen=True)
class ResourceSample:
    """A single process resource measurement."""

    timestamp: float
    rss_mib: float
    pss_mib: float
    uss_mib: float
    peak_rss_mib: float
    swap_mib: float
    threads: int
    fds: int

    def to_dict(self) -> dict[str, float | int]:
        """Return a serializable resource measurement."""
        return asdict(self)


class ProcessResourceMonitor:
    """Read process resource metrics from the Linux proc filesystem."""

    KIB_PER_MIB: ClassVar[int] = 1024

    def __init__(
        self,
        pid: int,
        proc_root: Path = Path("/proc"),
    ) -> None:
        if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
            raise ValueError("PID must be a positive integer.")

        self.pid = pid
        self.proc_root = Path(proc_root)
        self.proc_path = self.proc_root / str(pid)

        self._validate_process()
        self._start_time = self._read_start_time()

    def _validate_process(self) -> None:
        """Verify that the target process exists."""
        if not self.proc_path.is_dir():
            raise ProcessLookupError(
                f"Process {self.pid} does not exist."
            )

    def _read_start_time(self) -> int:
        """Read the process start time to detect PID reuse."""
        content = (self.proc_path / "stat").read_text(
            encoding="utf-8"
        )

        closing_parenthesis = content.rfind(")")

        if closing_parenthesis == -1:
            raise ValueError("Invalid process stat format.")

        values = content[closing_parenthesis + 1:].split()

        if len(values) <= 19:
            raise ValueError("Incomplete process stat data.")

        return int(values[19])

    def _validate_identity(self) -> None:
        """Ensure the PID still belongs to the original process."""
        self._validate_process()

        if self._read_start_time() != self._start_time:
            raise ProcessLookupError(
                f"Process identity changed for PID {self.pid}."
            )

    def _read_values(
        self,
        filename: str,
    ) -> dict[str, int]:
        """Parse numeric fields from a proc status file."""
        path = self.proc_path / filename

        values: dict[str, int] = {}

        for line in path.read_text(
            encoding="utf-8"
        ).splitlines():
            if ":" not in line:
                continue

            key, value = line.split(":", 1)
            parts = value.strip().split()

            if parts and parts[0].isdigit():
                values[key] = int(parts[0])

        return values

    @staticmethod
    def _required_value(
        values: dict[str, int],
        key: str,
    ) -> int:
        """Return a required metric without silently hiding errors."""
        if key not in values:
            raise ValueError(
                f"Required process metric is missing: {key}"
            )

        return values[key]

    def _to_mib(self, value: int) -> float:
        """Convert KiB to MiB."""
        return value / self.KIB_PER_MIB

    def sample(self) -> ResourceSample:
        """Collect a resource sample for the target process."""
        self._validate_identity()

        status = self._read_values("status")
        memory = self._read_values("smaps_rollup")

        rss = self._required_value(memory, "Rss")
        pss = self._required_value(memory, "Pss")

        private_clean = self._required_value(
            memory,
            "Private_Clean",
        )

        private_dirty = self._required_value(
            memory,
            "Private_Dirty",
        )

        peak_rss = self._required_value(status, "VmHWM")
        swap = self._required_value(memory, "Swap")
        threads = self._required_value(status, "Threads")

        fds = sum(
            1 for _ in (self.proc_path / "fd").iterdir()
        )

        self._validate_identity()

        return ResourceSample(
            timestamp=time.time(),
            rss_mib=self._to_mib(rss),
            pss_mib=self._to_mib(pss),
            uss_mib=self._to_mib(
                private_clean + private_dirty
            ),
            peak_rss_mib=self._to_mib(peak_rss),
            swap_mib=self._to_mib(swap),
            threads=threads,
            fds=fds,
        )

    def collect(
        self,
        sample_count: int,
        interval_seconds: float = 1.0,
    ) -> list[ResourceSample]:
        """Collect repeated resource samples."""
        if (
            isinstance(sample_count, bool)
            or not isinstance(sample_count, int)
            or sample_count <= 0
        ):
            raise ValueError(
                "Sample count must be a positive integer."
            )

        if (
            not math.isfinite(interval_seconds)
            or interval_seconds < 0
        ):
            raise ValueError(
                "Sample interval must be finite and non-negative."
            )

        samples: list[ResourceSample] = []
        started_at = time.monotonic()

        for index in range(sample_count):
            if index:
                deadline = (
                    started_at + index * interval_seconds
                )

                time.sleep(
                    max(0.0, deadline - time.monotonic())
                )

            samples.append(self.sample())

        return samples


def summarize_samples(
    samples: list[ResourceSample],
) -> dict[str, dict[str, float]]:
    """Calculate descriptive statistics for resource measurements."""
    if not samples:
        raise ValueError("Resource samples cannot be empty.")

    metrics = [
        field.name
        for field in fields(ResourceSample)
        if field.name != "timestamp"
    ]

    summary: dict[str, dict[str, float]] = {}

    for metric in metrics:
        values = [
            float(getattr(sample, metric))
            for sample in samples
        ]

        summary[metric] = {
            "initial": values[0],
            "final": values[-1],
            "minimum": min(values),
            "maximum": max(values),
            "mean": statistics.mean(values),
            "std": statistics.pstdev(values),
            "delta": values[-1] - values[0],
        }

    return summary


def export_samples(
    samples: list[ResourceSample],
    output_path: Path,
) -> Path:
    """Export resource measurements to a CSV file."""
    if not samples:
        raise ValueError("Resource samples cannot be empty.")

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = [
        field.name for field in fields(ResourceSample)
    ]

    with output_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        writer.writerows(
            sample.to_dict()
            for sample in samples
        )

    return output_path