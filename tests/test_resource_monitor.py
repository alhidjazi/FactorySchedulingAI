"""Unit tests for Linux process resource monitoring."""

import csv
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

from experiments.resource_benchmarks.resource_monitor import (
    ProcessResourceMonitor,
    ResourceSample,
    export_samples,
    summarize_samples,
)

PID = 12345
START_TIME = 987654


def write_process_stat(
    process_path: Path,
    start_time: int = START_TIME,
) -> None:
    """Create a synthetic Linux process stat file."""
    values = ["S"] + ["0"] * 18 + [str(start_time)]

    (process_path / "stat").write_text(
        f"{PID} (benchmark process) "
        + " ".join(values),
        encoding="utf-8",
    )


@pytest.fixture
def proc_root(tmp_path):
    """Create an isolated synthetic proc filesystem."""
    root = tmp_path / "proc"
    process = root / str(PID)

    process.mkdir(parents=True)

    write_process_stat(process)

    (process / "status").write_text(
        "Name:\tbenchmark\n"
        "VmHWM:\t614400 kB\n"
        "Threads:\t8\n",
        encoding="utf-8",
    )

    (process / "smaps_rollup").write_text(
        "Rss:\t524288 kB\n"
        "Pss:\t512000 kB\n"
        "Private_Clean:\t102400 kB\n"
        "Private_Dirty:\t409600 kB\n"
        "Swap:\t2048 kB\n",
        encoding="utf-8",
    )

    fd_path = process / "fd"
    fd_path.mkdir()

    for index in range(7):
        (fd_path / str(index)).touch()

    return root


@pytest.fixture
def monitor(proc_root):
    """Create a resource monitor using synthetic process data."""
    return ProcessResourceMonitor(
        pid=PID,
        proc_root=proc_root,
    )


@pytest.fixture
def resource_sample():
    """Create a deterministic resource measurement."""
    return ResourceSample(
        timestamp=1000.0,
        rss_mib=512.0,
        pss_mib=500.0,
        uss_mib=500.0,
        peak_rss_mib=600.0,
        swap_mib=2.0,
        threads=8,
        fds=7,
    )


# ============================================================
# Resource sample tests
# ============================================================


def test_resource_sample_to_dict(resource_sample):
    result = resource_sample.to_dict()

    assert result == {
        "timestamp": 1000.0,
        "rss_mib": 512.0,
        "pss_mib": 500.0,
        "uss_mib": 500.0,
        "peak_rss_mib": 600.0,
        "swap_mib": 2.0,
        "threads": 8,
        "fds": 7,
    }


def test_resource_sample_is_immutable(resource_sample):
    with pytest.raises(FrozenInstanceError):
        resource_sample.rss_mib = 100.0


# ============================================================
# Process validation tests
# ============================================================


@pytest.mark.parametrize(
    "pid",
    [0, -1, -100, True, False, 1.5, "12345", None],
)
def test_invalid_pid_is_rejected(proc_root, pid):
    with pytest.raises(
        ValueError,
        match="PID must be a positive integer",
    ):
        ProcessResourceMonitor(
            pid=pid,
            proc_root=proc_root,
        )


def test_missing_process_is_rejected(proc_root):
    with pytest.raises(
        ProcessLookupError,
        match="does not exist",
    ):
        ProcessResourceMonitor(
            pid=99999,
            proc_root=proc_root,
        )


def test_process_identity_change_is_detected(
    monitor,
    proc_root,
):
    process = proc_root / str(PID)

    write_process_stat(
        process,
        start_time=START_TIME + 1,
    )

    with pytest.raises(
        ProcessLookupError,
        match="Process identity changed",
    ):
        monitor.sample()


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (
            "invalid stat data",
            "Invalid process stat format",
        ),
        (
            f"{PID} (benchmark) S",
            "Incomplete process stat data",
        ),
    ],
)
def test_invalid_process_stat(
    proc_root,
    content,
    message,
):
    stat_path = proc_root / str(PID) / "stat"

    stat_path.write_text(
        content,
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=message):
        ProcessResourceMonitor(
            pid=PID,
            proc_root=proc_root,
        )


# ============================================================
# Resource measurement tests
# ============================================================


def test_sample_reads_all_metrics(monitor):
    sample = monitor.sample()

    assert sample.timestamp > 0
    assert sample.rss_mib == 512.0
    assert sample.pss_mib == 500.0
    assert sample.uss_mib == 500.0
    assert sample.peak_rss_mib == 600.0
    assert sample.swap_mib == 2.0
    assert sample.threads == 8
    assert sample.fds == 7


@pytest.mark.parametrize(
    ("filename", "metric"),
    [
        ("status", "VmHWM"),
        ("status", "Threads"),
        ("smaps_rollup", "Rss"),
        ("smaps_rollup", "Pss"),
        ("smaps_rollup", "Private_Clean"),
        ("smaps_rollup", "Private_Dirty"),
        ("smaps_rollup", "Swap"),
    ],
)
def test_missing_required_metric(
    monitor,
    proc_root,
    filename,
    metric,
):
    path = proc_root / str(PID) / filename

    lines = path.read_text(
        encoding="utf-8"
    ).splitlines()

    filtered = [
        line
        for line in lines
        if not line.startswith(f"{metric}:")
    ]

    path.write_text(
        "\n".join(filtered),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match=f"Required process metric is missing: {metric}",
    ):
        monitor.sample()


def test_sample_detects_file_descriptor_changes(
    monitor,
    proc_root,
):
    initial = monitor.sample()

    fd_path = proc_root / str(PID) / "fd"

    (fd_path / "7").touch()
    (fd_path / "8").touch()

    updated = monitor.sample()

    assert initial.fds == 7
    assert updated.fds == 9

    (fd_path / "7").unlink()
    (fd_path / "8").unlink()

    final = monitor.sample()

    assert final.fds == initial.fds


def test_sample_detects_memory_changes(
    monitor,
    proc_root,
):
    initial = monitor.sample()

    path = proc_root / str(PID) / "smaps_rollup"

    content = path.read_text(
        encoding="utf-8"
    )

    path.write_text(
        content.replace(
            "Rss:\t524288 kB",
            "Rss:\t534528 kB",
        ),
        encoding="utf-8",
    )

    updated = monitor.sample()

    assert updated.rss_mib == initial.rss_mib + 10.0


# ============================================================
# Repeated sampling tests
# ============================================================


@pytest.mark.parametrize(
    "sample_count",
    [0, -1, True, False, 1.5, "10", None],
)
def test_invalid_sample_count(
    monitor,
    sample_count,
):
    with pytest.raises(
        ValueError,
        match="Sample count must be a positive integer",
    ):
        monitor.collect(
            sample_count=sample_count,
            interval_seconds=0,
        )


@pytest.mark.parametrize(
    "interval",
    [
        -1.0,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_sampling_interval(
    monitor,
    interval,
):
    with pytest.raises(
        ValueError,
        match="Sample interval must be finite and non-negative",
    ):
        monitor.collect(
            sample_count=2,
            interval_seconds=interval,
        )


def test_collect_returns_requested_samples(monitor):
    samples = monitor.collect(
        sample_count=5,
        interval_seconds=0,
    )

    assert len(samples) == 5

    assert all(
        isinstance(sample, ResourceSample)
        for sample in samples
    )

    assert all(
        sample.rss_mib == 512.0
        for sample in samples
    )


def test_collect_single_sample(monitor):
    samples = monitor.collect(
        sample_count=1,
        interval_seconds=0,
    )

    assert len(samples) == 1


# ============================================================
# Statistical summary tests
# ============================================================


def test_empty_summary_is_rejected():
    with pytest.raises(
        ValueError,
        match="Resource samples cannot be empty",
    ):
        summarize_samples([])


def test_constant_samples_summary(resource_sample):
    summary = summarize_samples(
        [resource_sample] * 5
    )

    assert "timestamp" not in summary
    assert len(summary) == 7

    for metric, statistics in summary.items():
        value = getattr(resource_sample, metric)

        assert statistics["initial"] == value
        assert statistics["final"] == value
        assert statistics["minimum"] == value
        assert statistics["maximum"] == value
        assert statistics["mean"] == value
        assert statistics["std"] == 0
        assert statistics["delta"] == 0


def test_variable_samples_summary(resource_sample):
    samples = [
        replace(resource_sample, rss_mib=100.0),
        replace(resource_sample, rss_mib=110.0),
        replace(resource_sample, rss_mib=120.0),
    ]

    summary = summarize_samples(samples)["rss_mib"]

    assert summary["initial"] == 100.0
    assert summary["final"] == 120.0
    assert summary["minimum"] == 100.0
    assert summary["maximum"] == 120.0
    assert summary["mean"] == 110.0
    assert summary["std"] == pytest.approx(
        8.16496580927726
    )
    assert summary["delta"] == 20.0


def test_negative_memory_delta(resource_sample):
    samples = [
        replace(resource_sample, rss_mib=120.0),
        replace(resource_sample, rss_mib=100.0),
    ]

    summary = summarize_samples(samples)["rss_mib"]

    assert summary["delta"] == -20.0


def test_single_sample_summary(resource_sample):
    summary = summarize_samples(
        [resource_sample]
    )

    assert summary["rss_mib"]["std"] == 0.0
    assert summary["rss_mib"]["delta"] == 0.0


# ============================================================
# CSV export tests
# ============================================================


def test_empty_export_is_rejected(tmp_path):
    with pytest.raises(
        ValueError,
        match="Resource samples cannot be empty",
    ):
        export_samples(
            [],
            tmp_path / "resources.csv",
        )


def test_export_creates_parent_directories(
    tmp_path,
    resource_sample,
):
    output = (
        tmp_path
        / "nested"
        / "results"
        / "resources.csv"
    )

    result = export_samples(
        [resource_sample],
        output,
    )

    assert result == output
    assert output.is_file()


def test_export_preserves_csv_content(
    tmp_path,
    resource_sample,
):
    samples = [
        resource_sample,
        replace(
            resource_sample,
            timestamp=1001.0,
            rss_mib=520.0,
            fds=9,
        ),
    ]

    output = export_samples(
        samples,
        tmp_path / "resources.csv",
    )

    with output.open(
        encoding="utf-8",
        newline="",
    ) as csv_file:
        reader = csv.DictReader(csv_file)
        rows = list(reader)

        assert reader.fieldnames == list(
            resource_sample.to_dict()
        )

    assert len(rows) == len(samples)

    for sample, row in zip(
        samples,
        rows,
        strict=True,
    ):
        for key, value in sample.to_dict().items():
            assert float(row[key]) == float(value)


def test_export_overwrites_previous_content(
    tmp_path,
    resource_sample,
):
    output = tmp_path / "resources.csv"

    export_samples(
        [resource_sample] * 5,
        output,
    )

    export_samples(
        [resource_sample],
        output,
    )

    with output.open(
        encoding="utf-8",
        newline="",
    ) as csv_file:
        rows = list(csv.DictReader(csv_file))

    assert len(rows) == 1