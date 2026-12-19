
"""Frozen experiment protocol for the C10 academic comparison."""

import hashlib
import json
import platform
import subprocess
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from itertools import combinations
from pathlib import Path

from experiments.scenarios import ScenarioConfig
from experiments.seed_splits import SCENARIO_SEEDS

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROTOCOL_VERSION = "1.0"

EXPERIMENT_ID = "c10_comparative_10x3"

BASELINE_SCHEDULERS = ("FIFO", "SPT", "EDD")

MODEL_SEEDS = (42, 43, 44)

HISTORICAL_SCENARIO_ID = "maskable_ppo_10x3"

CANONICAL_SCENARIO_ID = "baseline_10x3"

ROBUSTNESS_DEFAULTS = {
    "breakdown": None,
    "processing_time_uncertainty": 0.0,
    "setup": None,
}

EXPECTED_HYPERPARAMETERS = {
    "learning_rate": 0.0003,
    "n_steps": 512,
    "batch_size": 64,
    "n_epochs": 10,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "ent_coef": 0.01,
}

EXPECTED_VALIDATION_INTERVAL = 2048

EXPECTED_SELECTION_ORDER = (
    "total_tardiness",
    "makespan",
    "timestep",
)

EXPECTED_SEED_SPLITS = {
    "train": range(10_000, 20_000),
    "validation": range(20_000, 20_030),
    "test": range(30_000, 30_030),
}

DEPENDENCIES = (
    "torch",
    "stable-baselines3",
    "sb3-contrib",
    "gymnasium",
    "simpy",
    "numpy",
    "pandas",
    "scipy",
    "matplotlib",
)


@dataclass(frozen=True)
class ModelSpec:
    """Expected identity of a validation-selected PPO checkpoint."""

    model_id: str
    model_seed: int
    requested_timesteps: int
    trained_timesteps: int
    best_timestep: int
    sha256: str


MODEL_SPECS = (
    ModelSpec(
        model_id="protocol_seed42_50k",
        model_seed=42,
        requested_timesteps=50_000,
        trained_timesteps=50_176,
        best_timestep=4096,
        sha256=(
            "7e858fb68d1f5a4b12b00c6785d33c363"
            "8606c532c934ef1a6927ead150dd239"
        ),
    ),
    ModelSpec(
        model_id="protocol_seed43_50k",
        model_seed=43,
        requested_timesteps=50_000,
        trained_timesteps=50_176,
        best_timestep=22_528,
        sha256=(
            "06c5941e0bb726a77371ece74feb344c5"
            "1c8fb2468133faf578f1a263d7fe334"
        ),
    ),
    ModelSpec(
        model_id="protocol_seed44_50k",
        model_seed=44,
        requested_timesteps=50_000,
        trained_timesteps=50_176,
        best_timestep=16_384,
        sha256=(
            "111ff32528ab63bbef3e339536f3a1a6"
            "3bc166127ebff75afddb268cd043a288"
        ),
    ),
)


def build_scenario_config(seed: int) -> ScenarioConfig:
    """Construct the explicitly frozen control scenario."""

    return ScenarioConfig(
        scenario_id=CANONICAL_SCENARIO_ID,
        job_count=10,
        machine_count=3,
        min_operations=2,
        max_operations=4,
        min_processing_time=3,
        max_processing_time=12,
        max_release_time=20.0,
        due_date_factor=1.5,
        seed=seed,
        breakdown=None,
        processing_time_uncertainty=0.0,
        setup=None,
    )


def validate_seed_splits(splits=None) -> None:
    """Reject overlapping or modified experiment seed pools."""

    if splits is None:
        splits = SCENARIO_SEEDS

    if set(splits) != set(EXPECTED_SEED_SPLITS):
        raise ValueError("Unexpected scenario seed split names.")

    pools = {}
    normalized_splits = {}

    for name, seeds in splits.items():
        values = tuple(seeds)

        if not values:
            raise ValueError(f"Empty seed pool: {name}")

        if any(type(seed) is not int for seed in values):
            raise ValueError(f"Invalid seed type: {name}")

        if len(values) != len(set(values)):
            raise ValueError(f"Duplicate seeds in pool: {name}")

        pools[name] = set(values)
        normalized_splits[name] = values

    for first, second in combinations(pools, 2):
        if not pools[first].isdisjoint(pools[second]):
            raise ValueError(
                f"Overlapping seed pools: {first}, {second}"
            )

    for name, expected in EXPECTED_SEED_SPLITS.items():
        if normalized_splits[name] != tuple(expected):
            raise ValueError(f"Unexpected seed pool: {name}")


def serialize_seed_splits() -> dict:
    """Return the fixed seed ranges using exclusive stop values."""

    validate_seed_splits()

    return {
        name: {
            "start": seeds.start,
            "stop": seeds.stop,
        }
        for name, seeds in EXPECTED_SEED_SPLITS.items()
    }


def sha256_file(path: Path) -> str:
    """Calculate a file digest without loading it entirely into RAM."""

    digest = hashlib.sha256()

    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def validate_scenario_metadata(scenario: dict) -> dict:
    """Validate and normalize current or historical scenario metadata."""

    if not isinstance(scenario, dict):
        raise TypeError("Invalid scenario metadata.")

    expected = asdict(build_scenario_config(seed=42))
    actual = dict(scenario)

    expected_keys = set(expected)
    actual_keys = set(actual)

    historical_keys = expected_keys - set(ROBUSTNESS_DEFAULTS)

    scenario_id = actual.get("scenario_id")

    if scenario_id == HISTORICAL_SCENARIO_ID:
        if actual_keys == historical_keys:
            actual.update(ROBUSTNESS_DEFAULTS)

        elif actual_keys != expected_keys:
            raise ValueError(
                "Unexpected historical scenario metadata fields."
            )

        actual["scenario_id"] = CANONICAL_SCENARIO_ID

    elif scenario_id != CANONICAL_SCENARIO_ID:
        raise ValueError(
            f"Unexpected scenario_id: {scenario_id!r}"
        )

    if set(actual) != expected_keys:
        missing = sorted(expected_keys - set(actual))
        extra = sorted(set(actual) - expected_keys)

        raise ValueError(
            "Unexpected scenario metadata fields: "
            f"missing={missing}, extra={extra}"
        )

    if type(actual["seed"]) is not int:
        raise ValueError("Invalid scenario seed.")

    for field, value in expected.items():
        if field == "seed":
            continue

        actual_value = actual[field]

        if (
            type(actual_value) is not type(value)
            or actual_value != value
        ):
            raise ValueError(
                f"Scenario mismatch for {field}: "
                f"expected {value!r}, got {actual_value!r}"
            )

    return actual


def validate_training_metadata(protocol: dict) -> None:
    """Validate the fixed PPO training and selection configuration."""

    if not isinstance(protocol, dict):
        raise TypeError("Invalid training protocol.")

    expected_fields = {
        "device": "cpu",
        "validation_interval": EXPECTED_VALIDATION_INTERVAL,
        "selection_order": list(EXPECTED_SELECTION_ORDER),
    }

    for field, expected in expected_fields.items():
        actual = protocol.get(field)

        if type(actual) is not type(expected) or actual != expected:
            raise ValueError(
                f"Training metadata mismatch for {field}: "
                f"expected {expected!r}, got {actual!r}"
            )

    hyperparameters = protocol.get("hyperparameters")

    if not isinstance(hyperparameters, dict):
        raise TypeError("Invalid training hyperparameters.")

    if set(hyperparameters) != set(EXPECTED_HYPERPARAMETERS):
        raise ValueError(
            "Unexpected training hyperparameter fields."
        )

    for field, expected in EXPECTED_HYPERPARAMETERS.items():
        actual = hyperparameters[field]

        if type(actual) is not type(expected) or actual != expected:
            raise ValueError(
                f"Training hyperparameter mismatch for {field}: "
                f"expected {expected!r}, got {actual!r}"
            )


def validate_model(
    models_dir: Path,
    spec: ModelSpec,
) -> dict:
    """Validate checkpoint integrity and training protocol metadata."""

    directory = Path(models_dir) / spec.model_id
    checkpoint = directory / "best_model.zip"
    protocol_path = directory / "protocol.json"

    for path in (directory, checkpoint, protocol_path):
        if path.is_symlink():
            raise ValueError(f"Model symlinks are not allowed: {path}")

    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint}"
        )

    if not protocol_path.is_file():
        raise FileNotFoundError(
            f"Protocol not found: {protocol_path}"
        )

    protocol_bytes = protocol_path.read_bytes()
    protocol = json.loads(protocol_bytes)

    if not isinstance(protocol, dict):
        raise TypeError("Invalid model protocol.")

    expected_metadata = {
        "model_seed": spec.model_seed,
        "requested_timesteps": spec.requested_timesteps,
        "trained_timesteps": spec.trained_timesteps,
        "best_timestep": spec.best_timestep,
        "best_model": "best_model.zip",
    }

    for field, expected in expected_metadata.items():
        actual = protocol.get(field)

        if type(actual) is not type(expected) or actual != expected:
            raise ValueError(
                f"Model metadata mismatch for {field}: "
                f"{spec.model_id}"
            )

    if not (
        0 < spec.best_timestep <= spec.trained_timesteps
        and 0 < spec.requested_timesteps <= spec.trained_timesteps
    ):
        raise ValueError("Invalid training timestep metadata.")

    normalized_scenario = validate_scenario_metadata(
        protocol.get("scenario")
    )

    if normalized_scenario["seed"] != spec.model_seed:
        raise ValueError(
            f"Scenario model seed mismatch: {spec.model_id}"
        )

    validate_training_metadata(protocol)

    if protocol.get("scenario_seeds") != serialize_seed_splits():
        raise ValueError(
            f"Model seed protocol mismatch: {spec.model_id}"
        )

    actual_hash = sha256_file(checkpoint)

    if actual_hash != spec.sha256:
        raise ValueError(
            f"Checkpoint SHA-256 mismatch: {spec.model_id}"
        )

    return {
        **asdict(spec),
        "checkpoint_path": str(checkpoint.resolve()),
        "protocol_path": str(protocol_path.resolve()),
        "protocol_sha256": hashlib.sha256(
            protocol_bytes
        ).hexdigest(),
        "training_protocol": protocol,
        "normalized_scenario": normalized_scenario,
        "scenario_metadata_schema": (
            "historical"
            if protocol["scenario"]["scenario_id"]
            == HISTORICAL_SCENARIO_ID
            else "current"
        ),
    }


def collect_environment() -> dict:
    """Capture the software and hardware environment."""

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "dependencies": {
            package: version(package)
            for package in DEPENDENCIES
        },
    }


def collect_git_metadata(project_root: Path) -> dict:
    """Record the source commit and working tree status."""

    def run_git(*args: str) -> str:
        result = subprocess.run(
            ["git", *args],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
        )

        return result.stdout.strip()

    status = run_git(
        "status",
        "--porcelain",
        "--untracked-files=all",
    )

    return {
        "commit": run_git("rev-parse", "HEAD"),
        "branch": run_git("rev-parse", "--abbrev-ref", "HEAD"),
        "working_tree_clean": not bool(status),
        "working_tree_status": status,
    }


def build_manifest(
    project_root: Path = PROJECT_ROOT,
) -> dict:
    """Build the validated experiment manifest before execution."""

    project_root = Path(project_root).resolve()

    validate_seed_splits()

    if tuple(spec.model_seed for spec in MODEL_SPECS) != MODEL_SEEDS:
        raise ValueError("Unexpected PPO model seed configuration.")

    models = [
        validate_model(project_root / "models", spec)
        for spec in MODEL_SPECS
    ]

    test_seeds = tuple(SCENARIO_SEEDS["test"])
    scenario = asdict(build_scenario_config(test_seeds[0]))

    # The individual seed is supplied separately for every run.
    scenario.pop("seed")

    baseline_runs = len(test_seeds) * len(BASELINE_SCHEDULERS)
    ppo_runs = len(test_seeds) * len(models)

    return {
        "protocol_version": PROTOCOL_VERSION,
        "experiment_id": EXPERIMENT_ID,
        "created_at": datetime.now(UTC).isoformat(),
        "scenario": scenario,
        "scenario_seed_splits": serialize_seed_splits(),
        "test_seeds": list(test_seeds),
        "baseline_schedulers": list(BASELINE_SCHEDULERS),
        "models": models,
        "inference": {
            "device": "cpu",
            "deterministic": True,
            "action_masking": True,
        },
        "expected_runs": {
            "baseline": baseline_runs,
            "ppo": ppo_runs,
            "total": baseline_runs + ppo_runs,
            "paired_scenario_blocks": len(test_seeds),
        },
        "analysis_protocol": {
            "primary_metric": "total_tardiness",
            "secondary_metric": "makespan",
            "ppo_aggregation": "mean_across_model_seeds",
            "statistical_unit": "scenario_seed",
            "alpha": 0.05,
            "confidence_level": 0.95,
            "multiple_testing_correction": "Holm",
            "test_set_previously_used": True,
        },
        "environment": collect_environment(),
        "git": collect_git_metadata(project_root),
    }


def write_manifest(
    manifest: dict,
    output_path: Path,
) -> Path:
    """Write a new manifest without overwriting existing evidence."""

    output_path = Path(output_path)

    content = json.dumps(
        manifest,
        indent=2,
        sort_keys=True,
        allow_nan=False,
    ) + "\n"

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("x", encoding="utf-8") as stream:
        stream.write(content)

    return output_path
