import json
import re
from dataclasses import dataclass
from pathlib import Path

from sb3_contrib import MaskablePPO

from experiments.scenarios import ScenarioConfig
from rl_env.factory_env import FactorySchedulingEnv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"

MODEL_ID_PATTERN = re.compile(r"[a-zA-Z0-9_-]{1,100}")


@dataclass(frozen=True)
class ModelInfo:
    """Metadata for a locally trained PPO model."""

    model_id: str
    model_path: Path
    protocol_path: Path

    model_seed: int
    requested_timesteps: int
    trained_timesteps: int
    best_timestep: int

    job_count: int
    machine_count: int

    def to_dict(self) -> dict:
        """Return metadata suitable for the Unity client."""

        return {
            "model_id": self.model_id,
            "algorithm": "MaskablePPO",
            "model_seed": self.model_seed,
            "requested_timesteps": self.requested_timesteps,
            "trained_timesteps": self.trained_timesteps,
            "best_timestep": self.best_timestep,
            "job_count": self.job_count,
            "machine_count": self.machine_count,
        }


class ModelRegistry:
    """Discover and load trusted local PPO models."""

    def __init__(
        self,
        models_dir: Path | str = DEFAULT_MODELS_DIR,
        device: str = "cpu",
    ):
        self.models_dir = Path(models_dir).resolve()
        self.device = device

        self._models: dict[str, ModelInfo] = {}
        self._cache: dict[str, MaskablePPO] = {}

        self.refresh()

    @staticmethod
    def _validate_model_id(model_id: str):
        if not MODEL_ID_PATTERN.fullmatch(model_id):
            raise ValueError("Invalid model ID.")

    def _read_model_info(
        self,
        directory: Path,
    ) -> ModelInfo:
        model_id = directory.name

        self._validate_model_id(model_id)

        protocol_path = directory / "protocol.json"
        model_path = directory / "best_model.zip"

        if (
            protocol_path.is_symlink()
            or model_path.is_symlink()
        ):
            raise ValueError("Model symlinks are not allowed.")

        if not protocol_path.is_file():
            raise FileNotFoundError(
                f"Protocol not found: {model_id}"
            )

        if not model_path.is_file():
            raise FileNotFoundError(
                f"Model not found: {model_id}"
            )

        protocol = json.loads(
            protocol_path.read_text(encoding="utf-8")
        )

        if protocol["best_model"] != "best_model.zip":
            raise ValueError(
                f"Invalid best model filename: {model_id}"
            )

        scenario = protocol["scenario"]

        info = ModelInfo(
            model_id=model_id,
            model_path=model_path,
            protocol_path=protocol_path,
            model_seed=protocol["model_seed"],
            requested_timesteps=protocol[
                "requested_timesteps"
            ],
            trained_timesteps=protocol[
                "trained_timesteps"
            ],
            best_timestep=protocol["best_timestep"],
            job_count=scenario["job_count"],
            machine_count=scenario["machine_count"],
        )

        integer_fields = (
            info.model_seed,
            info.requested_timesteps,
            info.trained_timesteps,
            info.best_timestep,
            info.job_count,
            info.machine_count,
        )

        if any(type(value) is not int for value in integer_fields):
            raise ValueError("Invalid model metadata types.")

        if (
            info.model_seed < 0
            or info.requested_timesteps <= 0
            or info.trained_timesteps <= 0
            or info.best_timestep <= 0
            or info.best_timestep > info.trained_timesteps
            or info.job_count <= 0
            or info.machine_count <= 0
        ):
            raise ValueError(
                f"Invalid model metadata: {model_id}"
            )

        return info

    def refresh(self):
        """Discover validation-selected models."""

        discovered = {}

        if self.models_dir.is_dir():
            for directory in sorted(self.models_dir.iterdir()):
                if directory.is_symlink():
                    continue

                if not directory.is_dir():
                    continue

                if not (directory / "protocol.json").is_file():
                    continue

                if not (directory / "best_model.zip").is_file():
                    continue

                info = self._read_model_info(directory)

                discovered[info.model_id] = info

        self._models = discovered
        self._cache.clear()

    def list_models(self) -> list[ModelInfo]:
        return [
            self._models[model_id]
            for model_id in sorted(self._models)
        ]

    def get_model_info(self, model_id: str) -> ModelInfo:
        self._validate_model_id(model_id)

        if model_id not in self._models:
            raise KeyError(
                f"Unknown model ID: {model_id}"
            )

        return self._models[model_id]

    def validate_scenario(
        self,
        model_id: str,
        config: ScenarioConfig,
    ):
        info = self.get_model_info(model_id)

        if (
            config.job_count != info.job_count
            or config.machine_count != info.machine_count
        ):
            raise ValueError(
                f"Model '{model_id}' requires "
                f"{info.job_count}x{info.machine_count}."
            )

    def load_model(
        self,
        model_id: str,
        config: ScenarioConfig,
    ) -> MaskablePPO:
        """Load and validate a model for a scenario."""

        self.validate_scenario(model_id, config)

        info = self.get_model_info(model_id)

        model = self._cache.get(model_id)

        if model is None:
            model = MaskablePPO.load(
                str(info.model_path),
                device=self.device,
            )

        env = FactorySchedulingEnv(config=config)

        try:
            if model.observation_space != env.observation_space:
                raise ValueError(
                    "Model observation space does not "
                    "match the environment."
                )

            if model.action_space != env.action_space:
                raise ValueError(
                    "Model action space does not "
                    "match the environment."
                )

        except BaseException as error:
            try:
                env.close()

            except Exception as cleanup_error:  # noqa: BLE001
                raise RuntimeError(
                    f"{error}; cleanup failed: "
                    f"{cleanup_error}"
                ) from error

            raise

        else:
            env.close()

        self._cache[model_id] = model

        return model

    def clear_cache(self):
        self._cache.clear()

    @property
    def cached_model_count(self) -> int:
        return len(self._cache)
