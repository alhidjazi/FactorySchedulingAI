"""Register official scaled PPO checkpoints for live simulation."""

import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SOURCE = (
    ROOT
    / "results"
    / "r06_scaled_training"
    / "official_20261219T214008Z"
)

DESTINATION = ROOT / "models"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    plans = []

    for jobs, machines in [(50, 5), (100, 5)]:
        for seed in [42, 43, 44]:
            name = f"{jobs}x{machines}_seed{seed}"

            source = SOURCE / name
            checkpoint = source / "best_model.zip"

            protocol = json.loads(
                (source / "protocol.json").read_text(
                    encoding="utf-8"
                )
            )

            if protocol["status"] != "completed":
                raise ValueError(f"Incomplete model: {name}")

            if protocol["mode"] != "official":
                raise ValueError(f"Unofficial model: {name}")

            if (
                protocol["job_count"] != jobs
                or protocol["machine_count"] != machines
                or protocol["model_seed"] != seed
            ):
                raise ValueError(f"Metadata mismatch: {name}")

            expected_observation = (
                jobs * (6 + machines)
                + machines * 6
                + 1
            )

            if protocol["observation_shape"] != [
                expected_observation
            ]:
                raise ValueError(
                    f"Observation mismatch: {name}"
                )

            if protocol["action_count"] != jobs * machines:
                raise ValueError(f"Action mismatch: {name}")

            checkpoint_hash = sha256(checkpoint)

            if checkpoint_hash != protocol["checkpoint_sha256"]:
                raise ValueError(f"Hash mismatch: {name}")

            model_id = f"r06_{name}"
            target = DESTINATION / model_id

            registry_protocol = {
                **protocol,
                "best_model": "best_model.zip",
                "scenario": {
                    "job_count": jobs,
                    "machine_count": machines,
                },
                "source_directory": str(
                    source.relative_to(ROOT)
                ),
            }

            if target.exists():
                existing_checkpoint = target / "best_model.zip"
                existing_protocol = target / "protocol.json"

                if (
                    not existing_checkpoint.is_file()
                    or not existing_protocol.is_file()
                    or sha256(existing_checkpoint)
                    != checkpoint_hash
                    or json.loads(
                        existing_protocol.read_text(
                            encoding="utf-8"
                        )
                    ) != registry_protocol
                ):
                    raise ValueError(
                        f"Conflicting destination: {target}"
                    )

            plans.append(
                (
                    model_id,
                    checkpoint,
                    target,
                    registry_protocol,
                    checkpoint_hash,
                )
            )

    for (
        model_id,
        checkpoint,
        target,
        protocol,
        checkpoint_hash,
    ) in plans:
        target.mkdir(parents=True, exist_ok=True)

        shutil.copy2(
            checkpoint,
            target / "best_model.zip",
        )

        (target / "protocol.json").write_text(
            json.dumps(protocol, indent=2) + "\n",
            encoding="utf-8",
        )

        if sha256(
            target / "best_model.zip"
        ) != checkpoint_hash:
            raise ValueError(
                f"Copied checkpoint mismatch: {model_id}"
            )

        print(f"[PASS] {model_id}")
        print(f"       SHA256: {checkpoint_hash}")

    print("\nRegistered 6 official PPO models.")


if __name__ == "__main__":
    main()