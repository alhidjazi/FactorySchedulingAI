from experiments.scenarios import ScenarioConfig, build_factory


def get_factory_snapshot(factory):
    return {
        "factory_id": factory.factory_id,
        "machines": list(factory.machines.keys()),
        "jobs": {
            job_id: {
                "release_time": job.release_time,
                "due_date": job.due_date,
                "operations": [
                    {
                        "operation_id": operation.operation_id,
                        "processing_times": dict(
                            operation.processing_times
                        ),
                    }
                    for operation in job.operations
                ],
            }
            for job_id, job in factory.jobs.items()
        },
    }


def test_build_factory_is_reproducible():
    config = ScenarioConfig(seed=42)

    first = build_factory(config)
    second = build_factory(config)

    assert get_factory_snapshot(first) == get_factory_snapshot(second)


def test_different_seeds_generate_different_scenarios():
    first = build_factory(ScenarioConfig(seed=42))
    second = build_factory(ScenarioConfig(seed=43))

    assert get_factory_snapshot(first) != get_factory_snapshot(second)


def test_factory_contains_expected_machine_count():
    config = ScenarioConfig(machine_count=5)

    factory = build_factory(config)

    assert factory.machine_count == 5


def test_factory_contains_expected_job_count():
    config = ScenarioConfig(job_count=20)

    factory = build_factory(config)

    assert factory.job_count == 20


def test_all_operations_have_valid_processing_times():
    config = ScenarioConfig(seed=42)

    factory = build_factory(config)

    machine_ids = set(factory.machines)

    for job in factory.jobs.values():
        for operation in job.operations:
            assert set(operation.processing_times) == machine_ids

            assert all(
                config.min_processing_time <= duration
                <= config.max_processing_time
                for duration in operation.processing_times.values()
            )


def test_release_times_are_within_configured_range():
    config = ScenarioConfig(
        seed=42,
        max_release_time=20,
    )

    factory = build_factory(config)

    for job in factory.jobs.values():
        assert 0 <= job.release_time <= 20


def test_job_operation_order_is_preserved():
    factory = build_factory(ScenarioConfig(seed=42))

    for job in factory.jobs.values():
        expected_ids = [
            f"{job.job_id}_O{i + 1}"
            for i in range(len(job.operations))
        ]

        actual_ids = [
            operation.operation_id
            for operation in job.operations
        ]

        assert actual_ids == expected_ids
