from dataclasses import asdict

from baselines.edd import EDDScheduler
from baselines.fifo import FIFOScheduler
from baselines.runner import SchedulingRunner
from baselines.spt import SPTScheduler
from bridge.adapters.base import (
    AdapterStepResult,
    AgentDecision,
    SchedulerAdapter,
)
from bridge.scenario_factory import create_simulation
from bridge.schemas import ConfigurePayload, SchedulerType
from factory_sim.metrics import SimulationMetrics
from factory_sim.simulation import SimulationEngine


class BaselineAdapter(SchedulerAdapter):
    """Incremental adapter for classical scheduling algorithms."""

    def __init__(
        self,
        configuration: ConfigurePayload,
    ):
        if configuration.scheduler not in (
            SchedulerType.FIFO,
            SchedulerType.SPT,
            SchedulerType.EDD,
        ):
            raise ValueError(
                "BaselineAdapter supports only "
                "FIFO, SPT and EDD."
            )

        self._configuration = configuration.model_copy(
            deep=True
        )

        self._engine: SimulationEngine | None = None
        self._runner: SchedulingRunner | None = None

        self._initialized = False
        self._closed = False

        self._event_cursor = 0
        self._decision_cursor = 0

    @property
    def scheduler(self) -> SchedulerType:
        """Return the configured scheduling algorithm."""

        return self._configuration.scheduler

    @property
    def engine(self) -> SimulationEngine:
        """Return the active simulation engine."""

        if self._engine is None:
            raise RuntimeError(
                "Baseline adapter is not initialized."
            )

        return self._engine

    @property
    def is_done(self) -> bool:
        """Return whether scheduling has completed."""

        return (
            self._runner is not None
            and self._runner.is_done
        )

    def initialize(self) -> None:
        """Create and initialize the scheduling runner."""

        if self._closed:
            raise RuntimeError(
                "Baseline adapter is closed."
            )

        if self._initialized:
            raise RuntimeError(
                "Baseline adapter is already initialized."
            )

        scheduler_classes = {
            SchedulerType.FIFO: FIFOScheduler,
            SchedulerType.SPT: SPTScheduler,
            SchedulerType.EDD: EDDScheduler,
        }

        scheduler_class = scheduler_classes[
            self.scheduler
        ]

        engine = create_simulation(
            self._configuration.scenario
        )

        runner = SchedulingRunner(
            engine=engine,
            scheduler=scheduler_class(),
        )

        runner.start()

        self._engine = engine
        self._runner = runner

        self._event_cursor = 0
        self._decision_cursor = 0

        self._initialized = True

    def _require_runner(self) -> SchedulingRunner:
        """Return the initialized scheduling runner."""

        if self._closed:
            raise RuntimeError(
                "Baseline adapter is closed."
            )

        if self._runner is None:
            raise RuntimeError(
                "Baseline adapter is not initialized."
            )

        return self._runner

    def step(self) -> AdapterStepResult:
        """Advance scheduling by one simulation timestamp."""

        runner = self._require_runner()

        if runner.is_done:
            raise RuntimeError(
                "Baseline simulation has already completed."
            )

        previous_time = float(
            self.engine.current_time
        )

        runner.step()

        current_time = float(
            self.engine.current_time
        )

        decision_history = runner.decision_history

        new_records = decision_history[
            self._decision_cursor:
        ]

        decisions = tuple(
            AgentDecision(
                scheduler=self.scheduler,
                simulation_time=record.simulation_time,
                job_id=record.decision.job_id,
                operation_id=record.decision.operation_id,
                machine_id=record.decision.machine_id,
            )
            for record in new_records
        )

        events = tuple(
            dict(event)
            for event in self.engine.event_log[
                self._event_cursor:
            ]
        )

        terminated = runner.is_done

        metrics = (
            asdict(
                SimulationMetrics.calculate(
                    self.engine
                )
            )
            if terminated
            else None
        )

        self._decision_cursor = len(
            decision_history
        )

        self._event_cursor = len(
            self.engine.event_log
        )

        return AdapterStepResult(
            previous_time=previous_time,
            current_time=current_time,
            terminated=terminated,
            truncated=False,
            decisions=decisions,
            events=events,
            metrics=metrics,
            info={
                "scheduler": self.scheduler.value,
                "decision_count": runner.decision_count,
                "event_count": len(
                    self.engine.event_log
                ),
            },
        )

    def close(self) -> None:
        """Release adapter-owned simulation resources."""

        if self._closed:
            return

        self._runner = None
        self._engine = None

        self._initialized = False
        self._closed = True