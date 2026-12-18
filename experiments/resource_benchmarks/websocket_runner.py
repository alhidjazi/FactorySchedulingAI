"""Real WebSocket simulation runner for resource benchmarks."""

from __future__ import annotations

import asyncio
import json
import math
import time
from dataclasses import asdict, dataclass
from typing import Any
from urllib.request import urlopen
from uuid import uuid4

from websockets.asyncio.client import connect


class BenchmarkProtocolError(RuntimeError):
    """Raised when a simulation violates the benchmark protocol."""


@dataclass(frozen=True)
class SimulationRunResult:
    """Validated result of a completed simulation."""

    run_id: str
    scheduler: str
    seed: int
    job_count: int
    machine_count: int
    simulation_speed: float
    wall_time_seconds: float
    step_count: int
    decision_count: int
    event_count: int
    kpi_count: int
    metrics: dict[str, Any]
    archived_runs: int

    def to_dict(self) -> dict[str, Any]:
        """Return a serializable benchmark result."""
        return asdict(self)


class WebSocketBenchmarkRunner:
    """Execute simulations through the real bridge server."""

    def __init__(
        self,
        http_url: str = "http://127.0.0.1:8000",
        websocket_url: str = "ws://127.0.0.1:8000/ws",
        receive_timeout: float = 30.0,
        run_timeout: float = 120.0,
    ) -> None:
        self.http_url = http_url.rstrip("/")
        self.websocket_url = websocket_url
        self.receive_timeout = receive_timeout
        self.run_timeout = run_timeout

    async def get_json(
        self,
        path: str,
    ) -> dict[str, Any]:
        """Read a bridge HTTP endpoint."""

        def fetch():
            with urlopen(
                self.http_url + path,
                timeout=10,
            ) as response:
                return json.load(response)

        return await asyncio.to_thread(fetch)

    async def get_monitor(self) -> dict[str, Any]:
        """Return the current LiveMonitor index."""
        return await self.get_json("/api/v1/monitor")

    async def get_run(
        self,
        run_id: str,
    ) -> dict[str, Any]:
        """Return a monitored simulation record."""
        return await self.get_json(
            f"/api/v1/monitor/runs/{run_id}"
        )

    @staticmethod
    def require(
        condition: bool,
        message: str,
    ) -> None:
        """Validate a benchmark condition."""
        if not condition:
            raise BenchmarkProtocolError(message)

    async def receive(
        self,
        websocket,
    ) -> dict[str, Any]:
        """Receive and validate a server message."""
        raw = await asyncio.wait_for(
            websocket.recv(),
            timeout=self.receive_timeout,
        )

        message = json.loads(raw)

        self.require(
            isinstance(message, dict),
            "Server message must be an object.",
        )

        self.require(
            message.get("protocol_version") == "1.0",
            "Unexpected protocol version.",
        )

        self.require(
            isinstance(message.get("payload"), dict),
            "Invalid server payload.",
        )

        if message.get("type") == "error":
            raise BenchmarkProtocolError(
                f"Server error: {message['payload']}"
            )

        return message

    async def send_command(
        self,
        websocket,
        command: str,
        expected_type: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Send a command and validate its response."""
        request_id = uuid4().hex

        await websocket.send(
            json.dumps({
                "type": command,
                "protocol_version": "1.0",
                "request_id": request_id,
                "payload": payload or {},
            })
        )

        response = await self.receive(websocket)

        self.require(
            response.get("request_id") == request_id,
            f"Request ID mismatch for {command}.",
        )

        self.require(
            response.get("type") == expected_type,
            f"Unexpected response for {command}: "
            f"{response.get('type')}",
        )

        return response["payload"]

    async def wait_for_disconnect(
        self,
        run_id: str,
        timeout: float = 10.0,
    ) -> dict[str, Any]:
        """Wait until the completed run is disconnected."""
        deadline = time.monotonic() + timeout

        while time.monotonic() < deadline:
            monitor = await self.get_monitor()

            matching_runs = [
                run
                for run in monitor["runs"]
                if run["run_id"] == run_id
            ]

            if matching_runs:
                run = matching_runs[0]

                if not run["connected"]:
                    self.require(
                        run["status"] == "completed",
                        "Archived run is not completed.",
                    )

                    self.require(
                        run["end_reason"] == "completed",
                        "Unexpected archive end reason.",
                    )

                    return monitor

            await asyncio.sleep(0.1)

        raise BenchmarkProtocolError(
            f"Disconnect timeout for run {run_id}."
        )

    async def run(
        self,
        scheduler: str,
        seed: int = 42,
        job_count: int = 10,
        machine_count: int = 3,
        simulation_speed: float = 20.0,
        model_id: str = "protocol_seed42_50k",
        expected_makespan: float | None = None,
        expected_steps: int | None = None,
        expected_decisions: int | None = None,
        expected_events: int | None = None,
    ) -> SimulationRunResult:
        """Execute and validate one complete simulation."""
        self.require(
            scheduler in {"FIFO", "SPT", "EDD", "PPO"},
            f"Unsupported scheduler: {scheduler}",
        )

        async with asyncio.timeout(self.run_timeout):
            return await self._execute_run(
                scheduler=scheduler,
                seed=seed,
                job_count=job_count,
                machine_count=machine_count,
                simulation_speed=simulation_speed,
                model_id=model_id,
                expected_makespan=expected_makespan,
                expected_steps=expected_steps,
                expected_decisions=expected_decisions,
                expected_events=expected_events,
            )

    async def _execute_run(
        self,
        *,
        scheduler: str,
        seed: int,
        job_count: int,
        machine_count: int,
        simulation_speed: float,
        model_id: str,
        expected_makespan: float | None,
        expected_steps: int | None,
        expected_decisions: int | None,
        expected_events: int | None,
    ) -> SimulationRunResult:
        decision_count = 0
        event_count = 0
        kpi_count = 0
        kpi_metrics = None

        async with connect(
            self.websocket_url,
            open_timeout=10,
            close_timeout=5,
            max_size=2**22,
        ) as websocket:
            connected = await self.receive(websocket)

            self.require(
                connected["type"] == "connected",
                "Missing connected message.",
            )

            self.require(
                connected["payload"]["status"] == "idle",
                "New session is not idle.",
            )

            await self.send_command(
                websocket,
                command="configure",
                expected_type="configured",
                payload={
                    "scheduler": scheduler,
                    "model_id": model_id,
                    "deterministic": True,
                    "simulation_speed": simulation_speed,
                    "scenario": {
                        "scenario_id": (
                            f"resource_{job_count}x"
                            f"{machine_count}"
                        ),
                        "seed": seed,
                        "job_count": job_count,
                        "machine_count": machine_count,
                        "min_operations": 2,
                        "max_operations": 4,
                        "min_processing_time": 3,
                        "max_processing_time": 12,
                        "max_release_time": 20.0,
                        "due_date_factor": 1.5,
                        "processing_time_uncertainty": 0.0,
                        "breakdown": None,
                        "setup": None,
                    },
                },
            )

            started_at = time.monotonic()

            started = await self.send_command(
                websocket,
                command="start",
                expected_type="ack",
            )

            self.require(
                started["status"] == "running",
                "Simulation failed to start.",
            )

            run_id = started["run_id"]

            self.require(
                bool(run_id),
                "Missing simulation run ID.",
            )

            while True:
                message = await self.receive(websocket)

                event_type = message["type"]
                payload = message["payload"]

                self.require(
                    payload.get("run_id") == run_id,
                    "Unexpected run ID in simulation stream.",
                )

                if event_type == "agent_decision":
                    decision_count += 1

                elif event_type == "machine_event":
                    event_count += 1

                elif event_type == "kpi_update":
                    kpi_count += 1
                    kpi_metrics = payload["metrics"]

                elif event_type == "run_completed":
                    completed = payload
                    break

                elif event_type != "state_update":
                    raise BenchmarkProtocolError(
                        f"Unexpected event: {event_type}"
                    )

            wall_time = time.monotonic() - started_at

            self.require(
                completed["status"] == "completed",
                "Simulation did not complete successfully.",
            )

            self.require(
                completed["terminated"] is True
                and completed["truncated"] is False,
                "Unexpected simulation termination.",
            )

            metrics = completed["metrics"]
            step_count = completed["step_count"]

            self.require(
                completed["decision_count"] == decision_count,
                "Decision count mismatch.",
            )

            self.require(
                kpi_count >= 1 and kpi_metrics == metrics,
                "Final KPI metrics mismatch.",
            )

            if expected_makespan is not None:
                self.require(
                    math.isclose(
                        metrics["makespan"],
                        expected_makespan,
                        rel_tol=0,
                        abs_tol=1e-6,
                    ),
                    "Deterministic makespan mismatch.",
                )

            for name, actual, expected in (
                ("steps", step_count, expected_steps),
                (
                    "decisions",
                    decision_count,
                    expected_decisions,
                ),
                ("events", event_count, expected_events),
            ):
                if expected is not None:
                    self.require(
                        actual == expected,
                        f"Unexpected {name}: "
                        f"{actual} != {expected}",
                    )

            state = await self.send_command(
                websocket,
                command="get_state",
                expected_type="state_update",
            )

            self.require(
                state["status"] == "completed"
                and state["run_id"] == run_id,
                "Terminal state mismatch.",
            )

            self.require(
                state["metrics"] == metrics,
                "Terminal metrics mismatch.",
            )

        monitor = await self.wait_for_disconnect(run_id)
        archived = await self.get_run(run_id)

        self.require(
            archived["connected"] is False,
            "Archived session remains connected.",
        )

        self.require(
            archived["metrics"] == metrics,
            "Archived metrics mismatch.",
        )

        self.require(
            archived["step_count"] == step_count,
            "Archived step count mismatch.",
        )

        self.require(
            archived["decision_count"] == decision_count,
            "Archived decision count mismatch.",
        )

        self.require(
            archived["event_count"] == event_count,
            "Archived event count mismatch.",
        )

        self.require(
            archived["trace_truncated"] is False,
            "Archived trace was truncated.",
        )

        self.require(
            len(archived["decisions"]) == decision_count
            and len(archived["events"]) == event_count
            and len(archived["samples"]) == step_count,
            "Archived trace length mismatch.",
        )

        return SimulationRunResult(
            run_id=run_id,
            scheduler=scheduler,
            seed=seed,
            job_count=job_count,
            machine_count=machine_count,
            simulation_speed=simulation_speed,
            wall_time_seconds=wall_time,
            step_count=step_count,
            decision_count=decision_count,
            event_count=event_count,
            kpi_count=kpi_count,
            metrics=metrics,
            archived_runs=len(monitor["runs"]),
        )