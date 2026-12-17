import asyncio
import logging
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from bridge.adapters.base import AdapterStepResult
from bridge.adapters.factory import SchedulerAdapterFactory
from bridge.model_registry import ModelRegistry
from bridge.monitor import LiveMonitor
from bridge.protocol import (
    ProtocolError,
    create_error_response,
    create_response,
    parse_message,
)
from bridge.schemas import (
    PROTOCOL_VERSION,
    CommandType,
    ConfigurePayload,
    EventType,
    SchedulerType,
    SimulationStatus,
    SpeedPayload,
)
from bridge.simulation_controller import (
    InvalidStateTransition,
    SimulationController,
    SimulationControllerError,
)

LOGGER = logging.getLogger(__name__)

# Speed scales the wall-clock cadence of adapter steps, not simulated time.
BASE_TICK_INTERVAL = 0.5


@asynccontextmanager
async def lifespan(application: FastAPI):
    registry = ModelRegistry(device="cpu")

    try:
        application.state.model_registry = registry
        application.state.adapter_factory = SchedulerAdapterFactory(
            registry
        )
        application.state.monitor = LiveMonitor()

        yield

    finally:
        registry.clear_cache()


app = FastAPI(
    title="FactorySchedulingAI Live Bridge",
    description="Live communication bridge between Python and Unity.",
    version=PROTOCOL_VERSION,
    lifespan=lifespan,
)


DASHBOARD_DIR = Path(__file__).resolve().parent / "dashboard"
app.mount(
    "/dashboard/assets",
    StaticFiles(directory=DASHBOARD_DIR),
    name="dashboard-assets",
)


@app.get("/dashboard", include_in_schema=False)
async def dashboard():
    return FileResponse(DASHBOARD_DIR / "index.html")


@app.get("/api/v1/monitor")
async def monitor_index():
    return JSONResponse(
        app.state.monitor.index(), headers={"Cache-Control": "no-store"}
    )


@app.get("/api/v1/monitor/runs/{run_id}")
async def monitor_run(run_id: str):
    result = app.state.monitor.get_run(run_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return JSONResponse(result, headers={"Cache-Control": "no-store"})


@app.get("/")
async def root():
    return {
        "service": "FactorySchedulingAI Live Bridge",
        "protocol_version": PROTOCOL_VERSION,
        "status": "running",
        "dashboard": "/dashboard",
    }


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "protocol_version": PROTOCOL_VERSION,
        "timestamp": datetime.now(UTC).isoformat(),
    }


@app.get("/api/v1/capabilities")
async def capabilities():
    return {
        "protocol_version": PROTOCOL_VERSION,
        "schedulers": [scheduler.value for scheduler in SchedulerType],
        "supported_features": [
            "machine_breakdown",
            "processing_time_uncertainty",
            "sequence_dependent_setup",
        ],
        "implemented_commands": [command.value for command in CommandType],
        # Readiness belongs to an individual WebSocket session.
        "simulation_ready": False,
        "live_simulation_supported": True,
        "base_tick_interval_seconds": BASE_TICK_INTERVAL,
        "speed_mode": "adapter_steps_per_second",
        "websocket_endpoint": "/ws",
        "dashboard_endpoint": "/dashboard",
        "monitor_endpoint": "/api/v1/monitor",
        "models": [
            info.to_dict()
            for info in app.state.model_registry.list_models()
        ],
    }


class LiveSession:
    """Own one controller and serialize commands, ticks and outgoing messages."""

    def __init__(
        self,
        websocket: WebSocket,
        controller: SimulationController,
        monitor: LiveMonitor,
        session_id: str,
    ):
        self.websocket = websocket
        self.controller = controller
        self.monitor = monitor
        self.session_id = session_id
        self.next_tick: float | None = None

    async def send(
        self,
        event_type: EventType,
        payload: dict[str, Any],
        request_id: str | None = None,
    ) -> None:
        await self.websocket.send_json(
            create_response(event_type, payload, request_id)
        )

    def schedule_next_tick(self) -> None:
        if self.controller.status == SimulationStatus.RUNNING:
            self.next_tick = (
                asyncio.get_running_loop().time()
                + BASE_TICK_INTERVAL / self.controller.simulation_speed
            )
        else:
            self.next_tick = None

    async def publish_step(self, result: AdapterStepResult) -> None:
        """Publish each adapter output exactly once, then state and terminal result."""

        self.monitor.step(
            self.session_id, self.controller.get_state(), result
        )

        context = {
            "run_id": self.controller.run_id,
            "step_count": self.controller.step_count,
        }

        for decision in result.decisions:
            await self.send(
                EventType.AGENT_DECISION,
                {**decision.to_dict(), **context},
            )

        for event in result.events:
            await self.send(EventType.MACHINE_EVENT, {**event, **context})

        state = self.controller.get_state()
        await self.send(EventType.STATE_UPDATE, state)

        if result.metrics is not None:
            await self.send(
                EventType.KPI_UPDATE,
                {
                    **context,
                    "current_time": result.current_time,
                    "metrics": result.metrics,
                },
            )

        if result.terminated:
            await self.send(
                EventType.RUN_COMPLETED,
                {**state, "terminated": True, "truncated": False},
            )
        elif result.truncated:
            await self.websocket.send_json(
                create_error_response(
                    ProtocolError(
                        code="SIMULATION_TRUNCATED",
                        message=(
                            self.controller.error_message
                            or "Simulation truncated."
                        ),
                        details=[context],
                    )
                )
            )

    async def report_controller_error(
        self,
        error: SimulationControllerError,
        request_id: str | None,
    ) -> None:
        if isinstance(error, InvalidStateTransition):
            code = "INVALID_STATE_TRANSITION"
        elif self.controller.status == SimulationStatus.ERROR:
            code = "SIMULATION_FAILED"
        else:
            code = "CONTROLLER_ERROR"

        await self.websocket.send_json(
            create_error_response(
                ProtocolError(
                    code=code,
                    message=str(error),
                    request_id=request_id,
                    details=[
                        {
                            "status": self.controller.status.value,
                            "run_id": self.controller.run_id,
                            "error_message": self.controller.error_message,
                        }
                    ],
                )
            )
        )

        if self.controller.status == SimulationStatus.ERROR:
            self.next_tick = None
            self.monitor.update(self.session_id, self.controller.get_state())
            await self.send(
                EventType.STATE_UPDATE, self.controller.get_state()
            )

    async def handle_command(self, raw_message: str) -> None:
        """Validate the protocol and dispatch a command to the controller."""

        request_id = None
        controller = self.controller
        result = None

        try:
            command = parse_message(raw_message)
            request_id = command.message.request_id
            command_type = command.message.type

            match command_type:
                case CommandType.PING:
                    await self.send(
                        EventType.PONG,
                        {"timestamp": datetime.now(UTC).isoformat()},
                        request_id,
                    )
                    return

                case CommandType.CONFIGURE:
                    configuration = ConfigurePayload.model_validate(
                        command.payload.model_dump()
                    )
                    controller.configure(configuration)
                    self.monitor.update(self.session_id, controller.get_state())
                    self.schedule_next_tick()
                    await self.send(
                        EventType.CONFIGURED,
                        controller.get_state(),
                        request_id,
                    )
                    return

                case CommandType.GET_STATE:
                    await self.send(
                        EventType.STATE_UPDATE,
                        controller.get_state(),
                        request_id,
                    )
                    return

                case CommandType.START:
                    controller.start()

                case CommandType.PAUSE:
                    controller.pause()

                case CommandType.RESUME:
                    controller.resume()

                case CommandType.STEP:
                    result = controller.step()

                case CommandType.STOP:
                    controller.stop()

                case CommandType.RESET:
                    controller.reset()

                case CommandType.SET_SPEED:
                    if controller.configuration is None:
                        raise ProtocolError(
                            code="NOT_CONFIGURED",
                            message="Configure a scenario first.",
                            request_id=request_id,
                        )
                    speed = SpeedPayload.model_validate(
                        command.payload.model_dump()
                    )
                    controller.set_speed(speed.simulation_speed)

                case _:
                    raise ProtocolError(
                        code="NOT_IMPLEMENTED",
                        message="Unsupported command.",
                        request_id=request_id,
                    )

            self.schedule_next_tick()
            if result is None:
                self.monitor.update(self.session_id, controller.get_state())
            await self.send(
                EventType.ACK,
                {"command": command_type.value, **controller.get_state()},
                request_id,
            )

            if result is not None:
                await self.publish_step(result)

        except ProtocolError as error:
            await self.websocket.send_json(create_error_response(error))
        except SimulationControllerError as error:
            await self.report_controller_error(error, request_id)

    async def tick(self) -> None:
        try:
            result = self.controller.tick()
        except SimulationControllerError as error:
            await self.report_controller_error(error, None)
            return

        await self.publish_step(result)
        self.schedule_next_tick()

    async def run(self) -> None:
        """Keep one pending receive while waiting for the next scheduled tick."""

        receive_task = asyncio.create_task(self.websocket.receive())
        try:
            await self.send(
                EventType.CONNECTED,
                {
                    "message": "FactorySchedulingAI bridge connected.",
                    **self.controller.get_state(),
                },
            )

            while True:
                loop = asyncio.get_running_loop()
                timeout = (
                    max(0.0, self.next_tick - loop.time())
                    if self.next_tick is not None
                    else None
                )

                done, _ = await asyncio.wait(
                    {receive_task},
                    timeout=timeout,
                )

                # Commands get priority if a tick and a command are both ready.
                if receive_task in done:
                    incoming = receive_task.result()

                    if incoming["type"] == "websocket.disconnect":
                        break

                    raw_message = incoming.get("text")
                    if raw_message is None:
                        await self.websocket.send_json(
                            create_error_response(
                                ProtocolError(
                                    code="INVALID_MESSAGE",
                                    message="Send a JSON text message.",
                                )
                            )
                        )
                    else:
                        await self.handle_command(raw_message)

                    receive_task = asyncio.create_task(
                        self.websocket.receive()
                    )

                if (
                    self.next_tick is not None
                    and loop.time() >= self.next_tick
                    and self.controller.status == SimulationStatus.RUNNING
                ):
                    await self.tick()

        finally:
            receive_task.cancel()
            await asyncio.gather(receive_task, return_exceptions=True)


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()

    controller = SimulationController(
        adapter_factory=websocket.app.state.adapter_factory
    )

    session_id: str | None = None

    try:
        monitor = websocket.app.state.monitor
        session_id = monitor.connect(
            controller.get_state()
        )

        await LiveSession(
            websocket,
            controller,
            monitor,
            session_id,
        ).run()

    except WebSocketDisconnect:
        pass

    finally:
        try:
            if session_id is not None:
                monitor.disconnect(session_id)

        finally:
            try:
                controller.close()

            except SimulationControllerError:
                LOGGER.exception(
                    "Failed to clean up WebSocket simulation."
                )
