from datetime import UTC, datetime

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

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

app = FastAPI(
    title="FactorySchedulingAI Live Bridge",
    description="Live communication bridge between Python and Unity.",
    version=PROTOCOL_VERSION,
)


@app.get("/")
async def root():
    return {
        "service": "FactorySchedulingAI Live Bridge",
        "protocol_version": PROTOCOL_VERSION,
        "status": "running",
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
        "schedulers": [
            scheduler.value
            for scheduler in SchedulerType
        ],
        "supported_features": [
            "machine_breakdown",
            "processing_time_uncertainty",
            "sequence_dependent_setup",
        ],
        "implemented_commands": [
            "ping",
            "configure",
            "get_state",
            "set_speed",
            "reset",
        ],
        "simulation_ready": False,
        "websocket_endpoint": "/ws",
    }


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()

    configuration: ConfigurePayload | None = None
    status = SimulationStatus.IDLE

    try:
        await websocket.send_json(
            create_response(
                EventType.CONNECTED,
                {
                    "message": "FactorySchedulingAI bridge connected.",
                    "simulation_ready": False,
                    "status": status.value,
                },
            )
        )

        while True:
            raw_message = await websocket.receive_text()

            try:
                command = parse_message(raw_message)

                message = command.message
                request_id = message.request_id

                match message.type:
                    case CommandType.PING:
                        response = create_response(
                            EventType.PONG,
                            {
                                "timestamp": datetime.now(
                                    UTC
                                ).isoformat(),
                            },
                            request_id,
                        )

                    case CommandType.CONFIGURE:
                        configuration = ConfigurePayload.model_validate(
                            command.payload.model_dump()
                        )

                        status = SimulationStatus.CONFIGURED

                        response = create_response(
                            EventType.CONFIGURED,
                            {
                                "status": status.value,
                                "simulation_ready": False,
                                "configuration": (
                                    configuration.model_dump(
                                        mode="json"
                                    )
                                ),
                            },
                            request_id,
                        )

                    case CommandType.GET_STATE:
                        response = create_response(
                            EventType.STATE_UPDATE,
                            {
                                "status": status.value,
                                "simulation_ready": False,
                                "configuration": (
                                    configuration.model_dump(
                                        mode="json"
                                    )
                                    if configuration is not None
                                    else None
                                ),
                            },
                            request_id,
                        )

                    case CommandType.SET_SPEED:
                        if configuration is None:
                            raise ProtocolError(
                                code="NOT_CONFIGURED",
                                message="Configure a scenario first.",
                                request_id=request_id,
                            )

                        speed = SpeedPayload.model_validate(
                            command.payload.model_dump()
                        )

                        configuration = configuration.model_copy(
                            update={
                                "simulation_speed": (
                                    speed.simulation_speed
                                ),
                            }
                        )

                        response = create_response(
                            EventType.ACK,
                            {
                                "command": message.type.value,
                                "simulation_speed": (
                                    configuration.simulation_speed
                                ),
                            },
                            request_id,
                        )

                    case CommandType.RESET:
                        configuration = None
                        status = SimulationStatus.IDLE

                        response = create_response(
                            EventType.ACK,
                            {
                                "command": message.type.value,
                                "status": status.value,
                            },
                            request_id,
                        )

                    case _:
                        raise ProtocolError(
                            code="NOT_IMPLEMENTED",
                            message=(
                                f"Command '{message.type.value}' "
                                "is not implemented yet."
                            ),
                            request_id=request_id,
                        )

                await websocket.send_json(response)

            except ProtocolError as error:
                await websocket.send_json(
                    create_error_response(error)
                )

    except WebSocketDisconnect:
        pass
