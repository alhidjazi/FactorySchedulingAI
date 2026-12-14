import json
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from bridge.schemas import (
    BridgeModel,
    ClientMessage,
    CommandType,
    ConfigurePayload,
    ErrorPayload,
    EventType,
    ServerMessage,
    SpeedPayload,
)


class EmptyPayload(BridgeModel):
    """Payload for commands without parameters."""


@dataclass(frozen=True)
class ParsedCommand:
    message: ClientMessage
    payload: BridgeModel


class ProtocolError(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        request_id: str | None = None,
        details: list[dict[str, Any]] | None = None,
    ):
        super().__init__(message)

        self.code = code
        self.message = message
        self.request_id = request_id
        self.details = details or []


PAYLOAD_SCHEMAS: dict[CommandType, type[BridgeModel]] = {
    CommandType.CONFIGURE: ConfigurePayload,
    CommandType.SET_SPEED: SpeedPayload,
}


def validation_details(
    error: ValidationError,
) -> list[dict[str, Any]]:
    return [
        {
            "location": list(item["loc"]),
            "message": item["msg"],
            "type": item["type"],
        }
        for item in error.errors(
            include_url=False,
            include_context=False,
            include_input=False,
        )
    ]


def reject_json_constant(value: str):
    raise ValueError(f"Invalid JSON constant: {value}")


def parse_message(raw_message: str) -> ParsedCommand:
    try:
        data = json.loads(
            raw_message,
            parse_constant=reject_json_constant,
        )
    except ValueError as error:
        raise ProtocolError(
            code="INVALID_JSON",
            message="Message must contain valid JSON.",
        ) from error

    if not isinstance(data, dict):
        raise ProtocolError(
            code="INVALID_MESSAGE",
            message="Message must be a JSON object.",
        )

    request_id = data.get("request_id")

    if (
        not isinstance(request_id, str)
        or len(request_id) > 100
    ):
        request_id = None

    try:
        message = ClientMessage.model_validate(data)

    except ValidationError as error:
        raise ProtocolError(
            code="INVALID_MESSAGE",
            message="Message validation failed.",
            request_id=request_id,
            details=validation_details(error),
        ) from error

    payload_schema = PAYLOAD_SCHEMAS.get(
        message.type,
        EmptyPayload,
    )

    try:
        payload = payload_schema.model_validate(
            message.payload
        )

    except ValidationError as error:
        raise ProtocolError(
            code="INVALID_PAYLOAD",
            message="Command payload validation failed.",
            request_id=message.request_id,
            details=validation_details(error),
        ) from error

    return ParsedCommand(
        message=message,
        payload=payload,
    )


def create_response(
    event_type: EventType,
    payload: dict[str, Any] | None = None,
    request_id: str | None = None,
) -> dict[str, Any]:
    response = ServerMessage(
        type=event_type,
        request_id=request_id,
        payload=payload or {},
    )

    return response.model_dump(mode="json")


def create_error_response(
    error: ProtocolError,
) -> dict[str, Any]:
    payload = ErrorPayload(
        code=error.code,
        message=error.message,
        details=error.details,
    )

    return create_response(
        event_type=EventType.ERROR,
        payload=payload.model_dump(mode="json"),
        request_id=error.request_id,
    )
