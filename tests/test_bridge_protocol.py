import json

import pytest

from bridge.protocol import (
    ProtocolError,
    create_error_response,
    create_response,
    parse_message,
)
from bridge.schemas import (
    CommandType,
    ConfigurePayload,
    EventType,
    SpeedPayload,
)


def test_parse_ping():
    command = parse_message(
        '{"type": "ping", "request_id": "ping-001"}'
    )

    assert command.message.type == CommandType.PING
    assert command.message.request_id == "ping-001"


def test_parse_configuration():
    command = parse_message(
        json.dumps({
            "type": "configure",
            "payload": {
                "scheduler": "SPT",
                "scenario": {"seed": 123},
            },
        })
    )

    assert isinstance(command.payload, ConfigurePayload)
    assert command.payload.scheduler.value == "SPT"
    assert command.payload.scenario.seed == 123


def test_parse_speed():
    command = parse_message(
        '{"type": "set_speed", "payload": '
        '{"simulation_speed": 4.0}}'
    )

    assert isinstance(command.payload, SpeedPayload)
    assert command.payload.simulation_speed == 4.0


@pytest.mark.parametrize(
    "raw_message",
    [
        "invalid json",
        "{",
        "",
        '{"type": "set_speed", "payload": {"simulation_speed": NaN}}',
    ],
)
def test_invalid_json(raw_message):
    with pytest.raises(ProtocolError) as error:
        parse_message(raw_message)

    assert error.value.code == "INVALID_JSON"


@pytest.mark.parametrize(
    "raw_message",
    ["[]", "null", "123", '"hello"'],
)
def test_non_object_message(raw_message):
    with pytest.raises(ProtocolError) as error:
        parse_message(raw_message)

    assert error.value.code == "INVALID_MESSAGE"


def test_invalid_command():
    with pytest.raises(ProtocolError) as error:
        parse_message('{"type": "unknown"}')

    assert error.value.code == "INVALID_MESSAGE"


def test_invalid_protocol_version():
    with pytest.raises(ProtocolError) as error:
        parse_message(
            '{"type": "ping", "protocol_version": "2.0"}'
        )

    assert error.value.code == "INVALID_MESSAGE"


def test_invalid_configuration():
    with pytest.raises(ProtocolError) as error:
        parse_message(
            '{"type": "configure", "request_id": "cfg-001", '
            '"payload": {"scheduler": "UNKNOWN"}}'
        )

    assert error.value.code == "INVALID_PAYLOAD"
    assert error.value.request_id == "cfg-001"
    assert error.value.details


def test_unexpected_payload():
    with pytest.raises(ProtocolError) as error:
        parse_message(
            '{"type": "ping", "payload": {"unknown": true}}'
        )

    assert error.value.code == "INVALID_PAYLOAD"


def test_create_response():
    response = create_response(
        EventType.PONG,
        {"status": "healthy"},
        "ping-001",
    )

    assert response["type"] == "pong"
    assert response["protocol_version"] == "1.0"
    assert response["request_id"] == "ping-001"
    assert response["payload"]["status"] == "healthy"


def test_create_error_response():
    error = ProtocolError(
        code="INVALID_PAYLOAD",
        message="Invalid configuration.",
        request_id="cfg-001",
    )

    response = create_error_response(error)

    assert response["type"] == "error"
    assert response["request_id"] == "cfg-001"
    assert response["payload"]["code"] == "INVALID_PAYLOAD"
