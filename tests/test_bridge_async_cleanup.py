import asyncio
from unittest.mock import AsyncMock, Mock

import pytest

from bridge.schemas import SimulationStatus
from bridge.server import LiveSession

TIMEOUT = 3.0


class ControlledWebSocket:
    """Control incoming messages and track receive tasks."""

    def __init__(self):
        self.messages = asyncio.Queue()
        self.receive_tasks = []
        self.receive_started = asyncio.Event()
        self.active_receivers = 0
        self.max_active_receivers = 0
        self.cancelled_receivers = 0
        self.finished_receivers = 0
        self.send_json = AsyncMock()

    async def receive(self):
        task = asyncio.current_task()

        self.receive_tasks.append(task)
        self.active_receivers += 1

        self.max_active_receivers = max(
            self.max_active_receivers,
            self.active_receivers,
        )

        self.receive_started.set()

        try:
            message = await self.messages.get()

            if isinstance(message, Exception):
                raise message

            return message

        except asyncio.CancelledError:
            self.cancelled_receivers += 1
            raise

        finally:
            self.active_receivers -= 1
            self.finished_receivers += 1

    def send_text(self, text):
        self.messages.put_nowait(
            {
                "type": "websocket.receive",
                "text": text,
            }
        )

    def disconnect(self):
        self.messages.put_nowait(
            {
                "type": "websocket.disconnect",
                "code": 1000,
            }
        )


def create_session():
    websocket = ControlledWebSocket()

    controller = Mock()
    controller.status = SimulationStatus.IDLE
    controller.get_state.return_value = {
        "status": "idle",
    }

    monitor = Mock()

    session = LiveSession(
        websocket=websocket,
        controller=controller,
        monitor=monitor,
        session_id="async-test-session",
    )

    return session, websocket


def pending_tasks():
    current = asyncio.current_task()

    return {
        task
        for task in asyncio.all_tasks()
        if task is not current and not task.done()
    }


def assert_receive_cleanup(websocket):
    assert websocket.receive_tasks

    assert websocket.active_receivers == 0

    assert (
        websocket.finished_receivers
        == len(websocket.receive_tasks)
    )

    assert all(
        task.done()
        for task in websocket.receive_tasks
    )

    assert websocket.max_active_receivers == 1


def test_normal_disconnect_cleans_receive_task():
    async def scenario():
        baseline = pending_tasks()

        session, websocket = create_session()

        websocket.disconnect()

        await asyncio.wait_for(
            session.run(),
            timeout=TIMEOUT,
        )

        assert_receive_cleanup(websocket)

        assert len(websocket.receive_tasks) == 1
        assert pending_tasks() == baseline

    asyncio.run(scenario())


def test_session_cancellation_cleans_receive_task():
    async def scenario():
        baseline = pending_tasks()

        session, websocket = create_session()

        session_task = asyncio.create_task(
            session.run()
        )

        try:
            await asyncio.wait_for(
                websocket.receive_started.wait(),
                timeout=TIMEOUT,
            )

            assert websocket.active_receivers == 1

            session_task.cancel()

            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(
                    session_task,
                    timeout=TIMEOUT,
                )

            assert session_task.cancelled()

            assert_receive_cleanup(websocket)

            assert websocket.cancelled_receivers == 1
            assert pending_tasks() == baseline

        finally:
            if not session_task.done():
                session_task.cancel()

            await asyncio.gather(
                session_task,
                return_exceptions=True,
            )

    asyncio.run(scenario())


def test_receive_exception_cleans_receive_task():
    async def scenario():
        baseline = pending_tasks()

        session, websocket = create_session()

        websocket.messages.put_nowait(
            RuntimeError("Injected receive failure.")
        )

        with pytest.raises(
            RuntimeError,
            match="Injected receive failure",
        ):
            await asyncio.wait_for(
                session.run(),
                timeout=TIMEOUT,
            )

        assert_receive_cleanup(websocket)
        assert pending_tasks() == baseline

    asyncio.run(scenario())


def test_command_exception_cleans_receive_task(
    monkeypatch,
):
    async def scenario():
        baseline = pending_tasks()

        session, websocket = create_session()

        handler = AsyncMock(
            side_effect=RuntimeError(
                "Injected command failure."
            )
        )

        monkeypatch.setattr(
            session,
            "handle_command",
            handler,
        )

        websocket.send_text('{"type": "ping"}')

        with pytest.raises(
            RuntimeError,
            match="Injected command failure",
        ):
            await asyncio.wait_for(
                session.run(),
                timeout=TIMEOUT,
            )

        handler.assert_awaited_once_with(
            '{"type": "ping"}'
        )

        assert_receive_cleanup(websocket)
        assert pending_tasks() == baseline

    asyncio.run(scenario())


def test_tick_exception_cleans_pending_receive(
    monkeypatch,
):
    async def scenario():
        baseline = pending_tasks()

        session, websocket = create_session()

        session.controller.status = (
            SimulationStatus.RUNNING
        )

        session.next_tick = (
            asyncio.get_running_loop().time()
        )

        async def failing_tick():
            await asyncio.wait_for(
                websocket.receive_started.wait(),
                timeout=TIMEOUT,
            )

            assert websocket.active_receivers == 1

            raise RuntimeError(
                "Injected tick failure."
            )

        tick = AsyncMock(
            side_effect=failing_tick
        )

        monkeypatch.setattr(
            session,
            "tick",
            tick,
        )

        with pytest.raises(
            RuntimeError,
            match="Injected tick failure",
        ):
            await asyncio.wait_for(
                session.run(),
                timeout=TIMEOUT,
            )

        tick.assert_awaited_once()

        assert_receive_cleanup(websocket)

        assert websocket.cancelled_receivers == 1
        assert pending_tasks() == baseline

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "message_count",
    [1, 10, 50],
)
def test_multiple_messages_cleanup(
    message_count,
    monkeypatch,
):
    async def scenario():
        baseline = pending_tasks()

        session, websocket = create_session()

        handler = AsyncMock()

        monkeypatch.setattr(
            session,
            "handle_command",
            handler,
        )

        for index in range(message_count):
            websocket.send_text(
                f"message-{index}"
            )

        websocket.disconnect()

        await asyncio.wait_for(
            session.run(),
            timeout=TIMEOUT,
        )

        assert (
            handler.await_count
            == message_count
        )

        assert [
            call.args[0]
            for call in handler.await_args_list
        ] == [
            f"message-{index}"
            for index in range(message_count)
        ]

        assert_receive_cleanup(websocket)

        assert (
            len(websocket.receive_tasks)
            == message_count + 1
        )

        assert pending_tasks() == baseline

    asyncio.run(scenario())


def test_repeated_sessions_leave_no_pending_tasks():
    async def scenario():
        baseline = pending_tasks()

        for _ in range(20):
            session, websocket = create_session()

            websocket.disconnect()

            await asyncio.wait_for(
                session.run(),
                timeout=TIMEOUT,
            )

            assert_receive_cleanup(websocket)
            assert pending_tasks() == baseline

    asyncio.run(scenario())


def test_concurrent_session_task_isolation():
    async def scenario():
        baseline = pending_tasks()

        first, first_socket = create_session()
        second, second_socket = create_session()

        first_task = asyncio.create_task(
            first.run()
        )

        second_task = asyncio.create_task(
            second.run()
        )

        try:
            await asyncio.wait_for(
                asyncio.gather(
                    first_socket.receive_started.wait(),
                    second_socket.receive_started.wait(),
                ),
                timeout=TIMEOUT,
            )

            first_socket.disconnect()

            await asyncio.wait_for(
                first_task,
                timeout=TIMEOUT,
            )

            assert_receive_cleanup(first_socket)

            assert not second_task.done()
            assert second_socket.active_receivers == 1

            assert not second_socket.receive_tasks[0].done()

            second_socket.disconnect()

            await asyncio.wait_for(
                second_task,
                timeout=TIMEOUT,
            )

            assert_receive_cleanup(second_socket)

            assert pending_tasks() == baseline

        finally:
            for task in (first_task, second_task):
                if not task.done():
                    task.cancel()

            await asyncio.gather(
                first_task,
                second_task,
                return_exceptions=True,
            )

    asyncio.run(scenario())


def test_connected_send_failure_cleans_receive_task():
    async def scenario():
        baseline = pending_tasks()

        session, websocket = create_session()

        async def failing_send(*args, **kwargs):
            await asyncio.wait_for(
                websocket.receive_started.wait(),
                timeout=TIMEOUT,
            )

            raise RuntimeError(
                "Injected send failure."
            )

        websocket.send_json.side_effect = failing_send

        with pytest.raises(
            RuntimeError,
            match="Injected send failure",
        ):
            await asyncio.wait_for(
                session.run(),
                timeout=TIMEOUT,
            )

        assert_receive_cleanup(websocket)

        assert websocket.cancelled_receivers == 1
        assert pending_tasks() == baseline

    asyncio.run(scenario())