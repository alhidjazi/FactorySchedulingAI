"""Read-only, bounded live telemetry for local dashboard clients."""

from collections import deque
from copy import deepcopy
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from bridge.adapters.base import AdapterStepResult

MAX_ARCHIVED_RUNS = 60
MAX_TRACE_ROWS = 20000


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


class MonitoredRun:
    def __init__(self, session_id: str, state: dict[str, Any]):
        self.session_id = session_id
        self.state = deepcopy(state)
        self.started_at = utc_now()
        self.updated_at = self.started_at
        self.ended_at: str | None = None
        self.end_reason: str | None = None
        self.revision = 0
        self.event_count = 0
        self.decisions: deque[dict[str, Any]] = deque(maxlen=MAX_TRACE_ROWS)
        self.events: deque[dict[str, Any]] = deque(maxlen=MAX_TRACE_ROWS)
        self.samples: deque[dict[str, Any]] = deque(maxlen=MAX_TRACE_ROWS)
        self.update(state)

    def update(self, state: dict[str, Any]) -> None:
        self.state = deepcopy(state)
        self.updated_at = utc_now()
        self.revision += 1
        if state["is_finished"] and self.end_reason is None:
            self.finish(state["status"], count_revision=False)

    def finish(self, reason: str, *, count_revision: bool = True) -> None:
        if self.end_reason is None:
            self.end_reason = reason
            self.ended_at = utc_now()
            self.updated_at = self.ended_at

            if (
                reason in {"reset", "disconnected"}
                and self.state.get("status") in {"running", "paused"}
            ):
                self.state.update({
                    "status": "stopped",
                    "is_finished": True,
                    "is_active": False,
                })

            if count_revision:
                self.revision += 1

    def append_step(self, result: AdapterStepResult) -> None:
        for decision in result.decisions:
            row = decision.to_dict()
            observation = row.pop("observation", None)
            row["observation_size"] = len(observation) if observation else None
            self.decisions.append(row)
        # Time, machine and operation fields are retained exactly as emitted.
        self.events.extend(deepcopy(result.events))
        self.event_count += len(result.events)
        self.samples.append({
            "time": self.state["current_time"],
            "step": self.state["step_count"],
            "decisions": self.state["decision_count"],
            "events": self.event_count,
        })
        self.revision += 1

    def summary(self, *, connected: bool) -> dict[str, Any]:
        return {
            **self.state,
            "session_id": self.session_id,
            "connected": connected,
            "started_at": self.started_at,
            "updated_at": self.updated_at,
            "ended_at": self.ended_at,
            "end_reason": self.end_reason,
            "revision": self.revision,
            "event_count": self.event_count,
            "trace_truncated": (
                self.event_count > len(self.events)
                or self.state["decision_count"] > len(self.decisions)
                or self.state["step_count"] > len(self.samples)
            ),
        }

    def detail(self, *, connected: bool) -> dict[str, Any]:
        return {
            **self.summary(connected=connected),
            "decisions": list(self.decisions),
            "events": list(self.events),
            "samples": list(self.samples),
        }


class LiveMonitor:
    """Single event-loop observer; never creates or advances an adapter.

    Keep all active runs and the newest completed/stopped/interrupted runs.
    History is process-local and intentionally not a permanent database.
    """

    def __init__(self):
        self.sessions: dict[str, dict[str, Any]] = {}
        self.runs: dict[str, MonitoredRun] = {}

    def connect(self, state: dict[str, Any]) -> str:
        session_id = uuid4().hex
        self.sessions[session_id] = deepcopy(state)
        return session_id

    def update(self, session_id: str, state: dict[str, Any]) -> None:
        previous = self.sessions[session_id]
        old_id = previous.get("run_id")
        run_id = state.get("run_id")
        if old_id and old_id != run_id:
            self.runs[old_id].finish("reset" if not run_id else "replaced")
        self.sessions[session_id] = deepcopy(state)
        if run_id:
            if run_id not in self.runs:
                self.runs[run_id] = MonitoredRun(session_id, state)
            else:
                self.runs[run_id].update(state)
        self._prune()

    def step(
        self,
        session_id: str,
        state: dict[str, Any],
        result: AdapterStepResult,
    ) -> None:
        self.update(session_id, state)
        run_id = state["run_id"]
        self.runs[run_id].append_step(result)

    def disconnect(self, session_id: str) -> None:
        state = self.sessions.pop(session_id)
        run_id = state.get("run_id")
        if run_id and run_id in self.runs:
            self.runs[run_id].finish("disconnected")
        for run in self.runs.values():
            if run.session_id == session_id:
                run.revision += 1
        self._prune()

    def _prune(self) -> None:
        current = {
            state.get("run_id") for state in self.sessions.values()
        }
        archived = [
            run_id
            for run_id, run in self.runs.items()
            if run.end_reason is not None and run_id not in current
        ]
        for run_id in archived[:-MAX_ARCHIVED_RUNS]:
            del self.runs[run_id]

    def index(self) -> dict[str, Any]:
        return {
            "sessions": [
                {"session_id": session_id, **state}
                for session_id, state in self.sessions.items()
            ],
            "runs": [
                run.summary(connected=run.session_id in self.sessions)
                for run in reversed(self.runs.values())
            ],
            "history_limit": MAX_ARCHIVED_RUNS,
            "trace_limit": MAX_TRACE_ROWS,
            "storage": "memory",
        }

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        run = self.runs.get(run_id)
        if run is None:
            return None
        return run.detail(connected=run.session_id in self.sessions)
