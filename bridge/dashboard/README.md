# Live analytics dashboard

Start a single local bridge worker from the project root:

```bash
python -m uvicorn bridge.server:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/dashboard in a desktop or mobile browser.
Open the FactoryLive scene in Unity, enter Play Mode, connect to the bridge,
configure the scheduler/scenario, and start. Keep Unity open. The dashboard
observes that **same** Python run; it does not open a simulation WebSocket
or execute another scheduler.

## Views

- Live status, seed, dimensions, simulation time, adapter steps and event counters.
- Final makespan, total/mean tardiness, mean flow time and machine utilization.
- Event-derived Gantt timeline with processing, setup and breakdown/repair.
  Missing timestamps or a truncated trace suppress the timeline instead of
  fabricating segments. Idle time is the background. Hover a segment for details.
- Decision/event progress, latest decision, PPO action mask, observation size,
  per-decision reward (latest), and cumulative reward chart.
- Event distribution, latest events, final utilization per machine, and job
  completion times.
- Five metric comparison charts for the selected scenario. Runs are compared
  only when **all scenario settings except scenario ID** are equal, including
  seed, sizes, uncertainty, breakdown and setup. The newest completed run per
  scheduler is selected; a manually selected completed run is retained in its
  scheduler's comparison slot. The PPO checkpoint and prediction mode are shown.
  These are individual simulation results, not statistical averages.
- Run history, run selector, follow latest toggle, selected run JSON export,
  and matching-comparison CSV export.

The monitor is a read-only observer. It polls the index every 500 ms (after
the prior request completes) and loads detail only when a selected run's
revision changes. Server response / browser scheduling adds to this delay.
Final KPI values are taken from the adapter, not estimated from the charts.
No chart library, CDN, frontend framework or new Python dependency is required.

## API

- `GET /dashboard` — dashboard page
- `GET /api/v1/monitor` — connected session states and captured run summaries
- `GET /api/v1/monitor/runs/{run_id}` — run state, metrics, decisions, events and samples

Original root, health, capabilities and WebSocket protocol remain compatible.

## Limitations and local security

The history is held in the bridge process. It retains current runs and at most
60 archived runs, with up to 20,000 rows per detailed trace type and run.
There is no persistent database or multi-worker shared storage. Export results
before restarting the bridge. Previously executed simulations are not imported.
Full PPO observations are reduced to the observation length in the monitor;
Unity's original decision stream remains unchanged. The dashboard displays
final metrics only after they are calculated by Python.

Run exactly one Uvicorn worker and bind to loopback. The monitor is unauthenticated
and intended only for a local demo. Do not publish it to a network without
adding appropriate access controls. Unity still owns the run controls.

## Test

```bash
python -m pytest tests/test_bridge_monitor.py -v --tb=short -rs
ruff check .
python -m compileall -q bridge/ tests/
python -m pytest -q --tb=short -rs
```

In Unity, run SPT with seed 42, 10 jobs, 3 machines, all robustness options off.
The exact same run should appear in the browser; expected 43 steps, 32 decisions,
64 machine events, makespan 76.25, total tardiness 121.63, utilization 80%.
Run the other algorithms against the same scenario to populate the comparison.
For combined robustness, select all three options and inspect interruption/setup
segments. Test pause, step, resume and reset; the browser should mirror them.
