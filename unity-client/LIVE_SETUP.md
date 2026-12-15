# Live factory simulation

The live scene uses the existing protocol 1.0 FastAPI bridge, with independent
simulation state per WebSocket connection. The offline replay scene is unchanged.

## Launch

1. Start the server from the Python project root:
   `python -m uvicorn bridge.server:app --host 127.0.0.1 --port 8000`
2. Open `unity-client/` in Unity Hub using the project's Unity version
   (6000.3.27f2).
3. Select **FactorySchedulingAI → Create or Open Live Factory Scene**.
   This creates `Assets/Scenes/FactoryLive.unity` once, or opens it if it exists.
4. Enter Play Mode. Use a 16:9 Game view (e.g., 1440×900 or 1920×1080).
5. Connect to `ws://127.0.0.1:8000/ws`, select SPT, seed 42,
   10 jobs, 3 machines and configure. Start the simulation.
6. For a quicker verification, set the speed near 20x and apply it.
   At the end, expect 32 decisions, 64 events, makespan 76.25,
   total tardiness 121.63 and machine utilization 80%.
7. Reset or configure again to run FIFO, EDD, or PPO. The trained PPO
   checkpoints currently require 10 jobs and 3 machines. The default
   checkpoint is `protocol_seed42_50k`; the client attempts to discover
   available checkpoints from the capabilities endpoint.

The Unity UI uses built-in IMGUI, the standard .NET desktop WebSocket
client, the Unity JSON serializer and procedural primitive meshes. No
third-party Unity package is required. It is designed for Editor and desktop
standalone use, not WebGL.

## Controls

Configure, start, pause, resume, step (paused only), stop, reset,
get_state, ping and set_speed call the corresponding Python commands.
A command is acknowledged before the next mutation can be sent.

The factory floor reflects operation, setup, breakdown and repair events.
Pallets are symbolic job visualization (not physics-based transportation);
they are not authoritative job release or inventory indicators. Python is
the source of truth. At successful completion all pallets turn green.

The agent panel shows the latest scheduling decision, including PPO
action index, action mask, observation length, and reward information.
Final metrics are displayed once the server emits them. Decision count and
event count are live. Speed controls adapter-step cadence rather than
simulation time units per wall-clock second.

A disconnected session cannot resume; reconnect and configure a new run.

## Delivery checklist

- Validate Editor compilation and scene creation.
- Test the four schedulers in Play Mode.
- Test pause, one manual step, resume, stop and reset.
- Test a combined robustness scenario and inspect event labels.
- Compare SPT final metrics to the reference output above.
- Save the generated scene and include its .meta file in Git.
- If producing a desktop build, add FactoryLive.unity to the build scene list.
- Keep server bound to loopback for this local demo.

The Unity runtime and built player need verification on the development
machine. No new Python scheduler logic is introduced.

## Industrial visualization and live analytics

The live scene now contains original procedural CNC-style workcells, control
consoles, status beacons, a floor lane and a symbolic buffer. Labels are
screen-space readouts, not large world-space text. No additional rendering
packages or downloaded assets are required. The moving workpieces and rotating
spindle represent events, not a physics-based manufacturing model.

Enter Play Mode in the existing FactoryLive scene. The **Live timeline** tab
shows time-stamped processing, setup and down spans, including an interrupted
activity resuming after repair. Scroll the timeline for larger factories.
The **Compare runs** tab stores the latest completed run of each scheduler
for matching scenario parameters and seed. Choose any of the five final KPIs.
The PPO checkpoint and deterministic flag are shown. Comparison history is
local to this Unity Play session; it is preserved across Reset and reconnect,
but cleared when exiting Play Mode. The browser independently retains its
own server-side history and can export CSV/JSON.

Use **Open web dashboard** in the connection panel to launch the local
FastAPI dashboard. The browser must be served by the dashboard-enabled
bridge version.

### Regression and standalone player

1. Verify the old replay bootstrap is restricted to the FactoryReplay scene,
   not every scene.
2. In Unity select **FactorySchedulingAI → Validate Live Message Models**,
   then **FactorySchedulingAI → Validate Live Analytics**.
3. Enter Play Mode in FactoryLive and test Standard SPT (76.25 makespan,
   43 steps, 32 decisions, 64 events). Verify the Gantt intervals match
   browser events; test pause, step, resume, stop and reset.
4. Complete four schedulers with identical scenario and seed; use the
   Compare runs tab. Switch between Standard and Combined to verify they
   are not mixed.
5. Turn off Game view Gizmos to remove Unity editor light/camera icons.
6. Stop Play Mode and save FactoryLive. Select
   **FactorySchedulingAI → Build Live Linux Player**. Choose an empty
   output folder outside the Git working tree. Linux Build Support must
   be installed for the active Unity editor version. This builds only the
   live scene without overwriting the replay build scene list.
7. Start the Python server, then run the built executable and repeat the
   Standard SPT test. Confirm shader rendering and WebSocket connection
   in the standalone player as well as the Editor.

This patch changes presentation, not the simulation engine or trained models.
The Unity editor and standalone target must be tested on the development
machine before delivery.
