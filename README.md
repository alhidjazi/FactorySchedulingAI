# FactorySchedulingAI

### AI-Based Dynamic Factory Production Scheduling Using Reinforcement Learning

A reproducible simulation-based investigation of **Maskable Proximal Policy Optimization (MaskablePPO)** and classical dispatching rules, integrated with an interactive Unity factory environment.

![Python](https://img.shields.io/badge/Python-3.11-3776AB)
![Unity](https://img.shields.io/badge/Unity-6.3_LTS-222222)
![Tests](https://img.shields.io/badge/Tests-1359_passed-brightgreen)
![Code quality](https://img.shields.io/badge/Ruff-passed-brightgreen)
![Release](https://img.shields.io/badge/Linux_x86--64-verified-brightgreen)

**Author:** Ousman Moussa Mahamat

**Repository:** [alhidjazi/FactorySchedulingAI](https://github.com/alhidjazi/FactorySchedulingAI)

**Release:** Locally validated research prototype · December 19, 2026

[Research scope](#1-research-scope) · [Methodology](#2-methodology) · [Architecture](#3-system-architecture) · [Results](#5-experimental-results) · [Quick start](#9-quick-start) · [Reproducibility](#10-reproducibility-and-artifacts) · [Release validation](#11-software-quality-and-delivery) · [Limitations](#12-limitations-and-future-work)

## Abstract

Dynamic manufacturing systems require scheduling decisions in the presence of job arrivals, resource constraints and operational disturbances. This project develops a discrete-event job-shop simulator, classical scheduling baselines and an action-masked reinforcement learning environment to study the effectiveness of learned dispatching policies. Python provides the authoritative simulation and scheduling logic; a Unity-based factory interface and a browser dashboard provide interactive control, visualization and inspection.

The primary experiment compares FIFO, SPT, EDD and three validation-selected MaskablePPO policies across **30 identical held-out nominal factory scenarios** (10 jobs, 3 machines). The experimental dataset includes 180 raw runs, which are aggregated into 120 scenario-level algorithm records for paired statistical analysis. SPT achieves the lowest mean total tardiness (103.196), makespan (67.297) and mean flow time (32.317). The fixed-policy PPO mean is higher on these three costs; the paired differences against SPT are statistically significant under the specified multiple-comparison procedure. A separate 270-run experiment characterizes classical scheduling scalability, while dynamic-scenario, resource-lifecycle and standalone-player tests assess software behavior.

The system's final local Linux release passed 1,359 automated Python tests, 21 subtests and both final player smoke tests. The research results support the usefulness of a reproducible simulation and evaluation framework, but do not establish a performance advantage for the trained PPO policies.

**Keywords:** dynamic job-shop scheduling, reinforcement learning, MaskablePPO, dispatching rules, discrete-event simulation, action masking, statistical evaluation, digital twin prototype.

## 1. Research scope

### 1.1. Research questions

| Research question | Current evidence |
|---|---|
| **RQ1.** Does an RL dispatch policy reduce total tardiness and makespan relative to FIFO, EDD and SPT under dynamic job arrivals and disruption? | Partially addressed. The nominal 10×3 comparison favors SPT; a comprehensive matched disruption study remains open. |
| **RQ2.** How does each tardiness, setup and utilization reward component affect the learned policy's behavior? | Open. The current reward penalizes elapsed time and newly completed job tardiness. Explicit setup/utilization reward variants and ablation experiments are not completed. |

### 1.2. Contributions

- A seed-controlled discrete-event simulator supporting job arrivals, operation precedence, machine eligibility, breakdown/repair, processing uncertainty and sequence-dependent setup.
- A shared simulation framework for FIFO, SPT, EDD and MaskablePPO, with feasibility enforced through action masking.
- A frozen multi-model evaluation protocol with disjoint training, validation and test seed pools, artifact integrity checks and paired inference.
- A computational scalability study for classical dispatching across three factory sizes; independent live-server resource and model-cache stress tests.
- An interactive Python–Unity factory prototype with live controls, Gantt timelines, KPI comparisons, scheduling-agent inspection and a read-only browser dashboard.
- A verified release package containing source, a Linux player, academic artifacts and acceptance evidence.

### 1.3. Scope of evidence

The nominal scientific comparison, classical scalability experiment and engineering integration tests answer different questions. Their sample counts must not be pooled. The Unity application is an interactive digital-twin **prototype of the simulated factory**, not a system connected to physical industrial equipment.

## 2. Methodology

### 2.1. Manufacturing model

The system represents jobs as ordered operations with processing requirements and release times. Each job may proceed only when its next operation is ready and a compatible machine is available. The discrete-event engine advances simulation time, processes machine events, schedules operations and records completion times.

| Feature | Nominal experiment | Additional supported scenario behavior |
|---|---|---|
| Jobs / machines | 10 / 3 | Classical evaluation also covers 25 / 3 and 50 / 3 |
| Operations per job | 2–4 | Configurable scenario generator |
| Nominal processing time | 3–12 simulated units | Processing-time uncertainty |
| Maximum release time | 20 | Dynamic arrivals |
| Due-date factor | 1.5 | Configurable tightness |
| Machine breakdown | None | Breakdown and repair injection |
| Sequence-dependent setup | Disabled | Family-dependent setup times |

The official PPO comparison uses the nominal distribution only: no breakdown, uncertainty or setup. The additional dynamic conditions are exercised in dedicated integration tests; they are not part of the primary inferential dataset.

### 2.2. Scheduling methods

| Method | Dispatching principle |
|---|---|
| FIFO — First In, First Out | Prioritizes eligible work by arrival/order. |
| SPT — Shortest Processing Time | Prioritizes eligible operations with shorter processing requirements. |
| EDD — Earliest Due Date | Prioritizes eligible work by job due date. |
| MaskablePPO | Learns dispatch decisions from the factory state and a scalar reward, selecting only currently valid actions. |

All four methods use the same simulation engine and scenario definitions. The dispatching rules are deterministic reference methods; precise eligibility and tie-breaking behavior are defined in the repository implementations.

### 2.3. Reinforcement learning formulation

| Element | Implementation |
|---|---|
| Environment | `FactorySchedulingEnv` in `rl_env/factory_env.py` |
| Interface | Gymnasium |
| Nominal observation | Normalized `Box(0.0, 1.0, (109,), float32)` |
| Nominal action space | `Discrete(30)`, job–machine assignments |
| Feasibility | Dynamic `action_masks()` for eligible operations and available machines |
| Policy | MaskablePPO, `MlpPolicy` |
| Reward | Negative sum of elapsed time and newly completed job tardiness, normalized by time scale |
| Episode end | Successful completion or explicitly handled truncation/failure |

The reward encourages the policy to reduce a combined scheduling cost:

$$
r_t=-\frac{\Delta t+\sum_{j\in\mathcal{C}_t}\max(0,C_j-d_j)}{s}
$$

Here, $\Delta t$ is elapsed simulation time, $\mathcal{C}_t$ contains jobs newly completed during the transition, $C_j$ and $d_j$ denote completion time and due date, and $s$ is the environment's time scale. Mean flow time is evaluated as a KPI, not directly optimized by this reward. Setup and utilization do not have separately ablated reward terms.

The action mask reduces infeasible decisions without establishing optimality of the resulting policy. The selected checkpoints use fixed 10×3 dimensions; the 25×3 and 50×3 configurations have observation/action dimensions 244/75 and 469/150, respectively.

### 2.4. Performance metrics

For $n$ jobs with release time $a_j$, completion time $C_j$ and due date $d_j$:

| Metric | Definition | Interpretation |
|---|---|---|
| Makespan | $\max_j C_j$ | Total simulated completion horizon; lower is better |
| Mean flow time | $\frac{1}{n}\sum_j(C_j-a_j)$ | Mean time spent in the production system; lower is better |
| Total tardiness | $\sum_j\max(0,C_j-d_j)$ | Aggregate delivery delay; primary cost |
| Mean tardiness | Total tardiness divided by $n$ | Delay per job; lower is better |
| Machine utilization | Recorded operating utilization over the simulation horizon | Descriptive resource-use metric |

Overall utilization aggregates machine-level values. Higher utilization does not necessarily imply lower scheduling costs. Simulation time, measured wall-clock runtime and process memory are reported separately.

## 3. System architecture

Python owns scheduling decisions, simulated time, machine/job state and metric calculation. Unity visualizes the authoritative state and submits control commands; the browser dashboard observes the same server data. Neither visualization layer duplicates the scheduling engine.

```mermaid
flowchart TB
    subgraph Client["Interaction and visualization"]
        U["Unity FactoryLive<br/>3D visualization · controls · Gantt · AI inspection"]
        D["Browser dashboard<br/>Monitor · charts · exports"]
    end
    subgraph Server["Python live bridge"]
        W["FastAPI / Uvicorn"]
        C["Per-session SimulationController"]
        F["SchedulerAdapterFactory"]
        M["CPU ModelRegistry"]
        H["Bounded LiveMonitor"]
    end
    subgraph Core["Scheduling and simulation"]
        B["FIFO / SPT / EDD"]
        P["Gymnasium + MaskablePPO"]
        S["SimPy factory simulation"]
        K["Events, decisions and metrics"]
    end
    U <-->|WebSocket 1.0| W
    D -->|Read-only HTTP| W
    W --> C --> F
    F --> B
    F --> P
    M --> P
    B --> S
    P --> S
    S --> K --> H
    H --> W
    S --> E["Offline experiments and statistical analysis"]
```

### Repository structure

```text
FactorySchedulingAI/
├── factory_sim/             # Domain models, simulator and performance metrics
├── baselines/               # FIFO, SPT, EDD and scheduling runner
├── rl_env/                  # Gymnasium interface and action masking
├── agents/                  # MaskablePPO training and evaluation
├── bridge/                  # Protocol, adapters, controller, model registry
│   └── dashboard/           # Browser analytics and export
├── experiments/
│   ├── scenarios.py         # Seed-controlled factory generation
│   ├── seed_splits.py       # Experimental seed protocol
│   ├── academic_comparison/  # Frozen models, execution, aggregation,
│   │                       # statistics, scalability and visualization
│   └── resource_benchmarks/  # Process-level resource measurements
├── scripts/                 # Supporting experiments and replay utilities
├── unity-client/
│   ├── Assets/Scenes/       # FactoryLive.unity and FactoryReplay.unity
│   ├── Assets/Scripts/      # Live controller, dashboard and visualization
│   └── Assets/Editor/       # Scene and build tooling
├── tests/                   # Automated regression and integration tests
├── models/                  # Local checkpoint artifacts (Git-ignored)
├── results/                 # Local experiment artifacts (Git-ignored)
├── requirements.txt
├── requirements-bridge.txt
└── README.md
```

See the source directories for implementation details: [simulator](factory_sim/), [RL environment](rl_env/), [agent](agents/), [live bridge](bridge/), [academic pipeline](experiments/academic_comparison/) and [Unity project](unity-client/).

## 4. Experimental protocol

### 4.1. Frozen scenario partitions

| Partition | Inclusive seed range | Size | Purpose |
|---|---|---:|---|
| Training | 10000–19999 | 10,000 | Sampled scenario resets during learning |
| Validation | 20000–20029 | 30 | Checkpoint selection |
| Test | 30000–30029 | 30 | Matched held-out evaluation |

Three separate model seeds (42, 43 and 44) use the same nominal generator and validation protocol. Original logs and checkpoint digests are preserved. No logged training seed falls outside its designated pool or overlaps validation/test. The analysis is retrospective: existing test data had already been inspected before the final academic analysis, so this is not a blinded or preregistered confirmation.

### 4.2. Training configuration and checkpoint selection

| Parameter | Value |
|---|---:|
| Requested / actual timesteps per model | 50,000 / 50,176 |
| Training and evaluation device for the official protocol | CPU |
| Learning rate | 0.0003 |
| Rollout length / batch size | 512 / 64 |
| Training epochs | 10 |
| Discount factor (gamma) | 0.99 |
| GAE lambda | 0.95 |
| Entropy coefficient | 0.01 |
| Validation interval | 2,048 steps |

Selection minimizes validation mean total tardiness, then mean makespan, then checkpoint timestep. The final training checkpoint is not automatically selected.

| Model seed | Selected checkpoint | Validation tardiness | Validation makespan |
|---:|---:|---:|---:|
| 42 | 4,096 | 231.1620 | 89.0267 |
| 43 | 22,528 | 235.2213 | 87.2733 |
| 44 | 16,384 | 233.0057 | 86.6840 |

An independent audit recalculated 75 validation evaluations containing 2,250 completed episodes and reproduced the recorded selections. Checkpoint files are fixed during test evaluation.

### 4.3. Matched experimental design

```mermaid
flowchart LR
    T["30 held-out scenario seeds"] --> B["3 classical rules<br/>90 runs"]
    T --> P["3 frozen PPO policies<br/>90 runs"]
    P --> A["Equal-weight policy mean<br/>per scenario"]
    B --> R["120 algorithm-level records<br/>30 paired blocks"]
    A --> R
    R --> S["Descriptive statistics<br/>Friedman · Wilcoxon · effects · CIs"]
```

The experimental unit is the scenario, not the individual PPO inference run. Averaging the three fixed policies yields one PPO value per scenario. It estimates mean performance across those policies; it is neither an action-selecting ensemble nor 90 independent PPO observations.

## 5. Experimental results

### 5.1. Nominal held-out 10×3 comparison

Mean ± sample standard deviation across 30 paired scenario blocks. Time metrics are simulated units; utilization is in percent, with SD in percentage points.

| Algorithm | Total tardiness ↓ | Makespan ↓ | Mean flow time ↓ | Mean tardiness ↓ | Overall utilization (%) |
|---|---:|---:|---:|---:|---:|
| FIFO | 173.87 ± 32.09 | 82.01 ± 8.94 | 39.23 ± 4.44 | 17.39 ± 3.21 | 87.66 ± 3.39 |
| **SPT** | **103.20 ± 25.88** | **67.30 ± 7.09** | **32.32 ± 4.64** | **10.32 ± 2.59** | 86.06 ± 4.18 |
| EDD | 166.48 ± 40.09 | 85.92 ± 10.43 | 38.81 ± 5.64 | 16.65 ± 4.01 | 85.29 ± 3.88 |
| PPO (three-policy mean) | 229.32 ± 38.47 | 86.56 ± 8.61 | 45.29 ± 5.29 | 22.93 ± 3.85 | 87.59 ± 2.54 |

```mermaid
xychart-beta
    title "Mean total tardiness — 30 held-out scenarios"
    x-axis ["FIFO", "SPT", "EDD", "PPO"]
    y-axis "Simulated time units" 0 --> 250
    bar [173.8697, 103.1960, 166.4760, 229.3203]
```

**Principal finding.** SPT has the lowest mean across all four cost metrics. PPO has a higher mean total tardiness (122.22%), makespan (28.63%) and mean flow time (40.14%) relative to SPT. Comparable utilization does not offset these cost differences. The experiment therefore does not support superiority of the selected PPO policies on the nominal test distribution.

### 5.2. Statistical inference

The primary endpoint is total tardiness; makespan is secondary and mean flow time is supporting. Mean tardiness is a linear rescaling at fixed job count; utilization remains descriptive.

- Friedman omnibus tests compare the four methods within matched scenario blocks; Kendall's W reports the omnibus effect size.
- Two-sided Wilcoxon signed-rank tests assess nonzero paired differences. Holm correction applies across three omnibus tests and, separately, a single family of 18 pairwise tests. Pairwise significance requires both adjusted tests to satisfy the 0.05 criterion.
- Signed rank-biserial effect sizes and wins/ties/losses communicate direction and magnitude. Paired percentile bootstrap confidence intervals use 20,000 scenario-block resamples with seed 20261219; intervals are not multiplicity-adjusted.

| Endpoint | Friedman statistic | Holm-adjusted p | Kendall's W |
|---|---:|---:|---:|
| Total tardiness | 71.3200 | 6.6787 × 10⁻¹⁵ | 0.7924 |
| Makespan | 61.4396 | 2.8949 × 10⁻¹³ | 0.6827 |
| Mean flow time | 71.3200 | 6.6787 × 10⁻¹⁵ | 0.7924 |

All three omnibus tests and 15 of 18 pairwise comparisons satisfy the analysis significance criterion.

| PPO − SPT | Mean paired difference | 95% bootstrap CI | Holm-adjusted p | Rank-biserial | PPO wins/ties/losses |
|---|---:|---:|---:|---:|---:|
| Total tardiness | +126.124 | [113.831, 138.919] | 3.35276 × 10⁻⁸ | +1.000 | 0/0/30 |
| Makespan | +19.265 | [17.324, 21.315] | 3.35276 × 10⁻⁸ | +1.000 | 0/0/30 |
| Mean flow time | +12.973 | [11.640, 14.349] | 3.35276 × 10⁻⁸ | +1.000 | 0/0/30 |

Positive differences indicate higher PPO costs. PPO also has significantly higher tardiness and flow time than FIFO and EDD. The PPO–EDD makespan difference is not significant (adjusted p = 1); this does not establish equivalence.

### 5.3. Variability across trained policies

| PPO model seed | Mean total tardiness | Mean makespan | Mean flow time |
|---:|---:|---:|---:|
| 42 | 236.9457 | 87.3553 | 46.0692 |
| 43 | 222.1910 | 86.5603 | 44.4682 |
| 44 | 228.8243 | 85.7690 | 45.3325 |

Mean within-scenario SD across the three policies is 35.3676 for total tardiness, 5.6376 for makespan and 3.6093 for mean flow time. These are variability summaries for the fixed models; they are not uncertainty estimates from an unrestricted population of training seeds.

## 6. Computational scalability

A separate isolated-subprocess CPU experiment evaluates **270 classical scheduling cases**: 3 sizes × 3 rules × 30 matched historical seeds. The scenario pool (42, 123, 456, 789, 2026 and 1001–1025) is distinct from the official PPO test pool. Each case uses a fresh worker process and reproducibly shuffled execution order.

### 6.1. Classical scheduling performance by factory size

The earlier baseline benchmark uses the same historical seed pool. The deterministic scheduling KPIs were reproduced by the later scalability experiment; the table below reports means from the historical baseline CSVs.

| Size | Scheduler | Makespan ↓ | Mean flow time ↓ | Total tardiness ↓ |
|---|---|---:|---:|---:|
| 10×3 | FIFO | 81.22 | 38.51 | 171.76 |
| 10×3 | SPT | **66.29** | **31.04** | **93.79** |
| 10×3 | EDD | 81.47 | 36.68 | 148.71 |
| 25×3 | FIFO | 192.87 | 93.57 | 1797.56 |
| 25×3 | SPT | **137.80** | **66.79** | **1122.26** |
| 25×3 | EDD | 189.82 | 82.63 | 1517.91 |
| 50×3 | FIFO | 382.75 | 188.09 | 8278.74 |
| 50×3 | SPT | **272.72** | **134.32** | **5582.35** |
| 50×3 | EDD | 385.97 | 168.36 | 7283.96 |

SPT also has the lowest mean costs in these classical comparisons. Do not compare the 10×3 row in this historical seed pool directly with PPO in Section 5, which uses a different test pool.

### 6.2. Measured execution cost

Mean simulation wall time ± sample SD (milliseconds):

| Scheduler | 10×3 | 25×3 | 50×3 |
|---|---:|---:|---:|
| FIFO | 2.37 ± 0.67 | 7.31 ± 1.59 | 19.50 ± 2.28 |
| SPT | 2.44 ± 0.71 | 7.21 ± 0.76 | 22.09 ± 4.91 |
| EDD | 2.59 ± 0.99 | 7.07 ± 1.52 | 20.04 ± 3.97 |

Mean measured RSS increase (MiB):

| Scheduler | 10×3 | 25×3 | 50×3 |
|---|---:|---:|---:|
| FIFO | 0.0513 | 0.1065 | 0.2010 |
| SPT | 0.0507 | 0.1083 | 0.2033 |
| EDD | 0.0508 | 0.1073 | 0.2020 |

Mean operation counts are 29.6, 74.1 and 151.1. Runtime and measured memory increase with problem size. The timings exclude process startup, resource sampling and serialization; RSS includes the Python process and is not algorithm-only peak memory. These observations characterize the tested workloads, not asymptotic complexity or larger PPO performance.

## 7. Dynamic manufacturing and interactive validation

### 7.1. FactoryLive

The Unity 6.3 LTS application renders CNC-style workcells, conveyors and jobs and exposes:

- Scheduler and compatible checkpoint selection; seed, job and machine configuration.
- Breakdown/repair, processing uncertainty and sequence-dependent setup.
- Start, pause, resume, manual step, stop, reset and speed controls.
- Machine-state indicators, event-derived Gantt timeline, KPI comparisons and AI decision inspection.
- Live WebSocket connection, reconnect and graceful shutdown.

The production scene is [FactoryLive.unity](unity-client/Assets/Scenes/FactoryLive.unity). FactoryReplay is optional and is not the default entry point.

| Interface | Local endpoint |
|---|---|
| Service health | `http://127.0.0.1:8000/health` |
| Capabilities and models | `http://127.0.0.1:8000/api/v1/capabilities` |
| Live monitor | `http://127.0.0.1:8000/api/v1/monitor` |
| Browser dashboard | `http://127.0.0.1:8000/dashboard` |
| Unity WebSocket | `ws://127.0.0.1:8000/ws` |

### 7.2. Standalone reference scenarios

Engineering acceptance uses seed 42, ten jobs and three machines. **Standard** has no disturbances. **Combined** adds an M1 breakdown at time 25 with repair duration 5, ±20% processing uncertainty, three setup families and setup scale 1. PPO uses deterministic `protocol_seed42_50k`.

| Algorithm | Standard makespan | Standard tardiness | Combined makespan | Combined tardiness |
|---|---:|---:|---:|---:|
| FIFO | 87.98 | 227.63 | 96.25 | 276.41 |
| SPT | 76.25 | 121.63 | 94.31 | 203.82 |
| EDD | 82.98 | 141.14 | 98.89 | 214.92 |
| PPO | 97.25 | 260.36 | 107.28 | 341.35 |

All eight reference cases completed ten jobs with 32 scheduling decisions, finite principal metrics, no errors or truncated traces, and matched reference makespans within 0.005 simulated units. These fixed-instance checks validate integration and repeatability, not robust-policy superiority.

A separate pause/manual-step/resume check verified that paused time and counters do not advance and that changing speed from 1× to 4× preserves the completed PPO combined reference. The server also accepted a fresh session after disconnect, completed an SPT run at 20×, and removed sessions on shutdown.

## 8. Runtime resource evaluation

The live server uses application-owned cached CPU models, per-session controllers, and a bounded in-memory history. Linux procfs measurements track RSS, PSS, USS, swap, threads and open descriptors outside the server process.

Two full 90-run benchmarks use the same fixed standard scenario (seed 42) and history capacity (60). The baseline group contains 30 runs per rule; the PPO group repeatedly uses the seed-42 checkpoint.

| Resource metric | Baselines (90) | PPO (90) |
|---|---:|---:|
| Initial RSS (MiB) | 515.301 | 515.352 |
| Final RSS (MiB) | 520.039 | 675.473 |
| Total RSS growth (MiB) | 4.738 | 160.121 |
| First-run RSS growth (MiB) | 0.406 | 156.309 |
| Growth across remaining 89 runs (MiB) | 4.332 | 3.813 |
| RSS growth across runs 60–90 (KiB) | 100 | 96 |
| Final threads / descriptors | 8 / 7 | 11 / 7 |
| Final active sessions / archive records | 0 / 60 | 0 / 60 |

The larger PPO cold-start footprint reflects model/runtime initialization and the first live workload, not checkpoint weights alone. After the archive reaches capacity, observed growth is small under both tested workloads. The wider resource campaign contains 198 completed simulations (102 baseline and 96 PPO), 23 distinct figures and 56 analysis files.

Model-registry stress experiments recorded 316 real model loads, 910 cache hits and 316 released model objects; every experiment ended with an empty model cache. One repeated lifecycle run had incomplete post-idle collection, but its 150 loads/releases were verified and a corrected repeat was completed. In the complete 30-cycle lifecycle experiment, warm RSS growth was 0.711 MiB, the last-ten-cycle RSS range was 0.0625 MiB, and post-idle RSS was stable. Cached-object release does not imply immediate return of allocator memory to the OS; these finite workloads do not prove absence of all memory leaks.

## 9. Quick start

### 9.1. Requirements

The verified development environment used Ubuntu 26.04.1, Python 3.11.9, Unity 6000.3.27f2, PyTorch 2.14.1+cu126, Gymnasium 1.4.0, Stable-Baselines3/SB3-Contrib 2.9.2, NumPy 2.4.6, Pandas 3.1.2, SciPy 1.17.1 and Matplotlib 3.11.2. The tested machine has an Intel Core i7-7700HQ, approximately 16 GB RAM and an NVIDIA GTX 1050 Ti (compute capability 6.1).

The official PPO inference and the live/resource experiments use CPU. A compatible CUDA build was tested separately; CUDA is not required for the accepted CPU-inference demo. A fresh-machine exact dependency lock has not been independently verified.

| Layer | Main technologies |
|---|---|
| Simulation | Python, SimPy |
| Reinforcement learning | Gymnasium, Stable-Baselines3, SB3-Contrib, PyTorch |
| Experimental analysis | NumPy, Pandas, SciPy, Matplotlib, TensorBoard |
| Live backend | FastAPI, Uvicorn, Pydantic, WebSocket |
| Visualization | Unity 6.3 LTS, C#, browser HTML/CSS/JavaScript |
| Quality assurance | Pytest, Ruff, Git, SHA-256 |

### 9.2. Install and restore checkpoints

For a new source checkout:

```bash
git clone https://github.com/alhidjazi/FactorySchedulingAI.git
cd FactorySchedulingAI

python3.11 -m venv .venv
source .venv/bin/activate

python -m pip install -r requirements.txt
python -m pip install -r requirements-bridge.txt
python -m pip check
```

For the original validation machine, prefer the existing `.venv-cuda-test` environment rather than reinstalling over it. Requirements describe installation inputs, not a guaranteed exact CUDA-compatible lock.

The repository does not contain the trained model binaries or all experiment outputs. Obtain the separately preserved academic evidence archive, validate its SHA-256 (Section 10), and extract it into the repository root:

```bash
tar -xzf /path/to/academic_evidence_20261219.tar.gz -C .
```

Expected checkpoints: `models/protocol_seed42_50k/best_model.zip`, `models/protocol_seed43_50k/best_model.zip` and `models/protocol_seed44_50k/best_model.zip`, with their protocol and training/validation logs. Use trusted checkpoint files only.

### 9.3. Start the backend

From the source directory with the selected virtual environment active:

```bash
python -m uvicorn bridge.server:app --host 127.0.0.1 --port 8000
```

In another terminal:

```bash
curl -fsS http://127.0.0.1:8000/health | python -m json.tool
curl -fsS http://127.0.0.1:8000/api/v1/capabilities | python -m json.tool
```

Keep the backend running while using Unity. Use the service on loopback; authentication and internet-facing deployment hardening are outside the validated scope.

### 9.4. Run the factory application

The separately delivered Linux player does not require Unity Editor for playback. From the extracted delivery package:

```bash
cd LinuxPlayer
./FactorySchedulingAI.x86_64 \
    -screen-fullscreen 0 -screen-width 1440 -screen-height 900
```

Alternatively, open `unity-client/` in Unity 6000.3.27f2, open `Assets/Scenes/FactoryLive.unity` and enter Play Mode.

Connect to the WebSocket endpoint, select seed 42 and 10×3, then configure and start:

| Demo | Configuration | Expected makespan / tardiness |
|---|---|---|
| Classical scheduling | SPT, all disturbances off | 76.25 / 121.63 |
| RL + dynamic manufacturing | PPO, seed-42 50k model, all three disturbances on | 107.2840 / 341.3467 |

Inspect the live timeline, AI inspection panel and final KPIs. Disconnect and close the player; stop the backend with Ctrl+C when finished. The browser dashboard is available independently at `/dashboard`.

## 10. Reproducibility and artifacts

### 10.1. Reproduce the academic pipeline

Use the original frozen checkpoints, a clean Git working tree and the validated Python environment. Each stage writes into a new directory; do not overwrite official results or use test scores to reselect models.

```bash
RUN_ROOT="results/c10_reproducibility/replay_$(date -u +%Y%m%dT%H%M%SZ)"

git check-ignore "$RUN_ROOT/comparative/manifest.json" && \
python -m experiments.academic_comparison.execution \
    --official --output-dir "$RUN_ROOT/comparative" && \
python -m experiments.academic_comparison.scalability \
    --full --output-dir "$RUN_ROOT/scalability" && \
python -m experiments.academic_comparison.statistical_analysis \
    --input-dir "$RUN_ROOT/comparative" \
    --output-dir "$RUN_ROOT/statistical" && \
python -m experiments.academic_comparison.visualization \
    --official-dir "$RUN_ROOT/comparative" \
    --statistical-dir "$RUN_ROOT/statistical" \
    --scalability-dir "$RUN_ROOT/scalability" \
    --output-dir "$RUN_ROOT/visualization"
```

| Stage | Original source commit | Canonical local output |
|---|---|---|
| Official comparison | [2c73e3c](https://github.com/alhidjazi/FactorySchedulingAI/commit/2c73e3cb2aeeeebd7e53803751c80b8fe7daac67) | `results/c10_comparative/official_20261219T133333Z/` |
| Baseline scalability | [355e079](https://github.com/alhidjazi/FactorySchedulingAI/commit/355e079d187584c04519c740333243a4de5bc4fd) | `results/c10_scalability/full_20261219T140709Z/` |
| Statistical analysis | [b27c39e](https://github.com/alhidjazi/FactorySchedulingAI/commit/b27c39eef83fa49caad5fa56402be956b15f262e) | `results/c10_statistical/official_20261219T142816Z/` |
| Academic figures | [285e150](https://github.com/alhidjazi/FactorySchedulingAI/commit/285e150a2c21af4768e0fff5adcb8593adc62865) | `results/c10_visualization/official_20261219T144255Z/` |
| Pipeline replay (same environment) | [285e150](https://github.com/alhidjazi/FactorySchedulingAI/commit/285e150a2c21af4768e0fff5adcb8593adc62865) | `results/c10_reproducibility/replay_20261219T150333Z/` |

All six statistical CSVs, 180 raw comparison records, 120 aggregated records, 30 PPO variability records and 270 deterministic scalability records matched the replay at rtol 1e-10 and atol 1e-11. Runtime, memory, wall-clock timestamps, process identifiers and complete artifact hashes are not expected to repeat identically. The replay confirms same-environment deterministic outputs rather than independent external replication.

### 10.2. Publication figures

Ten figures are exported as 300-DPI PNG and vector PDF (20 graphics):

| Theme | Figure stems |
|---|---|
| Scheduling costs and rankings | `performance_distributions`, `mean_ranks` |
| Paired inference | `pairwise_bootstrap_ci`, `pairwise_rank_biserial`, `ppo_win_tie_loss` |
| Policy variability | `ppo_model_distributions`, `ppo_within_scenario_variability` |
| Computational scalability | `baseline_runtime_scalability`, `baseline_memory_scalability` |
| Machine utilization | `utilization_distributions` |

The plotter validates existing input artifacts and does not retrain or rerun simulations. Figures are stored in the academic archive, not embedded as broken links to Git-ignored results.

### 10.3. Academic evidence archive

File: `academic_evidence_20261219.tar.gz`

- Contains the official comparison, scalability, statistics, 20 graphics, complete replay, three selected checkpoint binaries, training/validation logs and protocol manifests.
- Recorded SHA-256: `6962633ef64c74c2253a59336262616df8cfeac9a455ad64be5092d7c6a9f9bf`.

Frozen checkpoint fingerprints:

```text
42  7e858fb68d1f5a4b12b00c6785d33c3638606c532c934ef1a6927ead150dd239
43  06c5941e0bb726a77371ece74feb344c51c8fb2468133faf578f1a263d7fe334
44  111ff32528ab63bbef3e339536f3a1a63bc166127ebff75afddb268cd043a288
```

Each fingerprint identifies the corresponding `best_model.zip`. The experiment manifests record input hashes, output checksums, source commit and protocol metadata. Verify the archive and checkpoint hashes before restoring or using the artifacts.

## 11. Software quality and delivery

### 11.1. Final Unity release and acceptance

Final accepted build: Linux x86-64, Unity 6000.3.27f2, product **Factory Scheduling AI**, main scene **FactoryLive**. The Standard material is an explicit resource asset so that the standalone player retains the supported shader; the corrected geometry was visually confirmed on the tested machine. The final player log contains `Live factory surface shader: Standard`.

| Acceptance gate | Verified result |
|---|---|
| Python regression at tested build commit | **1,359 passed; 21 subtests passed in 73.32 seconds** |
| Ruff / pip check / Git diff check | All passed |
| Unity batch compilation and Console | Exit 0; no reported C# compiler errors/warnings |
| Live connection and scheduler references | 4/4 reported |
| Dynamic manufacturing | 16/16 reported (four algorithms × four disturbance configurations) |
| Editor lifecycle and speed | 12/12 reported |
| KPI, Gantt and AI inspection | Reported visual and trace acceptance |
| Initial standalone reference cases | 8/8 scripted checks |
| Initial standalone lifecycle and determinism | 15/15 scripted checks |
| Standalone reconnect and shutdown | 17/17 scripted checks |
| **Graphics-corrected final player** | **2/2 scripted smoke cases** |
| Final shutdown | 0 connected sessions; backend healthy; 47 archived run records |
| Player and delivery package SHA-256 | Passed |

The earlier 8/8, 15/15 and 17/17 checks describe the prior standalone build. The final material correction has separate 2/2 smoke evidence and a full Python regression. Test counts are inventories, not a code-coverage percentage, and manual acceptance is not pooled with automated Python test totals. The optional replay scene was not separately retested in the corrected player.

| Final player smoke case | Makespan | Total tardiness | Decisions |
|---|---:|---:|---:|
| SPT Standard | 76.25 | 121.63 | 32 |
| PPO Combined | 107.28400670055588 | 341.3466605963928 | 32 |

### 11.2. Run quality checks

```bash
ruff check .
python -m pip check
python -m pytest -q
git diff --check
```

The definitive results and runtime logs are included in the verified local delivery package. The previously published exhaustive [development and acceptance history](https://github.com/alhidjazi/FactorySchedulingAI/blob/fec2e2dd7d4bc9d72b18f106e3c4dda600d62780/README.md) preserves detailed historical checkpoints, resource studies, Unity test evidence and earlier experiments.

### 11.3. Rebuild the Linux player (optional)

Close the Unity Editor first. From the repository root, with the tested editor installed:

```bash
UNITY_EDITOR="$HOME/Unity/Hub/Editor/6000.3.27f2/Editor/Unity"
BUILD_DIR="$HOME/FactorySchedulingAI-delivery/LinuxRebuild_$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$BUILD_DIR"

"$UNITY_EDITOR" -batchmode -nographics -quit \
    -projectPath "$PWD/unity-client" \
    -executeMethod FactoryLiveSceneBuilder.BuildLinuxBatch \
    -live-build-path "$BUILD_DIR/FactorySchedulingAI.x86_64" \
    -logFile "$BUILD_DIR/build.log"
```

A new build should be checked for exit status, required executable/data/shared-library artifacts, library dependencies and the expected material log, then visually and functionally smoke-tested before replacing the accepted player.

### 11.4. Verified delivery snapshot

The final original delivery archive was created and verified on December 19, 2026, before this documentation reorganization.

| Property | Recorded value |
|---|---|
| Tested build source | [af9ff65](https://github.com/alhidjazi/FactorySchedulingAI/commit/af9ff652abd3330a2452520521892d1e21a7c207) |
| Original packaged source/documentation snapshot | [fec2e2d](https://github.com/alhidjazi/FactorySchedulingAI/commit/fec2e2dd7d4bc9d72b18f106e3c4dda600d62780) |
| Local archive | `FactorySchedulingAI_Final_Delivery_20261219T190652Z.tar.gz` |
| Archive size / extracted size | Approximately 34 MiB / 90 MiB |
| Original package member and archive checksums | PASS |
| Original publication | Main branch pushed and synchronized at `fec2e2d` |

Package layout:

```text
FactorySchedulingAI_Final_Delivery_.../
├── Source/                          # Git-exported source snapshot
├── LinuxPlayer/                     # Accepted executable and runtime assets
├── Evidence/                        # Acceptance evidence and environment inventory
├── academic_evidence_20261219.tar.gz # Official experiments and frozen models
├── README.md
├── START_HERE.md
├── SHA256SUMS
├── build_source_commit.txt
└── source_snapshot_commit.txt
```

The archive has companion `.sha256` and `.inventory.txt` files. The original verified archive remains an immutable snapshot; README-only changes may be packaged separately without changing the tested binary. The Git-exported `Source/` directory contains no Git history: provenance-sensitive official reruns should use a repository checkout and the recorded commits.

From the original archive's containing directory, check:

```bash
sha256sum -c FactorySchedulingAI_Final_Delivery_20261219T190652Z.tar.gz.sha256
```

After extracting into a new directory, verify all packaged files from the package root:

```bash
sha256sum -c --quiet SHA256SUMS
```

The code repository and local archive are distinct. Local model files, result datasets and runtime evidence are not published merely by pushing Git commits; request them from the author for reproduction. Review evidence logs for private paths or credentials before external distribution.

## 12. Limitations and future work

| Topic | Remaining research or validation |
|---|---|
| Learned policy effectiveness | Improve optimization on training/validation data; use a new held-out evaluation for prospective confirmation, without test-driven checkpoint selection. |
| Reward design (RQ2) | Compare explicit tardiness, setup and utilization reward terms with controlled ablations. |
| Robustness and generalization | Matched multi-seed experiments across unseen disruptions, job mixes, three workload levels and due-date tightness levels. |
| Larger factories | Train compatible policies or redesign variable-size observations/actions; 50 jobs with at least 5 machines and 100+ high-load conditions are not established for matched PPO. |
| Runtime portability | Reproduce a clean install, validate other hardware/platforms and create a dependency lock. |
| Live system | Extend matched 1×/2×/4× determinism and continuous telemetry acceptance; assess longer/concurrent workloads, durable monitoring and deployment security. |

The present release is a functioning, locally accepted research prototype. It is not evidence of an industrially deployed scheduler, an optimal solution, universal PPO inferiority, or fulfillment of every possible research requirement.

## 13. Conclusion

FactorySchedulingAI establishes an end-to-end environment for studying and demonstrating dynamic production scheduling. The results show that classical SPT remains a strong baseline for the evaluated nominal factory generator, despite successful RL training, valid masked decisions and live system integration. This negative result motivates further reward-design and robustness research while preserving a concrete, reproducible reference for future policy improvements.

The software, original academic evidence and verified standalone release are complete for their documented local scopes. Future research should extend those scopes rather than reinterpret passing engineering checks as proof of learning superiority.

## 14. Citation and attribution

If referencing the software or its experiments, cite the author, repository, year and exact source snapshot used. Cite the appropriate experiment manifests for numerical results.

> Ousman, Moussa Mahamat (2026). *FactorySchedulingAI: AI-Based Dynamic Factory Production Scheduling Using Reinforcement Learning* [Research software]. GitHub. https://github.com/alhidjazi/FactorySchedulingAI

This is a suggested software citation, not a claim of peer-reviewed publication. For dependency use and redistribution, observe the applicable third-party and repository license terms.
