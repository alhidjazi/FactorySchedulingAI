# FactorySchedulingAI

### AI-Based Dynamic Factory Production Scheduling Using Reinforcement Learning

A reproducible simulation-based investigation of **Maskable Proximal Policy Optimization (MaskablePPO)** and classical dispatching rules, integrated with an interactive Unity factory environment.

![Python](https://img.shields.io/badge/Python-3.11-3776AB)
![Unity](https://img.shields.io/badge/Unity-6.3_LTS-222222)
![Tests](https://img.shields.io/badge/Regression-2566_passed-brightgreen)
![Unity acceptance](https://img.shields.io/badge/R07_Editor-15%2F15_reported-brightgreen)
![Code quality](https://img.shields.io/badge/Ruff-passed-brightgreen)
![Historical release](https://img.shields.io/badge/Dec_19_Linux_player-verified-blue)

**Author:** Ousman Moussa Mahamat

**Repository:** [alhidjazi/FactorySchedulingAI](https://github.com/alhidjazi/FactorySchedulingAI)

**Status:** Research evaluation and R07 local Editor acceptance · December 20, 2026

**Delivery distinction:** The December 19 Linux standalone archive is a verified historical release. R07 extends the source and Editor demo; a new standalone build and final source publication have not been confirmed.

[Research scope](#1-research-scope) · [Methodology](#2-methodology) · [Architecture](#3-system-architecture) · [Results](#5-experimental-results) · [Quick start](#9-quick-start) · [Reproducibility](#10-reproducibility-and-artifacts) · [Release validation](#11-software-quality-and-delivery) · [Limitations](#12-limitations-and-future-work)

## Abstract

Dynamic manufacturing systems require scheduling decisions in the presence of job arrivals, resource constraints and operational disturbances. This project develops a discrete-event job-shop simulator, classical scheduling baselines and an action-masked reinforcement learning environment to study the effectiveness of learned dispatching policies. Python provides the authoritative simulation and scheduling logic; a Unity-based factory interface and a browser dashboard provide interactive control, visualization and inspection.

The primary experiment compares FIFO, SPT, EDD and three validation-selected MaskablePPO policies across **30 identical held-out nominal factory scenarios** (10 jobs, 3 machines). The experimental dataset includes 180 raw runs, which are aggregated into 120 scenario-level algorithm records for paired statistical analysis. SPT achieves the lowest mean total tardiness (103.196), makespan (67.297) and mean flow time (32.317). The fixed-policy PPO mean is higher on these three costs; the paired differences against SPT are statistically significant under the specified multiple-comparison procedure. A separate 270-run experiment characterizes classical scheduling scalability, while dynamic-scenario, resource-lifecycle and standalone-player tests assess software behavior.

The subsequent research program comprises 1,620 RQ1 dynamic robustness evaluations, 450 RQ2 reward-ablation evaluations and 3,240 R06 scaled factorial evaluations (5,310 additional official runs). These campaigns use matched scenarios and frozen policies, with independent training/validation/test partitions. Twenty-five academic figures (50 PNG/PDF files) document the original and expanded program. SPT remains a strong reference; the evidence does not establish a performance advantage for the trained PPO policies or an optimal reward design.

R07 adds four interactive difficulty levels (10×3, 25×3, 50×5 and 100×5), six registered scale-specific checkpoints and scale-aware configuration. The recorded Python regression passed 2,566 tests and 21 subtests; subsequent source checks and test collection passed, but that full regression predates the last model-registration and Unity changes. The user reported all 15 final Unity Editor acceptance items passing, including an Expert 100×5 four-algorithm comparison. The earlier Linux release passed 1,359 tests, 21 subtests and both corrected-player smoke tests; it is not an acceptance test of the R07 player.

**Keywords:** dynamic job-shop scheduling, reinforcement learning, MaskablePPO, dispatching rules, discrete-event simulation, action masking, statistical evaluation, digital twin prototype.

## 1. Research scope

### 1.1. Research questions

| Research question | Current evidence |
|---|---|
| **RQ1.** Does an RL dispatch policy reduce total tardiness and makespan relative to FIFO, EDD and SPT under dynamic job arrivals and disruption? | Official matched robustness evaluation completed: 1,620 runs, nine conditions, 30 held-out seeds, three baseline rules and three frozen PPO policies. The nominal comparison favors SPT; the expanded evidence characterizes robustness, not universal superiority. |
| **RQ2.** How does each tardiness, setup and utilization reward component affect the learned policy's behavior? | Official controlled ablation completed: 450 runs, four reward variants, three model seeds per variant, three baseline rules and 30 held-out scenarios. The reported paired intervals do not establish a reward-component advantage or equivalence. |
| **Scaled extension (R06).** How do fixed policies and classical rules behave across larger factories, workload and due-date conditions? | Official 3,240-run factorial evaluation completed at 50×5 and 100×5. R07 separately demonstrates compatible models in Unity. |

### 1.2. Contributions

- A seed-controlled discrete-event simulator supporting job arrivals, operation precedence, machine eligibility, breakdown/repair, processing uncertainty and sequence-dependent setup.
- A shared simulation framework for FIFO, SPT, EDD and MaskablePPO, with feasibility enforced through action masking.
- A frozen multi-model evaluation protocol with disjoint training, validation and test seed pools, artifact integrity checks and paired inference.
- A computational scalability study for classical dispatching across three factory sizes; independent live-server resource and model-cache stress tests.
- An interactive Python–Unity factory prototype with live controls, Gantt timelines, KPI comparisons, scheduling-agent inspection and a read-only browser dashboard.
- A verified historical release package containing source, a Linux player, academic artifacts and acceptance evidence.
- Matched RQ1 robustness, controlled RQ2 reward ablation and R06 factorial evaluation; six additional scale-specific PPO checkpoints for live demonstration.
- Scale-aware validation, baseline and masked-RL integration tests, four difficulty levels and reported 15/15 final Editor acceptance.

### 1.3. Scope of evidence

The nominal scientific comparison, classical scalability experiment, RQ1 robustness, RQ2 ablation, R06 factorial study and engineering integration tests answer different questions. Their sample counts must not be pooled for inference. The Unity application is an interactive digital-twin **prototype of the simulated factory**, not a system connected to physical industrial equipment.

## 2. Methodology

### 2.1. Manufacturing model

The system represents jobs as ordered operations with processing requirements and release times. Each job may proceed only when its next operation is ready and a compatible machine is available. The discrete-event engine advances simulation time, processes machine events, schedules operations and records completion times.

| Feature | Nominal experiment | Additional supported scenario behavior |
|---|---|---|
| Jobs / machines | 10 / 3 | Historical classical evaluation: 25 / 3 and 50 / 3; R06 matched evaluation: 50 / 5 and 100 / 5; R07 live scales: 10 / 3, 25 / 3, 50 / 5, 100 / 5 |
| Operations per job | 2–4 | Configurable scenario generator |
| Nominal processing time | 3–12 simulated units | Processing-time uncertainty |
| Maximum release time | 20 | Dynamic arrivals |
| Due-date factor | 1.5 | Configurable tightness |
| Machine breakdown | None | Breakdown and repair injection |
| Sequence-dependent setup | Disabled | Family-dependent setup times |

The original nominal PPO comparison (C10) uses no breakdown, uncertainty or setup. RQ1, RQ2 and R06 are separate official dynamic research campaigns, not additions to the C10 inferential dataset. Integration tests and Unity acceptance are separate engineering evidence.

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

Here, $\Delta t$ is elapsed simulation time, $\mathcal{C}_t$ contains jobs newly completed during the transition, $C_j$ and $d_j$ denote completion time and due date, and $s$ is the environment's time scale. Mean flow time is evaluated as a KPI, not directly optimized by this reward. Setup and utilization are not explicit terms in this original/live environment reward. RQ2 introduces controlled research reward variants, as described below.

The action mask prevents masked assignments from being chosen by MaskablePPO without establishing optimality. Checkpoints have fixed observation and action spaces. The original selected checkpoints use 10×3 dimensions; 25×3 and 50×3 have dimensions 244/75 and 469/150, respectively. R06 introduces 50×5 and 100×5 checkpoints (581/250 and 1,131/500). A checkpoint cannot be reused at a different scale merely by changing the job or machine count.

For RQ2 and R06 the research reward augments elapsed-time and tardiness costs with explicit setup and productive-utilization terms. Let $H$ be the nominal job horizon (maximum operations × maximum nominal processing time), $n$ the job count and $m$ the machine count. The full research reward penalizes elapsed time normalized by the environment time scale, newly completed tardiness normalized by $nH$, terminal total setup time normalized by $mH$, and terminal $1-U/100$, where $U$ is overall productive utilization in percent. The three ablations remove one explicit component at a time (tardiness, setup or utilization). The live environment's displayed reward retains the original formulation; it must not be interpreted as an exact reproduction of the research training reward.

### 2.4. Performance metrics

For $n$ jobs with release time $a_j$, completion time $C_j$ and due date $d_j$:

| Metric | Definition | Interpretation |
|---|---|---|
| Makespan | $\max_j C_j$ | Total simulated completion horizon; lower is better |
| Mean flow time | $\frac{1}{n}\sum_j(C_j-a_j)$ | Mean time spent in the production system; lower is better |
| Total tardiness | $\sum_j\max(0,C_j-d_j)$ | Aggregate delivery delay; primary cost |
| Mean tardiness | Total tardiness divided by $n$ | Delay per job; lower is better |
| Machine utilization | Recorded operating utilization over the simulation horizon | Descriptive resource-use metric |

Overall utilization aggregates machine-level values. Research capacity accounting separates productive busy time, setup, downtime and idle time; downtime is clipped to the completion horizon and idle time excludes setup and outages. Higher utilization does not necessarily imply lower scheduling costs. Simulation time, measured wall-clock runtime and process memory are reported separately.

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

### Interactive Architecture Diagram

Explore the FactorySchedulingAI repository through an interactive
architecture diagram powered by GitDiagram.

The diagram provides an additional repository-level view of the
system components, module relationships, and source code organization.

[![Architecture diagram](https://gitdiagram.com/diagram-badge.svg)](https://gitdiagram.com/alhidjazi/factoryschedulingai?utm_source=readme&utm_medium=badge)

[Explore the interactive architecture diagram](https://gitdiagram.com/alhidjazi/factoryschedulingai)

### Repository structure

```text
FactorySchedulingAI/
├── factory_sim/             # Domain models, simulator and performance metrics
├── baselines/               # FIFO, SPT, EDD and scheduling runner
├── rl_env/                  # Gymnasium interface and action masking
├── agents/                  # MaskablePPO training and evaluation
├── bridge/                  # Protocol, adapters, controller, model registry
│   ├── scale_compatibility.py # Scale-specific observation/action contract
│   └── dashboard/           # Browser analytics and export
├── experiments/
│   ├── scenarios.py         # Seed-controlled factory generation
│   ├── seed_splits.py       # Experimental seed protocol
│   ├── academic_comparison/  # Frozen models, execution, aggregation,
│   │                       # statistics, scalability and visualization
│   └── resource_benchmarks/  # Process-level resource measurements
├── scripts/                 # Supporting experiments and replay utilities
│   └── register_scaled_models.py # Register the six frozen R06 checkpoints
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

### 4.4. Expanded research design and frozen partitions

| Campaign | Design | Held-out seeds | Raw completed runs | Scenario-level method records |
|---|---|---|---:|---:|
| C10 nominal | 30 × (3 rules + 3 PPO policies) | 30000–30029 | 180 | 120 |
| RQ1 robustness | 9 conditions × 30 × (3 rules + 3 PPO policies) | 80000–80029 | 1,620 | 1,080 |
| RQ2 ablation | 30 × (3 rules + 4 reward variants × 3 model seeds) | 93000–93029 | 450 | 210 |
| R06 scale × workload × due date | 2 × 3 × 3 × 30 × (3 rules + 3 PPO policies) | See split table | 3,240 | 2,160 |

RQ1 includes control, individual and combined disruptions, and an unseen-job-mix condition. Scenario-level aggregation uses equal weighting across fixed model seeds. RQ2 uses independently trained fixed policies for each reward variant; no policy is adapted on test data. The protocols, exact condition flags, seed assignments and configuration details are recorded in the original experiment manifests.

| R06 factory size | Training pool | Validation pool | Test pool |
|---|---|---|---|
| 50×5 | 100000–101999 | 102000–102014 | 103000–103029 |
| 100×5 | 110000–111999 | 112000–112014 | 113000–113029 |

R06 trains on the medium-workload, nominal-due-date condition only. Test scenarios cross low/medium/high workload (release-window multipliers of 2/1/0.5) with tight/nominal/relaxed due dates (factors 1.2/1.5/2.0). Release windows at 50×5 are 120/60/30 and at 100×5 are 240/120/60. The underlying processing workload is paired across conditions. Combined stress uses 20% processing-time uncertainty, a five-unit fixed outage beginning at time 25 on a seed-assigned machine, and three setup families at scale 1. Outage assignments are balanced across held-out seeds.

The RQ2 and scaled training campaigns contain 12 and 6 policies, respectively (model seeds 42, 43, 44). Each uses 50,000 requested timesteps, 50,176 actual timesteps and a 4,096-step validation interval. The recorded 234 validation events cover 18 models × 13 evaluations. The chosen checkpoint minimizes validation tardiness, then makespan, then timestep.

| Policy group | Best timestep, seed 42 | Seed 43 | Seed 44 |
|---|---:|---:|---:|
| RQ2 full | 16,384 | 20,480 | 45,056 |
| RQ2 no tardiness | 40,960 | 36,864 | 40,960 |
| RQ2 no setup | 49,152 | 16,384 | 4,096 |
| RQ2 no utilization | 24,576 | 24,576 | 49,152 |
| R06 50×5 | 40,960 | 20,480 | 40,960 |
| R06 100×5 | 8,192 | 45,056 | 8,192 |

Scale-specific policy selection, repeated scenario seeds and separate training seeds are essential: counts refer to completed evaluations, not independent policies or independent pooled observations.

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

### 5.4. RQ1 — Dynamic robustness

The official nine-condition robustness campaign completed 1,620 evaluations. It tests fixed policies and matching baseline dispatch rules under dynamic conditions including breakdown, uncertainty, sequence-dependent setup, combined stress and unseen job mix. The scenario is the paired unit within each condition. The official aggregation contains 1,080 method records, 324 descriptive records, 54 paired comparisons and 27 worst-case records. Stress degradation and supporting resource KPIs are reported separately.

The performance distributions, paired effects and worst-case plots document the magnitude and direction of performance changes rather than treating individual policy runs as independent observations. Positive PPO-minus-baseline differences in cost metrics favor the baseline. Worst-case comparisons are descriptive. Consult the canonical CSVs and manifests (Section 10.4) for exact condition-specific estimates, unadjusted intervals and adjusted p-values.

### 5.5. RQ2 — Reward-component ablation

The official held-out ablation consists of 450 completed runs and 210 aggregated method records. Compared configurations are full reward, no tardiness, no setup and no utilization, each trained with seeds 42, 43 and 44, alongside FIFO, SPT and EDD. It produced 63 descriptive records, 12 paired ablation comparisons and 108 model-seed statistics.

The twelve displayed paired ablation intervals include zero; the reported Holm-adjusted p-values are 1. These results do not demonstrate a statistically distinguishable reward-component benefit in the evaluated design, nor do they demonstrate equivalence or irrelevance of a reward component. Training returns, validation curves and per-model seed means provide supplementary context, not extra independent hypothesis tests.

### 5.6. R06 — Matched large-scale factorial evaluation

The official factorial experiment completed all 3,240 runs at 50×5 and 100×5. There are 2,160 scenario-level records, 648 descriptive records, 108 paired comparisons, 486 model-seed statistics and 54 worst-case records. The factorial figures show SPT with the lowest mean makespan and total tardiness across the 18 evaluated size/workload/due-date cells. This is a descriptive statement about these conditions, not a claim of universal dominance or significance in every cell.

Representative medium-workload/nominal-due-date results (rounded from the published figures, simulated time units; PPO is the three-policy mean):

| Size | Scheduler | Mean makespan | Mean total tardiness |
|---|---|---:|---:|
| 50×5 | FIFO | 247 | 4,147 |
| 50×5 | SPT | **183** | **2,699** |
| 50×5 | EDD | 250 | 3,917 |
| 50×5 | PPO | 259 | 4,922 |
| 100×5 | FIFO | 485 | 17,243 |
| 100×5 | SPT | **346** | **11,060** |
| 100×5 | EDD | 487 | 16,796 |
| 100×5 | PPO | 498 | 18,948 |

Use the official CSVs for unrounded values and inference. The six scaled checkpoints are suitable for their fixed dimensions; successful scaling does not by itself demonstrate improved learning or cross-scale generalization.

### 5.7. Research inventory

The three expanded campaigns total **5,310 official evaluations** (1,620 + 450 + 3,240). Including the historical 180 nominal and 270 classical scalability evaluations gives 5,760 completed evaluations across five campaigns. These counts are an artifact inventory, not a pooled inferential dataset. Training episodes, validation episodes, smoke runs, runtime/resource studies, deterministic replays and Unity demonstrations are not included in that total.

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

### 7.2. Historical standalone reference scenarios (December 19)

Engineering acceptance uses seed 42, ten jobs and three machines. **Standard** has no disturbances. **Combined** adds an M1 breakdown at time 25 with repair duration 5, ±20% processing uncertainty, three setup families and setup scale 1. PPO uses deterministic `protocol_seed42_50k`.

| Algorithm | Standard makespan | Standard tardiness | Combined makespan | Combined tardiness |
|---|---:|---:|---:|---:|
| FIFO | 87.98 | 227.63 | 96.25 | 276.41 |
| SPT | 76.25 | 121.63 | 94.31 | 203.82 |
| EDD | 82.98 | 141.14 | 98.89 | 214.92 |
| PPO | 97.25 | 260.36 | 107.28 | 341.35 |

All eight reference cases completed ten jobs with 32 scheduling decisions, finite principal metrics, no errors or truncated traces, and matched reference makespans within 0.005 simulated units. These fixed-instance checks validate integration and repeatability, not robust-policy superiority.

A separate pause/manual-step/resume check verified that paused time and counters do not advance and that changing speed from 1× to 4× preserves the completed PPO combined reference. The server also accepted a fresh session after disconnect, completed an SPT run at 20×, and removed sessions on shutdown.

### 7.3. R07 — Four difficulty levels and live model compatibility

| Difficulty | Jobs × machines | Observation size | Actions | Demo release window | Supported schedulers |
|---|---|---:|---:|---:|---|
| Easy | 10×3 | 109 | 30 | 20 | FIFO, SPT, EDD, PPO |
| Medium | 25×3 | 244 | 75 | 30 | FIFO, SPT, EDD |
| Hard | 50×5 | 581 | 250 | 60 | FIFO, SPT, EDD, PPO |
| Expert | 100×5 | 1,131 | 500 | 120 | FIFO, SPT, EDD, PPO |

The scale contract in `bridge/scale_compatibility.py` expresses observation length as $n(6+m)+6m+1$, where $n$ is the job count and $m$ is the machine count. The action count is $nm$ and the mask uses that same length. Models with mismatched spaces must be rejected rather than resized or silently substituted. Scenario settings, registered model metadata and runtime validation support scale-aware selection. Medium has no compatible trained PPO checkpoint in the recorded registry; it remains baseline-only. Do not mistake it for the historical 50×3 scalability configuration.

R07 keeps Python authoritative, adds difficulty selection and scale-aware model choices, and adjusts the Unity job label presentation for the larger scenes. Control (also called Standard in the exports) disables disturbances; separate breakdown, uncertainty, setup and combined configurations are supported. Baseline and RL environment matrix tests exercise all four target sizes and each of five conditions; the reported large-scale RL matrix passed 172 tests and an extended RL regression passed 491.

### 7.4. Expert 100×5 — Final four-algorithm demonstration

The exported Standard and Combined comparisons use the same seed (42), factory size, and matching scenario settings within each comparison. The PPO checkpoint is the scale-specific seed-44 model; this is one fixed policy, not the three-policy academic mean. Both configurations use 2–4 operations per job, nominal processing times of 3–12 units, maximum release time 120 and due-date factor 1.5. Combined uses M1 breakdown at time 25, repair duration 5, 20% processing uncertainty and three setup families at scale 1. All eight runs are deterministic, with 301 scheduling decisions each.

**Standard / Control — seed 42**

| Scheduler | Makespan ↓ | Total tardiness ↓ | Mean flow time ↓ | Mean tardiness ↓ | Utilization (%) | Decisions | Events |
|---|---:|---:|---:|---:|---:|---:|---:|
| FIFO | 451.50 | 15,676.99 | 175.85 | 156.77 | 97.05 | 301 | 602 |
| SPT | **288.50** | **7,035.48** | **89.30** | **70.35** | 94.90 | 301 | 602 |
| EDD | 478.50 | 16,544.15 | 184.53 | 165.44 | 97.01 | 301 | 602 |
| PPO | 471.02 | 17,242.52 | 191.57 | 172.43 | 97.87 | 301 | 602 |

**Combined — seed 42**

| Scheduler | Makespan ↓ | Total tardiness ↓ | Mean flow time ↓ | Mean tardiness ↓ | Utilization (%) | Decisions | Events |
|---|---:|---:|---:|---:|---:|---:|---:|
| FIFO | 496.5764 | 17,975.7037 | 198.8594 | 179.7570 | **91.0662** | 301 | 743 |
| SPT | **354.5354** | **11,084.8168** | **129.9475** | **110.8482** | 76.8175 | 301 | 951 |
| EDD | 486.1726 | 16,689.0545 | 185.9929 | 166.8905 | 90.1754 | 301 | 759 |
| PPO | 520.3704 | 19,246.3418 | 211.5965 | 192.4634 | 88.5202 | 301 | 777 |

Compared with PPO in this Combined instance, SPT reduces makespan by about 31.87% and total tardiness by about 42.41%. FIFO has the highest productive utilization in Combined; higher utilization is not synonymous with better scheduling. The standardized exports (`factory-comparison(5).csv` for Standard and `factory-comparison(6).csv` for Combined) are single-seed engineering evidence and do not establish statistical significance. They must not replace the separate R06 held-out factorial data.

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

### 9.4. Register the six R06 models (no training)

The R06 training artifacts are separate from the historical C10 archive. Restore the original official scaled-training outputs and verify their manifests before registering the checkpoints. From the R07 source root, with the existing environment active:

```bash
python scripts/register_scaled_models.py
find models/ -name protocol.json | sort
```

The script registers the frozen research checkpoints locally. The recorded registry contained 11 protocol directories: five older directories (including smoke/early checkpoints) and the six listed here.

| Scale | Registered model ID | Expected observation / actions |
|---|---|---|
| 50×5 | `r06_50x5_seed42` | 581 / 250 |
| 50×5 | `r06_50x5_seed43` | 581 / 250 |
| 50×5 | `r06_50x5_seed44` | 581 / 250 |
| 100×5 | `r06_100x5_seed42` | 1,131 / 500 |
| 100×5 | `r06_100x5_seed43` | 1,131 / 500 |
| 100×5 | `r06_100x5_seed44` | 1,131 / 500 |

The demo defaults are `protocol_seed42_50k` for Easy, `r06_50x5_seed44` for Hard and `r06_100x5_seed44` for Expert. The scaled seed-44 selections are based on validation, not test rankings (50×5 validation mean tardiness/makespan approximately 4,655.93/255.83; 100×5 approximately 18,768.75/501.61). Model binaries are local artifacts, not included simply by cloning the source. Check the capabilities response before selecting PPO. Do not retrain or use incompatible models to fill a missing registry entry.

### 9.5. Run the factory application

The separately delivered December 19 Linux player does not require Unity Editor for playback, but it represents the historical 10×3 release, not the R07 extension. From the extracted delivery package:

```bash
cd LinuxPlayer
./FactorySchedulingAI.x86_64 \
    -screen-fullscreen 0 -screen-width 1440 -screen-height 900
```

For the current R07 demo, open `unity-client/` in Unity 6000.3.27f2, open `Assets/Scenes/FactoryLive.unity` and enter Play Mode. The R07 source and the restored compatible model artifacts are required.

Connect to the WebSocket endpoint, select seed 42 and 10×3, then configure and start:

| Demo | Configuration | Expected makespan / tardiness |
|---|---|---|
| Classical scheduling | SPT, all disturbances off | 76.25 / 121.63 |
| RL + dynamic manufacturing | PPO, seed-42 50k model, all three disturbances on | 107.2840 / 341.3467 |

For R07, additionally select Hard + PPO + Combined, then Expert + Combined with FIFO, SPT, EDD and PPO one at a time using the same seed and settings. Compare the completed runs and export CSV/JSON. Inspect the live timeline, AI inspection panel, job labels, setup and breakdown/repair states and final KPIs. Disconnect and close the player; stop the backend with Ctrl+C when finished. The browser dashboard is available independently at `/dashboard`.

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

The original C10 campaign exports ten figures as 300-DPI PNG and PDF (20 graphics):

| Theme | Figure stems |
|---|---|
| Scheduling costs and rankings | `performance_distributions`, `mean_ranks` |
| Paired inference | `pairwise_bootstrap_ci`, `pairwise_rank_biserial`, `ppo_win_tie_loss` |
| Policy variability | `ppo_model_distributions`, `ppo_within_scenario_variability` |
| Computational scalability | `baseline_runtime_scalability`, `baseline_memory_scalability` |
| Machine utilization | `utilization_distributions` |

The R06.9 visualization campaign adds 15 publication-ready figures (15 PNG, 15 PDF), bringing the academic total to **25 distinct figures / 50 graphics files**. Resource benchmark graphics are a separate inventory.

| Campaign | Figure stems |
|---|---|
| RQ1 (3) | `rq1_performance`, `rq1_paired_effects`, `rq1_worst_cases` |
| RQ2 (5) | `rq2_performance`, `rq2_ablation_effects`, `rq2_model_seed_means`, `rq2_training_returns`, `rq2_validation_curves` |
| R06 (7) | `r06_tardiness_factorial`, `r06_makespan_factorial`, `r06_paired_effects`, `r06_supporting_kpis`, `r06_worst_cases`, `r06_training_returns`, `r06_validation_curves` |

All new PNGs are 300 DPI; PDF inspection found embedded fonts, four hybrid raster/vector documents and eleven with no detected raster images. The plotter uses existing estimates and unadjusted intervals, validates input artifacts and performs no new hypothesis tests, training or simulation. Figures are stored locally in the academic archives and results directories, not embedded as broken links to Git-ignored results.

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

### 10.4. Expanded academic artifacts and reproducibility audit

| Stage | Canonical official result directory |
|---|---|
| RQ1 robustness | `results/rq1_robustness/official_20261219T205442Z/` |
| RQ2 ablation training | `results/rq2_ablation/official_20261219T210547Z/` |
| RQ2 held-out evaluation | `results/rq2_evaluation/official_20261219T213115Z/` |
| R06 scaled training | `results/r06_scaled_training/official_20261219T214008Z/` |
| R06 scaled evaluation | `results/r06_scaled_evaluation/official_20261219T221613Z/` |
| R06.9 visualization | `results/r06_visualization/official_20261219T223850Z/` |

The official visualization source commit is `2cce2f249d264d080472582983d1f0a6380d87e7`. Its manifest records a clean working tree, Matplotlib 3.11.2, 300 DPI, three evaluation sources, two training sources and the inference limitation. Its completed summary indexes 32 artifacts (30 graphics plus manifest and figure index); the summary itself makes 33 files in the directory. The figure index contains 15 names, captions and format paths.

Same-environment regeneration into a separate directory confirmed:
- 15/15 PNG byte-level matches.
- 0/15 PDF binary SHA-256 matches, but 15/15 extracted-text and 15/15 first-page 300-DPI rendered-pixel matches. Binary identity is therefore not claimed.
- Figure index and captions identical; source commit, source directories, training sources, DPI, inference and summary counts matched; run creation timestamps differ.
- Regenerated 32/32 indexed artifact hashes and original 32/32 hashes and sizes matched their respective summaries. Original evidence remained unchanged.

If visualization regeneration is desired later, use the frozen source artifacts and a **new** output directory (no model training or evaluation):

```bash
python -m experiments.academic_comparison.research_visualization \
    --rq1-dir results/rq1_robustness/official_20261219T205442Z \
    --rq2-dir results/rq2_evaluation/official_20261219T213115Z \
    --r06-dir results/r06_scaled_evaluation/official_20261219T221613Z \
    --rq2-training-dir results/rq2_ablation/official_20261219T210547Z \
    --r06-training-dir results/r06_scaled_training/official_20261219T214008Z \
    --output-dir "results/r06_visualization/replay_$(date -u +%Y%m%dT%H%M%SZ)"
```

The audit independently checked 18 training protocols, 234 validation events, 1,035 descriptive mean/SD records and 174 paired mean effects. Across the inspected visualization/evaluation/training indexes, 148 artifact hash checks passed. This audit did not independently reconstruct every raw-to-scenario aggregation, confidence interval or Holm-adjusted p-value. It is a bounded integrity and reproducibility check, not independent retraining or external replication.

### 10.5. R06.9 preservation and backup

The local backup is `~/FactorySchedulingAI-backups/R06.9_20261220T094759Z/`. The final acceptance audit reported 185/185 original research artifact hashes, 32/32 visualization hashes, 12/12 backup-package checksums and a valid Git bundle recording complete history. The backup includes the research artifact archive, source archive, repository bundle, frozen requirements, environment and Git provenance, and regression/collection logs (1,451 passed at the R06.9 commit). The research branch `research/rq1-rq2-completion` was pushed and verified at exactly `2cce2f249d264d080472582983d1f0a6380d87e7`, with zero upstream divergence and a clean tree at that audit.

```bash
BACKUP="$HOME/FactorySchedulingAI-backups/R06.9_20261220T094759Z"
(cd "$BACKUP" && sha256sum -c backup.sha256)
git bundle verify "$BACKUP/repository.bundle"
# Run from the repository root to check the original recorded paths:
sha256sum -c "$BACKUP/research-artifacts.sha256"
```

The backup is local, not a confirmed off-site copy or an archive of the entire model registry. The earlier C10 evidence archive and standalone delivery remain separate historical artifacts. The PNG-only review archive `R06.9_academic_figures.zip` contains 15 PNGs and the figure index, not the 15 PDFs; the full 30 new graphics are in the official visualization directory.

## 11. Software quality and delivery

### 11.1. Historical Unity standalone release and acceptance (December 19)

Historical accepted build: Linux x86-64, Unity 6000.3.27f2, product **Factory Scheduling AI**, main scene **FactoryLive**. The Standard material is an explicit resource asset so that the standalone player retains the supported shader; the corrected geometry was visually confirmed on the tested machine. The final player log contains `Live factory surface shader: Standard`.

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

The historical build's definitive results and runtime logs are included in the verified local delivery package. The R07 regression and acceptance have a separate scope (Section 11.5). The previously published exhaustive [development and acceptance history](https://github.com/alhidjazi/FactorySchedulingAI/blob/fec2e2dd7d4bc9d72b18f106e3c4dda600d62780/README.md) preserves detailed historical checkpoints, resource studies, Unity test evidence and earlier experiments.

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

### 11.4. Verified historical delivery snapshot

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

### 11.5. R07 regression and current Editor acceptance (December 20)

| Automated quality gate | Recorded result |
|---|---|
| R06.9 regression at clean research commit | 1,451 passed (preserved backup log) |
| Large-scale scenario matrix | 200 passed |
| Scenario and robustness regression | 305 passed |
| Extended baseline integration regression | 664 passed |
| Scale compatibility | 32 passed |
| Large-scale RL environment matrix | 172 passed |
| Extended RL environment regression | 491 passed |
| Full R07 Python regression | **2,566 passed, 21 subtests passed in 213.26 s** |
| Latest Ruff, pip dependency check and Git diff check | PASS |
| Latest full test collection | 2,566 tests collected (4.81 s) |

The targeted suites overlap with the full regression; do not add their counts. The full 2,566-test execution occurred before the last checkpoint-registration and Unity source changes. Latest collection and static checks passed after those changes, but collection is not a test execution. The historical 1,359-test release result remains tied to the old tested build.

**Final Unity Editor manual acceptance (user-reported): 15/15 PASS.**

| # | Acceptance item | Result |
|---:|---|---|
| 1 | Easy 10×3 — PPO Control | PASS |
| 2 | Medium 25×3 — SPT Control | PASS |
| 3 | Hard 50×5 — PPO Combined | PASS |
| 4 | Expert 100×5 — FIFO Combined | PASS |
| 5 | Expert 100×5 — SPT Combined | PASS |
| 6 | Expert 100×5 — EDD Combined | PASS |
| 7 | Expert 100×5 — PPO Combined | PASS |
| 8 | Job ID labels visible | PASS |
| 9 | Machine breakdown and repair visible | PASS |
| 10 | Setup states visible | PASS |
| 11 | KPI results displayed | PASS |
| 12 | Four-algorithm comparison works | PASS |
| 13 | Web dashboard works | PASS |
| 14 | CSV and JSON exports work | PASS |
| 15 | Unity Console contains no errors or warnings | PASS |

The Expert CSV exports substantiate the completed four-algorithm comparisons in Section 7.4. Remaining items are manual acceptance reports, not independently scripted Editor tests. The prior standalone build's 2/2 smoke checks do not validate a new R07 standalone executable.

### 11.6. Current source and delivery handoff

| Item | Last confirmed state |
|---|---|
| Research branch | Remote synchronized at `2cce2f2` |
| R07 branch | `feature/r07-large-scale-unity` |
| R07 last observed HEAD | `2cce2f2` (research parent) |
| R07 working tree | 12 changed/untracked source and test files at last inventory, before this README update |
| Current R07 Editor demo | 15/15 manual acceptance items reported passed |
| Current R07 standalone player | New build and smoke validation not confirmed |
| Current R07 commit, push, merge, final archive | Not confirmed |

The historical source archive is not silently overwritten. For release handoff, first review the current local diff and run the full regression against the final source, then commit and push the intended files on the R07 branch. Confirm upstream synchronization before reporting publication. A current Linux player, if required, must be rebuilt and independently smoke-tested using Section 11.3. Package the intended source, trusted checkpoints and evidence in a new archive with checksums; keep older versions intact.

```bash
git branch --show-current
git status --short --branch
ruff check .
python -m pip check
python -m pytest -q
git diff --check
```

These are handoff instructions, not a claim that the remaining gates have already been executed. No retraining or new scientific evaluation is needed to document the completed campaigns.

## 12. Limitations and future work

| Topic | Remaining research or validation |
|---|---|
| Learned policy effectiveness | Improve optimization on training/validation data; use a new held-out evaluation for prospective confirmation, without test-driven checkpoint selection. |
| Reward design (RQ2) | Official four-variant ablation is complete; investigate alternative formulations and larger independent training-seed samples prospectively. Inconclusive comparisons are not evidence of equivalence. |
| Robustness and generalization | RQ1/R06 matched dynamic and factorial studies are complete for their defined conditions; additional disruption combinations, unseen factories, external replication and prospective confirmation remain open. |
| Larger factories | Fixed-scale 50×5 and 100×5 models and evaluations are complete; Medium 25×3 PPO is unavailable. Variable-size policies, transfer across sizes, factories beyond the studied scales and physical deployment are not established. |
| Runtime portability | Reproduce a clean install, validate other hardware/platforms and create a dependency lock. |
| Live system | Extended R07 matched 1×/2×/4× determinism, continuous telemetry, long/concurrent large-scale workloads, durable monitoring and deployment security are not fully validated. |
| Delivery | Repeat the full regression after final edits, verify the current branch publication, and validate a new R07 standalone build and delivery archive if required. |

The current R07 Editor demo is a functioning, locally accepted research prototype. It is not evidence of an industrially deployed scheduler, an optimal solution, universal PPO inferiority, or fulfillment of every possible research requirement.

## 13. Conclusion

FactorySchedulingAI establishes an end-to-end environment for studying and demonstrating dynamic production scheduling. The results show that classical SPT remains a strong baseline for the evaluated nominal factory generator, despite successful RL training, valid masked decisions and live system integration. The completed RQ1, RQ2 and R06 campaigns expand the evidence to dynamic robustness, controlled reward design and larger factories. SPT remains a strong reference; the ablation does not demonstrate a clear component advantage. These findings motivate further policy improvements while preserving reproducible benchmarks.

The official research campaigns, visualization artifacts and historical standalone release are complete for their documented scopes. The R07 Editor demo passed all 15 reported acceptance gates, including the Expert 100×5 comparison; a post-final-edit full regression, source publication and new standalone packaging remain separate handoff checks. Future research should extend the tested scopes rather than reinterpret passing engineering checks as proof of learning superiority.

## 14. Citation and attribution

If referencing the software or its experiments, cite the author, repository, year and exact source snapshot used. Cite the appropriate experiment manifests for numerical results.

> Ousman, Moussa Mahamat (2026). *FactorySchedulingAI: AI-Based Dynamic Factory Production Scheduling Using Reinforcement Learning* [Research software]. GitHub. https://github.com/alhidjazi/FactorySchedulingAI

This is a suggested software citation, not a claim of peer-reviewed publication. For dependency use and redistribution, observe the applicable third-party and repository license terms.
