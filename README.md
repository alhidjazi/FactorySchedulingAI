# AI-Based Dynamic Factory Production Scheduling

![Tests](https://img.shields.io/badge/tests-1359%20passed-brightgreen) ![Ruff](https://img.shields.io/badge/Ruff-passing-brightgreen) ![Held-out scenarios](https://img.shields.io/badge/held--out%20scenarios-30-blue)

**Last verified: December 19, 2026 — 1,359 passing Python tests and 21 passing subtests (73.32 seconds), Ruff and dependency checks passed, final Linux smoke tests 2/2 passed.**

**Current milestone:** Academic C10.1–C10.10 is complete for the nominal research protocol; Unity U01–U10.3 local acceptance and final graphics-corrected Linux build are verified. The production entry scene is `FactoryLive.unity`. Final validation used source commit `af9ff652abd3330a2452520521892d1e21a7c207`.

**Project status:** Working locally accepted research and interactive digital-twin prototype. Four scheduling algorithms run against Python through Unity; standard and combined scenarios, lifecycle controls, visualization, reconnect and shutdown were verified. The official 30-scenario held-out experiment shows that SPT outperforms the evaluated trained PPO policies on the principal scheduling costs. These results do not establish PPO superiority, generalization to larger factories, or industrial production readiness.

**Next:** U10.4 final documentation, release archive verification and publication of the final commits; complete remaining academic submission materials and explicitly report uncompleted research requirements.

**Documentation navigation:** [Final Unity release and acceptance](#111-final-unity-release-and-acceptance) · [Current roadmap](#10-development-roadmap) · [December 19 academic evaluation, results and reproduction](#81-c10-academic-evaluation--december-19-2026) · [Previous engineering checkpoint](#development-update--december-18-2026-final-server-and-resource-regression) · [Historical imitation results](#phase-107--held-out-test-results) · [Historical bridge hardening](#development-update--december-1718-2026) · [Historical live results](#development-update--december-15-2026).

## Research Project

**AI-Based Dynamic Factory Production Scheduling Using Reinforcement Learning: A Simulation-Based Approach with PPO and Classical Dispatching Rules**

---

## 1. Project Overview

This research project investigates reinforcement learning-based decision-making for dynamic job-shop production scheduling.

The proposed approach uses Proximal Policy Optimization (PPO) to make production scheduling decisions under dynamic manufacturing conditions.

The research evaluates reinforcement learning-based scheduling against classical dispatching rules, including FIFO, SPT, and EDD, under different production scenarios.

A discrete-event factory simulation model has been developed using SimPy to provide a controlled, reproducible environment for scheduling experiments.

The research focuses on the following manufacturing challenges:

- Dynamic job arrivals.
- Machine breakdowns and repair operations.
- Processing time uncertainty.
- Sequence-dependent setup times.
- Different production workload levels.
- Different due-date tightness configurations.
- Invalid scheduling actions and machine availability constraints.
- Robustness and generalization across different random seeds.

The project follows an experimental research methodology in which classical scheduling algorithms establish baseline performance before evaluating the reinforcement learning approach.

## 2. Research Objectives

The main objectives of this research are:

- Develop a discrete-event factory simulation environment.
- Implement classical dispatching rules as baseline scheduling methods.
- Design a Gymnasium-compatible reinforcement learning environment.
- Implement action masking to prevent invalid scheduling decisions.
- Design and validate a reward function for scheduling optimization.
- Develop a PPO-based scheduling agent using MaskablePPO.
- Evaluate scheduling performance under different manufacturing conditions.
- Compare reinforcement learning against classical scheduling approaches using quantitative performance metrics.
- Investigate the robustness and statistical significance of scheduling performance differences.
- Evaluate the generalization capability of the trained policy across unseen production scenarios.
- Verify live integration, deterministic execution, resource ownership and repeatable process-level resource use independently of scientific scheduling performance.

## 3. Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.11 | Main programming language |
| SimPy | Discrete-event simulation |
| Gymnasium | Reinforcement learning environment |
| Stable-Baselines3 | PPO implementation |
| SB3-Contrib | MaskablePPO and action masking |
| PyTorch | Deep learning framework |
| CUDA | GPU acceleration |
| NumPy | Numerical computations |
| Pandas | Experimental data analysis |
| Matplotlib | Result visualization |
| SciPy | Statistical analysis |
| TensorBoard | Training monitoring |
| Pytest | Automated testing |
| Ruff | Code quality and linting |
| FastAPI / Uvicorn | WebSocket server infrastructure |
| Pydantic | Bridge schema validation |
| websockets / httpx2 | Real network transport and FastAPI/Starlette test transport |
| Linux procfs | Process resource measurements (RSS/PSS/USS, swap, threads and descriptors) |
| Unity 6.3 LTS / C# | Live factory visualization, controls, agent inspection and offline replay |
| HTML / CSS / JavaScript | Local real-time analytics dashboard, charts and result exports |

### Current Development Environment

The GPU validation environment has been tested with:

| Component | Configuration |
|---|---|
| Operating System | Ubuntu 26.04.1 |
| Python | 3.11.9 |
| CPU | Intel Core i7-7700HQ (4 cores / 8 threads) |
| RAM | Approximately 16 GB |
| Linux kernel | 7.0.0-48-generic (resource experiments) |
| Node.js | v22.24.0 |
| GPU | NVIDIA GeForce GTX 1050 Ti |
| GPU Compute Capability | 6.1 |
| PyTorch | 2.14.1+cu126 |
| CUDA Runtime | 12.6 |
| Gymnasium | 1.4.0 |
| Stable-Baselines3 | 2.9.2 |
| SB3-Contrib | 2.9.2 |
| NumPy | 2.4.6 |
| Pandas | 3.1.2 |
| SciPy | 1.17.1 |
| Matplotlib | 3.11.2 |
| Ruff | 0.17.7 |
| Pytest | 9.2.0 |

**Hardware consideration:** The GTX 1050 Ti has Compute Capability 6.1. GPU compatibility depends on the installed PyTorch build and its supported CUDA architectures. CUDA functionality has been verified using a compatible test environment. Live bridge inference and all resource/cache benchmarks use the CPU; idle GPU observations are not GPU memory stress tests.

## 4. Project Architecture

```text
FactorySchedulingAI/
├── agents/
│   ├── train_maskable_ppo.py
│   └── evaluate_maskable_ppo.py
├── baselines/                 # FIFO, SPT, EDD and scheduling runner
├── bridge/                    # Protocol, adapters, controller, live server and monitor
│   └── dashboard/             # Browser analytics and documentation
├── scripts/                   # Robustness pilots and replay export
├── unity-client/              # Unity live and replay scenes
├── configs/
├── datasets/
├── experiments/
│   ├── scenarios.py
│   ├── benchmark.py
│   ├── results.py
│   ├── analyze_results.py
│   ├── statistical_tests.py
│   ├── plot_results.py
│   ├── compare_schedulers.py
│   ├── seed_splits.py
│   ├── academic_comparison/  # Frozen multi-model academic experiment pipeline
│   │   ├── __init__.py
│   │   ├── protocol.py
│   │   ├── benchmark_runner.py
│   │   ├── result_validation.py
│   │   ├── aggregation.py
│   │   ├── execution.py
│   │   ├── scalability.py
│   │   ├── statistical_analysis.py
│   │   └── visualization.py
│   └── resource_benchmarks/   # Linux process measurements and real network workloads
│       ├── __init__.py
│       ├── resource_monitor.py
│       ├── websocket_runner.py
│       ├── benchmark_baselines.py
│       ├── benchmark_ppo.py
│       ├── analyze_resources.py
│       ├── analyze_ppo_resources.py
│       └── compare_resources.py
├── factory_sim/               # Domain models, simulation and metrics
├── rl_env/
│   └── factory_env.py
├── tests/
│   ├── test_rl_env.py
│   ├── test_ppo_evaluation.py
│   ├── test_compare_schedulers.py
│   ├── test_bridge_server_resource_failure.py
│   ├── test_resource_monitor.py
│   ├── test_academic_protocol.py
│   ├── test_academic_benchmark_runner.py
│   ├── test_academic_result_validation.py
│   ├── test_academic_aggregation.py
│   ├── test_academic_execution.py
│   ├── test_academic_scalability.py
│   ├── test_academic_statistical_analysis.py
│   ├── test_academic_visualization.py
│   └── ...
├── logs/
├── models/
│   └── maskable_ppo/          # Local models, checkpoints and TensorBoard
├── results/
│   ├── baseline_10x3.csv
│   ├── baseline_25x3.csv
│   ├── baseline_50x3.csv
│   ├── statistical_summary.csv
│   ├── statistical_tests.csv
│   ├── friedman_tests.csv
│   ├── figures/
│   ├── resource_benchmarks/   # Local raw data, analysis reports and figures
│   ├── c10_comparative/
│   ├── c10_scalability/
│   ├── c10_statistical/
│   ├── c10_visualization/
│   ├── c10_reproducibility/
│   └── ppo_evaluation/
│       ├── ppo_smoke_test.csv
│       ├── ppo_10x3.csv
│       └── comparison/
│           ├── combined_results.csv
│           ├── performance_summary.csv
│           ├── relative_performance.csv
│           └── paired_comparison.csv
├── run_benchmarks.py
├── requirements-bridge.txt
├── requirements.txt
└── README.md
```

*Note: The architecture illustrates the main project modules. Additional files and subdirectories may exist as development progresses. Resource results and model files are local experiment artifacts, not automatically tracked in Git.*

```mermaid
flowchart LR
    U["Unity live client"] <-->|"WebSocket protocol 1.0"| W["FastAPI / Uvicorn"]
    R["Resource benchmark runner"] <-->|"Real WebSocket"| W
    W --> C["Per-session SimulationController"]
    C --> A["SchedulerAdapterFactory"]
    A --> B["BaselineAdapter / SchedulingRunner"]
    A --> P["PPOAdapter / FactoryEnv"]
    M["Application-owned CPU ModelRegistry"] --> P
    B --> S["Authoritative SimPy engine"]
    P --> S
    C --> H["LiveMonitor: bounded archive"]
    H --> D["Read-only HTTP API / dashboard"]
    H --> R
    X["Linux procfs resource monitor"] --> R
    R --> O["CSV/JSON samples and result metadata"]
    O --> V["Statistics and PNG/SVG analysis"]
```

Python owns scheduling and simulation time. Each live connection owns its controller, while the application owns shared cached models. The Linux resource monitor observes the server process externally. Unity and the browser do not run duplicate scheduling engines.

## 5. Implemented Components

### Phase 1: Development Environment and Project Setup

**Status: Completed**

- Python 3.11 development environment configured.
- Virtual environment created.
- Required project dependencies installed.
- Project directory structure established.
- Git repository initialized and configured.
- Testing and linting tools configured.

### Phase 2: Domain Models

**Status: Completed**

Implemented the core domain models:

- `Job`: Represents a production job and its operation sequence.
- `Operation`: Represents an individual production operation, including eligible machines and processing times.
- `Machine`: Represents a production machine and its operational state.
- `MachineStatus`: Defines machine states such as IDLE, BUSY, and DOWN.
- `Factory`: Manages production jobs and machines.

Implemented domain-level validation and lifecycle management:

- Processing time validation.
- Machine eligibility validation.
- Operation sequence management.
- Machine operation lifecycle.
- Machine breakdown and repair state management.
- Duplicate entity validation.

### Phase 3: Factory Simulation Engine

**Status: Completed**

Implemented a discrete-event factory simulation engine using SimPy.

Key features:

- Simulation clock and event management.
- Operation scheduling and execution.
- Sequential multi-operation job execution.
- Job release time constraints.
- Machine availability and reservation management.
- Machine breakdown and repair events.
- Interrupted operation recovery using remaining processing time.
- Event priority handling for simultaneous operation completion and machine breakdown.
- Simulation event logging.
- Validation of invalid and non-finite scheduling times.

### Phase 4: Classical Scheduling Baselines

**Status: Completed**

Implemented three classical dispatching rules:

- **FIFO (First In, First Out):** Prioritizes jobs according to their release times.
- **SPT (Shortest Processing Time):** Prioritizes operations with the shortest processing times.
- **EDD (Earliest Due Date):** Prioritizes jobs with the earliest due dates.

Implemented a scheduling runner to coordinate scheduling decisions and simulation execution.

The runner supports:

- Dispatching available operations.
- Respecting job release times.
- Managing active jobs and machines.
- Sequential operation scheduling.
- Detecting deadlocks and invalid execution states.

### Phase 5: Simulation Performance Metrics

**Status: Completed**

Implemented a separate metrics module for evaluating completed factory simulations.

Currently supported metrics:

- **Makespan:** Completion time of the last job.
- **Mean Flow Time:** Average time jobs spend in the system.
- **Total Tardiness:** Sum of job delays beyond their due dates.
- **Mean Tardiness:** Average tardiness across all jobs.
- **Machine Utilization:** Utilization percentage for each machine.
- **Overall Machine Utilization:** Aggregate machine utilization.
- **Job Completion Times:** Completion time recorded for each job.

The metrics module uses simulation event logs and machine performance counters.

### Phase 6: Benchmark Infrastructure and Baseline Evaluation

**Status: Completed — Multi-Seed Experiments Executed**

Developed a reusable benchmark infrastructure for comparing classical scheduling algorithms under identical factory scenarios.

Implemented features:

- Reusable factory production scenarios.
- Reproducible experiments using controlled random seeds.
- Execution of FIFO, SPT, and EDD on identical scenarios.
- Automated performance metric collection.
- Benchmark result export to CSV.
- Multi-scenario experimental execution.
- Statistical summary generation.
- Statistical comparison infrastructure.
- Performance visualization.

Three benchmark scenarios have been evaluated:

| Scenario | Production Jobs | Machines |
|---|---:|---:|
| Baseline 10x3 | 10 | 3 |
| Baseline 25x3 | 25 | 3 |
| Baseline 50x3 | 50 | 3 |

Each scheduler/scenario combination was evaluated using 30 random seeds.

**Experimental configuration:**

| Parameter | Value |
|---|---:|
| Scenarios | 3 |
| Scheduling Algorithms | 3 |
| Experiments per Combination | 30 |
| Total Experiments | 270 |
| Random Seeds | 30 per combination |
| Simulation Framework | SimPy |

The benchmark infrastructure produces the following experimental outputs:

- Raw benchmark results.
- Statistical summaries.
- Statistical comparison results.
- Performance visualization figures.

### Phase 7: Statistical Analysis and Visualization

**Status: Implemented — Statistical Interpretation in Progress**

Implemented an experimental analysis workflow to evaluate the performance of classical scheduling algorithms.

The analysis covers:

- Makespan comparison.
- Mean flow time comparison.
- Total tardiness comparison.
- Mean performance evaluation.
- Standard deviation analysis.
- Confidence interval calculations.
- Statistical comparison of scheduling algorithms.
- Visualization of experimental results.

Eight baseline performance figures have been generated in PNG and PDF formats: makespan, mean flow time, total tardiness, mean tardiness, overall machine utilization, and individual utilization for M1, M2 and M3. A contact sheet is also available.

The baseline statistical infrastructure includes Friedman and paired Wilcoxon tests, Holm correction and bootstrap confidence intervals. Final interpretation remains pending.

The visualization implementation calculates two-sided 95% Student's t confidence intervals using the experiment count and sample standard deviation.

The statistical analysis considers:

- Mean and standard deviation.
- Standard error.
- 95% confidence intervals.
- Statistical significance.
- Effect size.
- Paired statistical comparisons where experimental pairing is appropriate.

The purpose of this analysis is to establish whether observed performance differences are statistically significant rather than relying exclusively on differences in average values.

**Research note:** The implementation of the analysis infrastructure is complete, but the final statistical interpretation and verification of all experimental comparisons remain in progress.

### Phase 8: Gymnasium Reinforcement Learning Environment

**Status: Completed — Environment Implemented and Tested**

Developed a Gymnasium-compatible reinforcement learning environment integrated with the existing SimPy factory simulation engine.

Main implementation:

```text
rl_env/
├── __init__.py
└── factory_env.py
```

Implemented environment characteristics:

| Component | Implementation |
|---|---|
| Environment | `FactorySchedulingEnv` |
| Simulation Backend | SimPy |
| RL Interface | Gymnasium |
| Observation Space | Box |
| Observation Dimension | 109 |
| Action Space | Discrete(30) |
| Action Masking | Native `action_masks()` |
| Randomization | Seed-controlled resets |
| Episode Management | Termination and truncation |

**Observation Space**

The environment provides a 109-dimensional observation vector representing the relevant factory scheduling state.

**Action Space**

A discrete action space containing 30 possible scheduling actions is implemented.

Invalid scheduling actions are identified through dynamic action masking.

**Action Masking**

The environment implements the `action_masks()` interface required by SB3-Contrib MaskablePPO.

The masking mechanism prevents the agent from selecting invalid scheduling assignments, including actions that violate machine availability or operation eligibility constraints.

**Reward Function**

The reward design incorporates elapsed simulation time and job tardiness to encourage efficient scheduling decisions.

**Episode Management**

Implemented:

- Deterministic reset behavior with controlled seeds.
- Reproducibility across repeated experiments.
- Different initial states for different random seeds.
- Action mask validation.
- Invalid-action handling.
- Episode completion.
- Deadlock detection and truncation.
- Simulation metric collection.

**Environment Validation**

The environment was validated using Gymnasium's `check_env`.

A complete smoke test was also performed:

| Metric | Result |
|---|---:|
| Observation Dimension | 109 |
| Action Space | 30 |
| Executed Steps | 32 |
| Completed Jobs | 10/10 |
| Episode Terminated | True |
| Episode Truncated | False |
| Makespan | 86.74 |
| Mean Flow Time | 42.563 |
| Total Tardiness | 196.67 |
| Overall Machine Utilization | 89.155% |

The environment successfully completed the tested production episode without deadlock.

### Phase 9: MaskablePPO Agent and GPU Training

**Status: Training infrastructure and 10k/50k experiments completed — final policy optimization pending**

The training script supports CPU/CUDA selection, random seed initialization, checkpoint callbacks, TensorBoard logging and final model persistence. A short factory-specific training run requested 2,000 timesteps (512-step rollouts imply 2,048 steps under normal completion). The saved model was successfully loaded on CPU with observation shape `(109,)`, action space `Discrete(30)` and `MaskableActorCriticPolicy`.

| Hyperparameter | Value |
|---|---:|
| Policy | MlpPolicy |
| Learning rate | 0.0003 |
| Rollout steps | 512 |
| Batch size | 64 |
| Epochs | 10 |
| Gamma | 0.99 |
| GAE lambda | 0.95 |
| Entropy coefficient | 0.01 |
| Training seed | 42 |

Verified local artifacts: final model, 1,000-step and 2,000-step checkpoints (approximately 320 KB each), and two TensorBoard event files. CUDA 12.6 on the GTX 1050 Ti passed a real matrix multiplication test after installing analysis dependencies. CartPole GPU smoke testing was also completed previously.

The reward is `-(elapsed_time + newly_completed_job_tardiness) / time_scale`. Mean flow time is not directly optimized. Training convergence and policy superiority have not been established.

### Phase 10: Reinforcement Learning Experimental Evaluation

**Status: Nominal trained-policy 10×3 evaluation and paired statistical analysis completed (C10, December 19). Historical SPT-imitation evaluation is separate; expanded robustness and scaled-policy research remain pending.**

| Subphase | Deliverable | Status |
|---|---|---|
| 10.1 | PPO evaluation script | Completed |
| 10.2 | 11 evaluation tests | Completed |
| 10.3 | 30-seed preliminary evaluation | Completed |
| 10.3.1 | Analysis dependency configuration | Completed |
| 10.3.2 | Data validation and descriptive analysis | Completed |
| 10.4 | Comparative benchmark module | Completed |
| 10.4.1 | 23 comparison tests | Completed |
| 10.5 | Training / validation / test protocol | Implemented |
| 10.6 | Extended multi-seed PPO training and warm-start experiments | Completed for the 10k and 50k budgets |
| 10.7 | Held-out evaluation and paired statistical analysis | Historical pre-PPO SPT imitation; trained PPO comparison now completed at nominal 10×3 in academic C10 |

`agents/evaluate_maskable_ppo.py` loads a saved model, checks observation/action space compatibility, uses deterministic prediction with action masks, enforces a maximum operation count, rejects invalid actions and truncated episodes, and exports baseline-compatible metrics. Historical preliminary exports differ from the new academic comparison artifacts; see Section 8.1 for the current protocol and outputs.

`experiments/compare_schedulers.py` validates schemas, scenario consistency, paired seeds, duplicates, missing/non-finite values, tardiness and utilization consistency. It calculates descriptive statistics, relative mean improvement and paired win/tie/loss counts, and exports four CSV files. Both default and explicit CLI paths were successfully tested.

### Phase 11: Manufacturing Robustness

**Status: Manufacturing features implemented and tested; final robustness research matrix pending.**

Breakdown/repair, processing-time uncertainty and sequence-dependent setup are supported in the simulator and live integration. Final matched-model experiments across required loads, factory dimensions and unseen conditions remain open.

### Phase 12: Live Integration, Resource Validation and Visualization

**Status: Local editor and Linux player acceptance completed; final server regression completed; extended resource/concurrency research remains open.**

- FastAPI, WebSocket protocol 1.0, per-session controller, shared CPU model registry and read-only monitor implemented.
- FactoryLive editor and final Linux standalone player accepted; FactoryReplay retained as an optional scene; browser analytics demonstrated. Advanced telemetry remains a separate task.
- Real-resource failure tests, shutdown/restart, network contracts and dashboard acceptance verified.
- New repeatable baseline/PPO resource benchmark package; 198 completed resource simulations and 56 analysis artifacts.
- Cache ownership, lifecycle and refresh stress tests completed through engineering C09. The remaining engineering cache and concurrent/speed acceptance items are not closed by the separate December 19 academic C10 workstream.

## 6. Testing and Code Quality

**Latest user-confirmed: December 19, 2026 — 1,359 passed, 21 subtests passed in 73.32 seconds**, at source commit `af9ff652abd3330a2452520521892d1e21a7c207`. Ruff, dependency integrity and Git whitespace checks passed; final regression exit code was 0. Python compilation also passed at the earlier academic checkpoint. The 915-case December 18 suite expanded by 444 top-level cases for the academic pipeline. Prior bridge/resource and dashboard validation are retained as historical results; see Section 11.1 for separate Unity acceptance evidence.

| Current validation | Result |
|---|---|
| Full Python regression | 1,359 passed; 21 subtests passed |
| Bridge regression | 557 passed |
| Resource monitor | 46 passed |
| Cache/registry-focused selection | 45 passed |
| Real WebSocket smoke / real-network regression | 8/8 / 40/40 |
| Final HTTP contract / restart | 8/8 / 6/6 |

Previously reported subsets overlap with the full suite and were measured on December 18; do not sum them as additional tests. See [Section 8.1](#81-c10-academic-evaluation--december-19-2026) for the latest academic checks and the [December 18 engineering update](#development-update--december-18-2026-final-server-and-resource-regression) for the previous resource/cache evidence.

The table below is the historical December 13 checkpoint (128 tests), not the current suite. See the development update for the latest breakdown.

| Test group | Tests |
|---|---:|
| Existing suite before this session | 94 |
| PPO evaluation | 11 |
| Comparative benchmark | 23 |
| Total | 128 |

The evaluation tests use a deterministic mock masked policy; comparison tests use synthetic paired datasets. They do not establish learning performance. Ruff, compileall and git diff checks passed. Import ordering and an unused test variable were corrected.

```bash
python -m pytest -q
python -m pytest tests/test_ppo_evaluation.py -v
python -m pytest tests/test_compare_schedulers.py -v
python -m ruff check .
python -m compileall -q agents experiments tests
git diff --check
```

## 7. Preliminary Baseline Benchmark Results

**Experiment Status: Initial Single-Seed Benchmark Completed**

The first comparative benchmark was conducted using the implemented classical scheduling algorithms.

### Experimental Configuration

| Parameter | Value |
|---|---|
| Random Seed | 42 |
| Scheduling Algorithms | FIFO, SPT, EDD |
| Simulation Environment | SimPy |
| Evaluation | Identical factory scenario |
| Metrics | Makespan, Mean Flow Time, Total Tardiness, Mean Tardiness, Machine Utilization |

### Benchmark Results

| Performance Metric | FIFO | SPT | EDD |
|---|---:|---:|---:|
| Makespan | 87.98 | **76.25** | 82.98 |
| Mean Flow Time | 46.46 | **35.86** | 37.69 |
| Total Tardiness | 227.63 | **121.63** | 141.14 |
| Mean Tardiness | 22.76 | **12.16** | 14.11 |
| Overall Machine Utilization | **89.41%** | 80.00% | 83.96% |

### Initial Performance Analysis

SPT achieved the best results across three major scheduling performance dimensions in this experimental scenario:

- Makespan.
- Mean Flow Time.
- Total Tardiness.

Compared with FIFO, SPT achieved the following improvements:

| Metric | Improvement |
|---|---:|
| Makespan | 13.33% |
| Mean Flow Time | 22.82% |
| Total Tardiness | 46.57% |

These results indicate that SPT was particularly effective at reducing job completion times and delivery delays in the initial scenario.

### Machine Utilization Analysis

FIFO achieved the highest overall machine utilization (89.41%), followed by EDD (83.96%) and SPT (80.00%).

However, higher machine utilization does not necessarily indicate better overall scheduling performance.

In this experiment, SPT achieved a shorter makespan and lower flow time and tardiness despite its lower aggregate utilization.

Therefore, machine utilization should be interpreted together with other performance metrics.

### Research Interpretation and Limitations

The initial experiment provides preliminary evidence that SPT can outperform FIFO and EDD under the evaluated factory scenario.

However, these findings must not be interpreted as evidence of general algorithmic superiority.

The experiment was conducted using a single random seed (seed=42). Further experiments are required to evaluate whether the observed performance differences remain consistent under different conditions.

The subsequent multi-seed benchmark experiments expand the evaluation to three production scenarios and 30 random seeds per scheduler/scenario combination.

These experiments establish a stronger and more reproducible baseline for the subsequent evaluation of the PPO-based reinforcement learning scheduling agent.

## 8. Preliminary Multi-Seed PPO Results

> Historical exploratory single-policy comparison; the current protocol-based comparison is in Section 8.1.

The historical benchmark dataset contains 300 runs: 270 classical baseline runs across three factory sizes and 30 PPO runs on the 10x3 scenario. The paired 10x3 comparison contains 120 runs (30 per scheduler). The smoke test is not counted separately.

| Configuration | Value |
|---|---|
| Jobs / machines | 10 / 3 |
| Operations per job | 2–4 |
| Processing times | 3–12 |
| Maximum release time | 20 |
| Due-date factor | 1.5 |
| Evaluation device | CPU |
| Prediction | Deterministic, masked |
| Completed episodes | 30/30 |
| Truncated episodes / deadlocks | 0 / 0 |
| Missing values | 0 |

Evaluation seeds: `42, 123, 456, 789, 2026, 1001–1025`.

### Mean performance (30 runs per scheduler)

| Metric | FIFO | SPT | EDD | PPO |
|---|---:|---:|---:|---:|
| Makespan ↓ | 81.2220 | **66.2947** | 81.4713 | 84.4430 |
| Mean flow time ↓ | 38.5119 | **31.0361** | 36.6836 | 42.7576 |
| Total tardiness ↓ | 171.7583 | **93.7927** | 148.7050 | 209.3170 |
| Mean tardiness ↓ | 17.1758 | **9.3793** | 14.8705 | 20.9317 |
| Overall utilization (%) | 87.6576 | 85.4942 | 85.7953 | 85.9224 |
| M1 utilization (%) | 88.1268 | 85.6356 | 87.3955 | 86.6905 |
| M2 utilization (%) | 88.2174 | 85.7925 | 86.2217 | 84.4652 |
| M3 utilization (%) | 86.6285 | 85.0546 | 83.7686 | 86.6116 |

### Sample standard deviation

| Metric | FIFO | SPT | EDD | PPO |
|---|---:|---:|---:|---:|
| Makespan | 9.8116 | 9.5359 | 11.5796 | 11.6695 |
| Mean flow time | 6.9790 | 5.7504 | 6.6237 | 7.3637 |
| Total tardiness | 44.1861 | 30.4697 | 44.0498 | 47.4006 |
| Mean tardiness | 4.4186 | 3.0470 | 4.4050 | 4.7401 |
| Overall utilization (percentage points) | 4.2764 | 5.7572 | 4.6138 | 5.3363 |

### PPO relative improvement (%)

Positive values indicate lower costs for PPO; negative values indicate worse performance. The denominator is the baseline mean.

| Metric | vs FIFO | vs SPT | vs EDD |
|---|---:|---:|---:|
| Makespan | -3.97 | -27.38 | -3.65 |
| Mean flow time | -11.02 | -37.77 | -16.56 |
| Total tardiness | -21.87 | -123.17 | -40.76 |
| Mean tardiness | -21.87 | -123.17 | -40.76 |

### Paired win / tie / loss (PPO perspective)

| Metric | vs FIFO | vs SPT | vs EDD |
|---|---|---|---|
| Makespan | 10 / 0 / 20 | 0 / 0 / 30 | 13 / 1 / 16 |
| Mean flow time | 5 / 0 / 25 | 0 / 0 / 30 | 3 / 0 / 27 |
| Total tardiness | 5 / 0 / 25 | 0 / 0 / 30 | 2 / 0 / 28 |
| Mean tardiness | 5 / 0 / 25 | 0 / 0 / 30 | 2 / 0 / 28 |

SPT achieved the lowest mean costs and beat the current PPO policy on all 30 paired scenarios for each minimization metric. PPO nevertheless completed every episode. To match SPT's observed means, PPO would need reductions of approximately 21.49% in makespan, 27.41% in mean flow time and 55.19% in total tardiness relative to its own current values. These are reference targets, not predicted training outcomes.

The results are exploratory: seed 42 was used in training, other seed overlap has not been ruled out, and only one short-trained policy was evaluated. No PPO significance test or general superiority claim is made. Total and mean tardiness are redundant at fixed job count.

### Visualizations

Existing classical baseline figures (PNG previews; PDF versions are in `results/figures/`):

![Baseline makespan](results/figures/makespan_comparison.png)

![Baseline mean flow time](results/figures/mean_flow_time_comparison.png)

![Baseline total tardiness](results/figures/total_tardiness_comparison.png)

[Mean tardiness](results/figures/mean_tardiness_comparison.png) · [Overall utilization](results/figures/overall_machine_utilization_comparison.png) · [M1](results/figures/utilization_M1_comparison.png) · [M2](results/figures/utilization_M2_comparison.png) · [M3](results/figures/utilization_M3_comparison.png)

The following charts are README-native Mermaid visualizations of the verified preliminary means, not newly generated experimental PNG files.

```mermaid
xychart-beta
    title "Mean makespan — 30 seeds"
    x-axis [FIFO, SPT, EDD, PPO]
    y-axis "Simulation time" 0 --> 100
    bar [81.222, 66.2947, 81.4713, 84.443]
```

```mermaid
xychart-beta
    title "Mean flow time — 30 seeds"
    x-axis [FIFO, SPT, EDD, PPO]
    y-axis "Simulation time" 0 --> 50
    bar [38.5119, 31.0361, 36.6836, 42.7576]
```

```mermaid
xychart-beta
    title "Mean total tardiness — 30 seeds"
    x-axis [FIFO, SPT, EDD, PPO]
    y-axis "Simulation time" 0 --> 250
    bar [171.7583, 93.7927, 148.705, 209.317]
```

```mermaid
xychart-beta
    title "Historical test suite growth through preliminary comparison"
    x-axis [Baseline, Gymnasium, Training, Evaluation, Comparison]
    y-axis "Passing tests" 0 --> 140
    bar [76, 87, 94, 105, 128]
```

### Reproducing the preliminary comparison

Use the verified Python environment. The existing `requirements.txt` is not an exact lock of the CUDA-compatible environment; do not blindly reinstall it over the working GPU environment. A dependency lock and installation protocol remain planned.

```bash
python -m agents.train_maskable_ppo --total-timesteps 2000 --seed 42 --device cuda --checkpoint-freq 1000
python -m agents.evaluate_maskable_ppo \
    --model-path models/maskable_ppo/maskable_ppo_seed_42.zip \
    --seeds 42 123 456 789 2026 $(seq 1001 1025) \
    --device cpu --output results/ppo_evaluation/ppo_10x3.csv
python -m experiments.compare_schedulers
```

Training again may overwrite the existing model; use a separate output directory for new runs. Exact numerical reproduction across hardware is not guaranteed. The model and logs are local artifacts; their remote availability is not assumed.

| Comparison output | Data rows |
|---|---:|
| `combined_results.csv` | 120 |
| `performance_summary.csv` | 32 |
| `relative_performance.csv` | 12 |
| `paired_comparison.csv` | 12 |

### Phase 10.5 — Training / Validation / Test Protocol

All three splits use the same 10x3 generator settings and disjoint scenario seeds.

| Split | Inclusive scenario seeds | Role |
|---|---|---|
| Training | 10000–19999 | Sample one scenario per reset with replacement. The model seed initializes the repeatable sampling sequence. |
| Validation | 20000–20029 | Evaluate every candidate on the same 30 scenarios using deterministic masked actions. |
| Test | 30000–30029 | Evaluate the validation-selected checkpoint and FIFO, SPT and EDD on the same 30 held-out scenarios. |

Validation runs after a PPO update at the first rollout boundary at or after an interval, and after the final update. Checkpoint selection minimizes mean total tardiness, then mean makespan. An exact tie keeps the earlier checkpoint. The run directory records the configuration and selection in `protocol.json`, reset seeds in `training_episodes.jsonl`, and per-episode validation results in `validation.jsonl`.

Start each protocol run in a fresh directory.

```bash
python -m agents.train_maskable_ppo --protocol --seed 42 --device cpu \
    --total-timesteps 10000 --output-dir models/protocol_seed42_10k
```

After freezing model and hyperparameter choices using validation results, score the selected run and generate the paired comparison.

```bash
python -m agents.evaluate_maskable_ppo \
    --model-path models/protocol_seed42_10k/best_model.zip \
    --test-output-dir results/protocol_seed42_10k_test
python -m experiments.compare_schedulers \
    --baseline results/protocol_seed42_10k_test/baselines.csv \
    --ppo results/protocol_seed42_10k_test/ppo.csv \
    --output-dir results/protocol_seed42_10k_test/comparison
```

### Phase 10.7 — Held-Out Test Results

> Historical warm-start SPT-imitation evaluation, before the first PPO update. It is a distinct experiment from the trained-policy evaluation in Section 8.1.

Three MaskablePPO actors learned to imitate SPT on 15,346 masked dispatch decisions from 512 training scenarios. The held-out evaluation used their frozen imitation checkpoints from before the first PPO update, with model seeds 42, 43 and 44. The checkpoint hashes and analysis plan were recorded before opening the test split. The warm-start and step-zero evaluation code ran from a local experiment checkout based on commit `fd5042d`.

All methods used the same 30 previously reserved 10x3 instances (scenario seeds 30000–30029). All 90 learned-policy episodes completed. For each scenario, the learned-policy result is the arithmetic mean of the three fixed policies. The table reports the mean and sample standard deviation across the 30 scenarios.

| Scheduler | Total tardiness ↓ | Makespan ↓ | Mean flow time ↓ | Machine utilization |
| --- | ---: | ---: | ---: | ---: |
| FIFO | 173.87 ± 32.09 | 82.01 ± 8.94 | 39.23 ± 4.44 | 87.66% ± 3.39% |
| SPT | 103.20 ± 25.88 | 67.30 ± 7.09 | 32.32 ± 4.64 | 86.06% ± 4.18% |
| EDD | 166.48 ± 40.09 | 85.92 ± 10.43 | 38.81 ± 5.64 | 85.29% ± 3.88% |
| SPT imitation (three model seeds) | 104.21 ± 24.25 | 67.78 ± 7.03 | 32.56 ± 4.62 | 85.67% ± 4.04% |

The primary outcome was total tardiness. Differences below are the learned policy's scenario-level average minus the classical scheduler's result on the same scenario. The 95% percentile bootstrap intervals used 20,000 paired resamples of the 30 scenarios.

| Reference scheduler | Mean tardiness difference | 95% bootstrap interval | Wins / ties / losses |
| --- | ---: | ---: | ---: |
| FIFO | -69.66 | -80.54 to -59.91 | 30 / 0 / 0 |
| SPT | +1.02 | -5.29 to +7.22 | 14 / 0 / 16 |
| EDD | -62.26 | -74.28 to -50.39 | 29 / 0 / 1 |

SPT imitation reduced mean total tardiness by 40.1% against FIFO and 37.4% against EDD. Its mean tardiness was 0.99% higher than SPT, and the paired interval for that difference included zero. The intervals describe scenario-level uncertainty for the three fixed policies and the tested 10x3 generator.

## 8.1. C10 Academic Evaluation — December 19, 2026

**Status:** Nominal 10×3 academic comparison, baseline computational scalability, paired statistical analysis, visualization and same-environment reproducibility verified. C10.10 documentation was committed and pushed at `6f32e3d`; the academic evidence archive was created separately. This academic C10 workstream is distinct from the previously planned engineering cache item also called C10 (11.3.3.6.5).

### Protocol and provenance

The academic pipeline preserves the simulator, classical rules, reward function and existing trained policies. The historical single-model comparison in Section 8 uses different scenario seeds; those results must not be substituted for this protocol. The current scientific comparison follows the fixed 10×3 generator (2–4 operations/job, processing time 3–12, maximum release time 20, due-date factor 1.5; no breakdown, uncertainty or setup). It is a **retrospective analysis of already inspected test data**, not a newly blinded or preregistered confirmatory experiment.

| Scenario split | Seed range (inclusive) | Purpose |
|---|---|---|
| Train | 10000–19999 | Policy learning, sampled resets |
| Validation | 20000–20029 | Checkpoint selection; inference smoke tests |
| Test | 30000–30029 | Matched nominal comparisons |

The three model runs each requested 50,000 training timesteps and completed 50,176 because of rollout boundaries. CPU training used learning rate 0.0003, rollout length 512, batch size 64, 10 epochs, gamma 0.99, GAE lambda 0.95, entropy coefficient 0.01 and validation interval 2,048. The validation-selected checkpoints use mean total tardiness, then mean makespan, then earlier timestep as selection order; the final training checkpoint is not automatically selected.

| Model seed | Local model directory | Selected timestep | Best validation tardiness | Best validation makespan |
|---:|---|---:|---:|---:|
| 42 | `models/protocol_seed42_50k` | 4096 | 231.1620 | 89.0267 |
| 43 | `models/protocol_seed43_50k` | 22528 | 235.2213 | 87.2733 |
| 44 | `models/protocol_seed44_50k` | 16384 | 233.0057 | 86.6840 |

The exact `best_model.zip` SHA-256 fingerprints are:

```text
42  7e858fb68d1f5a4b12b00c6785d33c3638606c532c934ef1a6927ead150dd239
43  06c5941e0bb726a77371ece74feb344c51c8fb2468133faf578f1a263d7fe334
44  111ff32528ab63bbef3e339536f3a1a63bc166127ebff75afddb268cd043a288
```

Training-log resets were 1,672 / 1,672 / 1,670, with 1,524 / 1,549 / 1,537 unique training scenario seeds respectively. No logged training scenario seed was outside the designated training pool or in validation/test. Independently checked validation logs contained 75 evaluations and 2,250 completed episodes (25 evaluations × 30 scenarios × 3 models). Recomputed metric means and checkpoint selections matched the manifests. Historical scenario metadata omitted three later-added robustness fields; the protocol validator accepts the historical nominal schema and records normalized defaults without altering the originals. Real CPU inference on validation seed 20000 confirmed the checkpoint timesteps, observation space `Box(0.0, 1.0, (109,), float32)`, action space `Discrete(30)` and completed, non-truncated episodes. The audits establish integrity for the recorded logs and artifacts, not proof of absence of every possible unlogged source of leakage.

### Official nominal comparison (C10.1–C10.5)

The evaluation ran 90 classical cases (FIFO, SPT and EDD on each of 30 test seeds) and 90 PPO model cases (three frozen checkpoints on the same 30 seeds), totaling **180 raw runs**. The analysis unit is the scenario seed: for each seed, the three PPO results are averaged with equal weight. This is an estimate of mean performance across fixed policies, **not an ensemble that chooses actions jointly** and not 90 independent statistical observations. There are 120 algorithm-level records across 30 paired scenario blocks, plus 30 within-scenario model-variability records.

Reproducible artifact directory: `results/c10_comparative/official_20261219T133333Z/`. The source commit is `2c73e3cb2aeeeebd7e53803751c80b8fe7daac67`. All six artifacts in its summary passed SHA-256/size, paired-key coverage, duplicate, seed-pool and provenance checks. Pipeline wall time was 3.7015 s (not scheduling makespan).

**Mean ± sample standard deviation across 30 scenario blocks:**

| Algorithm | Total tardiness ↓ | Makespan ↓ | Mean flow time ↓ | Mean tardiness ↓ | Overall utilization (%) |
|---|---:|---:|---:|---:|---:|
| FIFO | 173.8697 ± 32.0935 | 82.0133 ± 8.9360 | 39.2318 ± 4.4372 | 17.3870 ± 3.2093 | 87.6636 ± 3.3904 |
| SPT | **103.1960 ± 25.8787** | **67.2967 ± 7.0859** | **32.3170 ± 4.6377** | **10.3196 ± 2.5879** | 86.0604 ± 4.1767 |
| EDD | 166.4760 ± 40.0924 | 85.9230 ± 10.4294 | 38.8069 ± 5.6441 | 16.6476 ± 4.0092 | 85.2879 ± 3.8801 |
| PPO (fixed three-policy mean) | 229.3203 ± 38.4695 | 86.5616 ± 8.6149 | 45.2900 ± 5.2918 | 22.9320 ± 3.8470 | 87.5915 ± 2.5362 |

Time quantities use simulated time units; utilization is measured in percent and its SD in percentage points. High utilization alone does not establish scheduling quality. SPT has the lowest mean for every cost metric. PPO's average tardiness, makespan and flow time are worse; the result is reported as a negative finding rather than tuned away using test data.

### Baseline computational scalability (C10.6)

The isolated CPU benchmark used fresh sequential Python subprocesses for 270 cases: three classical schedulers × three sizes (10×3, 25×3, 50×3) × the same 30 historical seeds (42, 123, 456, 789, 2026, 1001–1025). This historical seed pool differs from the official nominal PPO test pool. Case order is reproducibly shuffled. Each paired case has the same operation count; completed decisions equal operations. Runtime covers build, simulation and metric extraction separately, excluding subprocess startup, resource sampling, validation, IPC and serialization. Process memory is sampled before/after the measured workload and includes Python overhead. These are not WebSocket timings, PPO inference benchmarks, or algorithm-only peak-memory measurements.

Output: `results/c10_scalability/full_20261219T140709Z/`, source commit `355e079d187584c04519c740333243a4de5bc4fd`. The full run completed in 35.0926 s, with 270 records and 9 grouped summaries; 2,160 historical KPI comparisons matched.

**Mean simulation wall time ± sample SD (ms):**

| Scheduler | 10×3 | 25×3 | 50×3 | 50×3 / 10×3 |
|---|---:|---:|---:|---:|
| FIFO | 2.3688 ± 0.6698 | 7.3070 ± 1.5854 | 19.4967 ± 2.2825 | 8.2306× |
| SPT | 2.4373 ± 0.7140 | 7.2050 ± 0.7550 | 22.0862 ± 4.9126 | 9.0618× |
| EDD | 2.5936 ± 0.9943 | 7.0689 ± 1.5244 | 20.0406 ± 3.9729 | 7.7270× |

**Mean measured process RSS increase (MiB):**

| Scheduler | 10×3 | 25×3 | 50×3 |
|---|---:|---:|---:|
| FIFO | 0.0513 | 0.1065 | 0.2010 |
| SPT | 0.0507 | 0.1083 | 0.2033 |
| EDD | 0.0508 | 0.1073 | 0.2020 |

Mean operation counts are 29.6, 74.1 and 151.1 respectively. Mean process RSS after the measured workload is approximately 24.7–24.9 MiB. Growth in time and memory is observed over these three tested sizes; the samples do not establish asymptotic complexity or a universal memory bound. The 10×3 PPO checkpoints cannot be used for larger observation/action dimensions without compatible training or redesign.

### Paired statistical analysis (C10.7)

Output: `results/c10_statistical/official_20261219T142816Z/`, analysis commit `b27c39eef83fa49caad5fa56402be956b15f262e`. Six CSVs contain 97 records (32 descriptive, 3 Friedman omnibus, 12 mean ranks, 18 pairwise, 24 model-specific, 8 variability summaries). All source hashes, row coverage, and independent recomputations were verified.

- Experimental unit: 30 paired scenario blocks, conditional on three fixed validation-selected policies.
- Primary: total tardiness. Secondary: makespan. Supporting: mean flow time. Mean tardiness is a rescaling of total tardiness at fixed job count; utilization and machine-level metrics remain descriptive.
- Friedman omnibus tests use tie correction with chi-square approximation; Kendall W describes effect size. Holm adjustment covers the three omnibus tests.
- Pairwise two-sided Wilcoxon signed-rank tests use the nonzero paired differences; ties are handled consistently at 10 decimal places. Holm adjustment covers a single family of 18 comparisons, with significance gated on both adjusted omnibus and pairwise p < 0.05.
- Paired rank-biserial correlation uses A−B: positive indicates that algorithm A tends to be worse on cost metrics. Percentile 95% bootstrap CIs use 20,000 paired scenario-block resamples and RNG seed 20261219. The CIs are descriptive and not multiplicity-adjusted.

| Metric | Friedman statistic | Holm-adjusted p | Kendall W | Significant |
|---|---:|---:|---:|---|
| Total tardiness | 71.3200 | 6.6787e-15 | 0.7924 | Yes |
| Makespan | 61.4396 | 2.8949e-13 | 0.6827 | Yes |
| Mean flow time | 71.3200 | 6.6787e-15 | 0.7924 | Yes |

All three omnibus tests and 15 of 18 pairwise comparisons meet the analysis significance criterion. SPT's mean ranks are 1.0000 (tardiness and flow time) and 1.0333 (makespan).

**PPO versus SPT (positive difference = worse PPO cost):**

| Metric | Mean PPO−SPT | 95% paired bootstrap CI | Relative cost increase | Holm-adjusted p | Rank-biserial | PPO W/T/L |
|---|---:|---|---:|---:|---:|---|
| Total tardiness | 126.124 | [113.831, 138.919] | 122.218% | 3.35276e-08 | +1.000 | 0/0/30 |
| Makespan | 19.2649 | [17.3238, 21.3150] | 28.6268% | 3.35276e-08 | +1.000 | 0/0/30 |
| Mean flow time | 12.9730 | [11.6397, 14.3490] | 40.1429% | 3.35276e-08 | +1.000 | 0/0/30 |

PPO also has significantly higher tardiness and flow time than FIFO and EDD. Its makespan difference versus EDD is not significant (adjusted p = 1, unadjusted CI [−1.5860, 2.8250]). Lack of statistical significance is not proof of equivalence.

| PPO model seed | Mean total tardiness | Mean makespan | Mean flow time |
|---:|---:|---:|---:|
| 42 | 236.9457 | 87.3553 | 46.0692 |
| 43 | 222.1910 | 86.5603 | 44.4682 |
| 44 | 228.8243 | 85.7690 | 45.3325 |

Mean within-scenario sample SD across the three policies is 35.3676 for total tardiness, 5.6376 for makespan and 3.6093 for mean flow time. These summarize variation among fixed models; they are not standard errors from independent training replications. The observed policy performance cannot be generalized to arbitrary training seeds or disruptive/larger factories. RQ1 is addressed only for the nominal 10×3 test distribution; RQ2 (reward ablation) remains open.

### Academic visualization (C10.8)

The headless Matplotlib module generates ten publication-oriented figures, each in 300-DPI PNG and vector PDF, from verified existing experiment artifacts. No new simulations, statistical tests or training are performed by visualization. The data loader independently checks plotted scalability aggregates against raw runs and verifies statistical/source provenance.

Output: `results/c10_visualization/official_20261219T144255Z/`, visualization commit `285e150a2c21af4768e0fff5adcb8593adc62865`. It completed in approximately 11 seconds and produced 22 files (20 graphical files plus manifest and summary; approximately 1.7 MiB reported by the directory listing). All 21 files declared in the summary passed independent SHA-256, size and format checks. Actual real-data graphics should be reviewed at final paper/presentation display size before submission.

| File stem (.png and .pdf) | Figure |
|---|---|
| `performance_distributions` | Paired scenario-level cost distributions |
| `mean_ranks` | Friedman mean ranks |
| `pairwise_bootstrap_ci` | Mean paired differences and unadjusted 95% intervals |
| `pairwise_rank_biserial` | Signed rank-biserial effect sizes |
| `ppo_win_tie_loss` | PPO versus three classical rules over 30 scenarios |
| `ppo_model_distributions` | Three fixed PPO policies and SPT reference |
| `ppo_within_scenario_variability` | Within-scenario variability among PPO policies |
| `baseline_runtime_scalability` | CPU wall time and time per decision |
| `baseline_memory_scalability` | Process RSS increases and final snapshots |
| `utilization_distributions` | Descriptive overall machine utilization |

### Final regression and reproducibility (C10.9)

At the earlier December 19 academic checkpoint the user-confirmed full suite returned **1,359 passed, 21 subtests passed in 68.68 s** (the later final release regression took 73.32 s with the same count). Ruff, dependency integrity, Python compilation and Git diff whitespace checks passed. This is an increase of 444 top-level test cases from the December 18 checkpoint (915); subtests are separately reported, not added to the top-level total.

The one complete replay at `results/c10_reproducibility/replay_20261219T150333Z/` used source commit `285e150a2c21af4768e0fff5adcb8593adc62865`. Its official comparison completed in 3.7954 s and scalability in 31.8886 s. Repeated inputs passed hash/provenance validation; all 180 compared raw records and their frozen checkpoint metadata, 120 scenario-level records, 30 PPO variability records, all six statistical CSVs and 270 deterministic scalability records (workload/event counts and eight KPIs) matched at the specified numeric tolerance (rtol 1e-10, atol 1e-11). Runtime, RSS snapshots, process IDs, wall-clock timestamps and per-run file hashes are not expected to repeat exactly. This is a same-environment replay of deterministic outcomes, not independent external replication or proof of a clean-install release.

### Artifact ledger and reproduction (C10.10)

| Stage | Canonical local directory |
|---|---|
| Comparison | `results/c10_comparative/official_20261219T133333Z` |
| Scalability | `results/c10_scalability/full_20261219T140709Z` |
| Statistics | `results/c10_statistical/official_20261219T142816Z` |
| Visualization | `results/c10_visualization/official_20261219T144255Z` |
| Replay | `results/c10_reproducibility/replay_20261219T150333Z` |

Each completed experiment has a manifest and a completion summary with artifact checksums, sizes and source provenance. Output directories must be new; a failed run does not get a successful summary. `models/` and `results/` remain gitignored, so publishing code and this README does **not** publish the trained models or experimental files. Preserve the exact artifact directories and checkpoints separately for submission/reproduction (including training/validation JSONL and protocol manifests). Do not force-add large model binaries or private local files to Git.

The following sequence creates a new, separate reproduction of the academic pipeline. Use the verified Python environment and exact local frozen checkpoints; official execution, statistics and visualization require a clean Git working tree. Do not reselect models based on test outcomes.

```bash
cd ~/Projects/FactorySchedulingAI
source .venv-cuda-test/bin/activate

python -m pytest -q
ruff check .
python -m pip check
git status --short --branch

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

The preceding 180 and 270 cases are the canonical comparison and scaling datasets, not 450 independent test instances of PPO. Their replay is an engineering reproducibility audit, not a second independent sample. The December 18 resource/cache workloads (198 repeated live resource simulations and 316 real model loads/releases) are separate experiments. Never pool their fixed-seed runs with scientific test seeds.

### Current delivery priorities and scientific limits

| Item | Current acceptance |
|---|---|
| C10.1–C10.9 academic pipeline | Passed for the nominal protocol and classical 10/25/50×3 scalability |
| C10.10 README and Git publication | Academic documentation published at `6f32e3d`; local academic evidence archive preserved |
| Reward ablation and final robustness matrix | Not completed; setup/utilization reward variants, three workloads and due-date levels, unseen disruptions require evidence |
| Required larger factory and high load | Classical sizes 10/25/50 jobs on 3 machines verified; at least 5 machines with 50 jobs and 100+ high load are not yet demonstrated for matched PPO |
| Unity / live system | Editor, live connection, four schedulers, dynamic scenarios, standalone lifecycle, reconnect/shutdown and final corrected Linux build accepted locally; formal matched 1×/2×/4× matrix and continuous KPI telemetry requirements remain separate |
| Engineering cache and concurrency | Cache C01–C09 historical acceptance retained; remaining cache/comparative/concurrent acceptance not closed by academic C10 |
| Paper, presentation and demo | Use the verified negative findings, figures, precise scope and reproducibility evidence; finish the paper, 10–12-minute presentation and 3–5-minute demo |

The immediate submission priorities are to verify the final delivery archive, publish the final Unity/documentation commits, and finalize academic reporting with limitations explicitly stated. Academic artifacts and the corrected Unity build already exist locally. Prioritize the outstanding course-mandated requirements within the remaining time; no overall completion percentage or guarantee of rubric compliance is inferred from the test inventory.


## 9. Development Session — December 12–13, 2026

- Verified saved PPO model, checkpoints and TensorBoard event files.
- Fixed two Ruff issues and installed missing analysis dependencies while preserving PyTorch and NumPy versions.
- Implemented deterministic PPO evaluation and 11 automated tests.
- Completed a single-seed smoke test and 30-seed preliminary evaluation.
- Validated 120 paired records and computed descriptive and relative performance statistics.
- Implemented comparative benchmark CLI and four CSV exports.
- Added 23 comparison tests; full suite increased from 94 to 128 passing tests.
- Verified CUDA computation, dependency consistency, linting and compilation.

## 10. Development Roadmap

| Phase | Objective | Status |
|---|---|---|
| 1–6 | Environment, domain, simulation, baselines, metrics and benchmarks | Completed |
| 7 | Baseline statistical analysis and visualization | Implemented; interpretation pending |
| 8 | Gymnasium environment | Completed |
| 9 | MaskablePPO training infrastructure | Completed; final policy optimization pending |
| 10.1–10.4.1 | Preliminary PPO evaluation and comparison | Completed |
| 10.5 | Training / validation / test protocol | Implemented |
| 10.6 | Extended multi-seed PPO training and warm-start experiments | Completed for the 10k and 50k budgets |
| 10.7 | Held-out evaluation and paired statistical analysis | Nominal 10×3 trained-policy results and historical SPT imitation evaluated separately |
| 11 | Advanced manufacturing scenarios and robustness | Implemented and tested; final experimental interpretation pending |
| 12 | Unity live and replay visualization | FactoryLive editor and corrected standalone Linux player accepted; FactoryReplay retained as optional |
| 12.1 | Browser analytics | Live dashboard and CSV/JSON exports demonstrated; Python regression passed; advanced analytics pending |
| 12.2 | Bridge lifecycle, failure handling and final server regression | Completed for tested local scope; 557 bridge tests, real-network and browser acceptance |
| 12.3 | Final resource regression, benchmark infrastructure and cache stress | In progress; prior 198 resource simulations; engineering cache C09 complete; remaining cache/concurrency not closed |
| 12.4 | Deterministic speed independence and final lifecycle acceptance | Pause/manual step/resume and 1×→4× determinism verified; formal matched 1×/2×/4× matrix remains open |
| 12.5 | Advanced telemetry/dashboard, persistence and Unity synchronization | Pending |
| 12.6 | End-to-end integration, industrial Unity build and release acceptance | Local Linux x86-64 release and smoke verification passed; final delivery archive/publication next |
| 13 | Final research documentation and scientific delivery | Nominal academic C10.1–C10.10 complete; final release documentation prepared; larger/robust PPO, ablation, paper, demo and presentation remain |

Phase 10.6 evaluated the 10k and 50k budgets across multiple model seeds. Historical warm-start imitation evidence is distinct from the academic C10 comparison of the three validation-selected 50k PPO runs. A verified clean-install dependency lock remains planned.

The current model is restricted to 10x3: observation/action dimensions are 109/30, compared with 244/75 for 25x3 and 469/150 for 50x3. Separate models or a redesigned variable-size representation are required. Breakdown injection, processing uncertainty and sequence-dependent setup are implemented and tested. Final robustness experiment interpretation remains pending.

**Immediate delivery checkpoint:** U10.4 — verify and package the final tested source, Linux player, academic artifacts and acceptance evidence; publish final Git commits after verification. The previously planned engineering cache and concurrency milestones remain separate; see the [historical engineering roadmap](#9-current-engineering-roadmap-and-next-session) and the [current academic completion boundaries](#current-delivery-priorities-and-scientific-limits).

## 11. Unity-Based Factory Visualization and Web Dashboard

**Status: FactoryLive accepted in Unity 6.3 LTS and in the final corrected standalone Linux x86-64 player.**

Python remains responsible for scheduling, simulation time and metrics. Unity provides interactive factory visualization, a live timeline/Gantt, comparison panel, scheduling-agent inspection and lifecycle controls. The browser dashboard observes the same server runs and provides charts, traces and CSV/JSON exports. The main scene is `Assets/Scenes/FactoryLive.unity`, not the older offline replay. The replay scene is retained for optional use, but is not the default production entry point.

The final build was verified against the existing deterministic reference cases. See Section 11.1 for the detailed acceptance record and artifact instructions.

## 11.1. Final Unity release and acceptance

### Release identity and architecture

| Field | Verified value |
|---|---|
| Date | December 19, 2026 |
| Product | Factory Scheduling AI |
| Company | FactorySchedulingAI |
| Unity | 6000.3.27f2 (Unity 6.3 LTS) |
| Primary scene | `Assets/Scenes/FactoryLive.unity` |
| Optional replay | `Assets/Scenes/FactoryReplay.unity` (not enabled by default) |
| Target | Standalone Linux x86-64 |
| Default window | 1440 × 900, windowed |
| Backend | Python 3.11.9, FastAPI/Uvicorn and WebSocket protocol 1.0 |
| WebSocket | `ws://127.0.0.1:8000/ws` |
| Final tested source | `af9ff652abd3330a2452520521892d1e21a7c207` |
| Final player directory | `~/FactorySchedulingAI-delivery/LinuxFinal_RenderFix_20261219T184025Z` |
| Player executable | `FactorySchedulingAI.x86_64` |
| Final uncompressed directory size | Approximately 82 MiB (reported by du) |
| Rendering | Built-in pipeline, Standard material verified in player log |

The live scene includes three-dimensional CNC-style workcells, job indicators and conveyor geometry, machine-state colors (idle, processing, setup and down), configurable scenarios and speed controls, production analytics, scheduling decisions and recent events. Classical schedulers and deterministic MaskablePPO are offered by the same live server. PPO uses checkpoints compatible with the selected factory shape; the validated models have fixed 10×3 observation/action spaces (109/30). The final delivery uses a separate Python backend rather than embedding the scheduler or training a model inside Unity.

### Unity acceptance ledger (U01–U10.3)

The following results are based on the developer's local command outputs and reported visual acceptance. They are separate engineering tests, not additional independent scientific samples or additions to the Python test count.

| Phase | Acceptance | Evidence |
|---|---|---|
| U01 | Project inventory | Unity version, live/replay scenes, runtime scripts and editor tooling identified |
| U02 | Editor compilation and Console | Batch exit 0; no reported C# compiler errors/warnings; Console visually checked |
| U03 | Python–Unity live connection | Health, capabilities and live WebSocket session verified |
| U04 | Standard scheduler acceptance | FIFO, SPT, EDD, PPO: 4/4 reported; reference makespans matched |
| U05 | Dynamic manufacturing | 16/16 reported (4 algorithms × breakdown, uncertainty, setup and combined); first 12 independently printed before completing combined cases |
| U06 | Lifecycle and speed | 12/12 checks reported |
| U07 | KPI, Gantt and AI inspection | Visual checks and trace/KPI validation reported |
| U08 | Standalone Linux build | Build exit 0, executable/data/UnityPlayer.so present; dependency checks reported passed |
| U09.3–4 | Standalone standard/combined | 8/8 scripted checks, deterministic reference makespans |
| U09.5–6 | Standalone lifecycle, determinism and UI | 15/15 scripted checks plus reported KPI/Gantt/AI visual checks |
| U09.7 | Reconnect and shutdown | 17/17 scripted checks |
| U09.8 | Runtime evidence | Snapshots and runtime evidence saved separately |
| U10.1–2 | Production scene, name and rendering correction | FactoryLive default; Factory Scheduling AI product name; final Standard-material build |
| U10.3 | Final regression and smoke | 1,359 Python tests + 21 subtests; 2/2 final player smoke tests; shutdown and build checksums passed |
| U10.4 | Documentation and delivery | This documentation is prepared; final archive verification and publication must be confirmed locally |

### Standalone standard and combined reference cases

All runs use seed 42 and 10 jobs × 3 machines. Standard has no disturbances. Combined uses M1 breakdown at simulation time 25, repair duration 5 (repair at time 30), processing-time uncertainty ±20%, three setup families and setup time scale 1. PPO uses `protocol_seed42_50k` with deterministic prediction.

| Scenario | Algorithm | Makespan | Total tardiness | Decisions | Result |
|---|---|---:|---:|---:|---|
| Standard | FIFO | 87.98 | 227.63 | 32 | PASS |
| Standard | SPT | 76.25 | 121.63 | 32 | PASS |
| Standard | EDD | 82.98 | 141.14 | 32 | PASS |
| Standard | PPO | 97.25 | 260.36 | 32 | PASS |
| Combined | FIFO | 96.25 | 276.41 | 32 | PASS |
| Combined | SPT | 94.31 | 203.82 | 32 | PASS |
| Combined | EDD | 98.89 | 214.92 | 32 | PASS |
| Combined | PPO | 107.28 | 341.35 | 32 | PASS |

The automated acceptance checked completion, 10 job completion times, 32 decisions, finite principal metrics, no simulation error, no trace truncation and reference makespan agreement within 0.005. These fixed-instance results verify integration invariants; they are not the official 30-seed held-out experiment in Section 8.1.

The lifecycle test preserved the paused simulation time (16.022137149545486), step count (5) and decision count (5) after waiting. A single step incremented the step count to 6 and left the run paused. Changing speed from 1× to 4× preserved the paused simulation state. Resume produced the reference PPO combined result: makespan 107.28400670055588 and total tardiness 341.3466605963928. The separately reported reconnect test created a fresh idle session with no stale state, completed a standard SPT run at 20×, preserved archived completed runs after disconnect and left the Python server healthy. Speed is adapter-step cadence rather than the simulated clock. This does not replace a fully replicated matched 1×/2×/4× speed experiment.

### Production-scene and rendering fixes

| Commit | Purpose |
|---|---|
| `6f32e3d` | C10 academic documentation and reproducibility results (published) |
| `808c04a` | Default production scene and player product name; optional replay build no longer overwrites global default settings |
| `af9ff65` | Preserve Standard material in standalone live factory builds |

The initial standalone default-player verification exposed a visual discrepancy: portions of M1/M2 and conveyor geometry in the player did not match the editor. The production scene and controls were already correct. Rather than replacing the scene, the correction pins a real Standard material asset:

- `unity-client/Assets/Resources/LiveFactorySurface.mat` and its tracked `.meta` preserve a direct built-in shader reference across build preprocessing.
- `LiveFactoryView.cs` loads the template with `Resources.Load<Material>("LiveFactorySurface")`, verifies the supported Standard shader, clones it for runtime colors, and retains the existing material cache.
- Opaque material settings include depth writing, metallic 0 and glossiness 0.30. Missing or unsupported materials now fail explicitly instead of silently selecting a fallback shader.
- The corrected player log contains `Live factory surface shader: Standard`; the developer visually confirmed that the scene now displays correctly in the Linux player.

This is evidence of restored visual appearance on the tested machine, not a formal pixel-identical comparison or proof of compatibility with URP/HDRP, other GPUs or operating systems. Do not substitute the previous uncorrected executable for the final release.

### Final regression and corrected-player smoke results

The final regression at `af9ff652abd3330a2452520521892d1e21a7c207` completed with exit code 0.

| Check | Final result |
|---|---|
| Python full regression | 1,359 passed, 21 subtests passed in 73.32 seconds |
| Ruff | All checks passed |
| pip check | No broken requirements found |
| Git diff whitespace | Passed |
| Final player shader | Standard verified in runtime log |
| Final standalone smoke | 2/2 passed |
| Final shutdown | 0 connected sessions; backend healthy |
| Monitor archive at shutdown | 47 archived runs (not a claim that all 47 completed) |
| Final build SHA-256 inventory | All listed files verified |

| Final smoke case | Makespan | Total tardiness | Decisions | Result |
|---|---:|---:|---:|---|
| SPT Standard | 76.25 | 121.63000000000002 | 32 | PASS |
| PPO Combined | 107.28400670055588 | 341.3466605963928 | 32 | PASS |

The two corrected-player runs finished all 10 jobs and matched the same reference metrics without errors or truncated traces. The final smoke summary records run IDs `efbb1f65f0ce416d860a18c51911f91f` (SPT) and `fe377691765d4083862389f52e01f147` (PPO). The prior 8/8, 15/15 and 17/17 standalone checks applied to the earlier tested live build; the final material-only correction has its own 2/2 acceptance and full Python regression. No test totals are added across these distinct checkpoints.

### Launch the final release

From the original repository, use the already validated Python environment and frozen models. If starting from a delivery archive, unpack its academic evidence into the source tree first (see the package's START_HERE instructions). A fresh dependency installation was not independently verified; the package includes the observed Python version and package inventory rather than claiming a portable exact lock.

Terminal 1:

```bash
cd ~/Projects/FactorySchedulingAI
source .venv-cuda-test/bin/activate
python -m pip check
python -m uvicorn bridge.server:app --host 127.0.0.1 --port 8000
```

Terminal 2:

```bash
curl -fsS http://127.0.0.1:8000/health | python -m json.tool
curl -fsS http://127.0.0.1:8000/api/v1/capabilities | python -m json.tool
cd ~/FactorySchedulingAI-delivery/LinuxFinal_RenderFix_20261219T184025Z
./FactorySchedulingAI.x86_64 -screen-fullscreen 0 -screen-width 1440 -screen-height 900
```

In the player, connect to `ws://127.0.0.1:8000/ws`. Select a scheduler, seed 42, 10 jobs and 3 machines. For the standard reference, leave all three disturbance options disabled, select SPT, configure and start. For the combined PPO reference, select the frozen seed-42 50k checkpoint, enable all three disturbances, configure and start. Inspect the factory floor, KPI/comparison panel, timeline and scheduling-agent details. Disconnect and exit the player; verify that the backend remains healthy. The web dashboard is available at `http://127.0.0.1:8000/dashboard`.

### Rebuild from source (optional)

Close the Unity Editor before building. The following uses the tested editor and a new output directory; it is not required to run the packaged player.

```bash
cd ~/Projects/FactorySchedulingAI
UNITY_EDITOR="$HOME/Unity/Hub/Editor/6000.3.27f2/Editor/Unity"
BUILD_DIR="$HOME/FactorySchedulingAI-delivery/LinuxRebuild_$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$BUILD_DIR"
"$UNITY_EDITOR" -batchmode -nographics -quit \
    -projectPath "$PWD/unity-client" \
    -executeMethod FactoryLiveSceneBuilder.BuildLinuxBatch \
    -live-build-path "$BUILD_DIR/FactorySchedulingAI.x86_64" \
    -logFile "$BUILD_DIR/build.log"
```

Check exit status, the successful build message, executable, `UnityPlayer.so`, data directory, required shared libraries and runtime shader log. Launch the new build and repeat visual and functional smoke checks before replacing the accepted player.

### Evidence and delivery provenance

All exact paths below refer to the developer's local delivery directory. Scientific artifacts and the final executable are separate from Git-tracked source.

| Evidence | Local path relative to delivery root |
|---|---|
| Academic results, figures, replay and three frozen models | `academic_evidence_20261219.tar.gz` |
| Final accepted Linux player | `LinuxFinal_RenderFix_20261219T184025Z/` |
| Editor compilation log | `unity_acceptance/u02_compile_20261219T151835Z.log` |
| Initial standalone build log | `unity_acceptance/u08_linux_build_20261219T160928Z.log` |
| Standalone acceptance | `unity_acceptance/u09_standalone/` |
| Corrected player build log | `unity_acceptance/u10_render_fixed_build_20261219T184025Z.log` |
| Final acceptance | `unity_acceptance/u10_render_fixed_acceptance/` |

The academic evidence archive's recorded SHA-256 is `6962633ef64c74c2253a59336262616df8cfeac9a455ad64be5092d7c6a9f9bf`. It includes the official comparison, baseline scalability, statistical outputs, academic visualization, reproducibility replay and the three 50k-budget checkpoints with protocol and training/validation logs. The final acceptance directory contains:

- `final_smoke_summary.json`, `before_smoke.json`, `after_smoke.json`
- `after_shutdown.json`, `final_health.json`
- `final_regression.log`, `final_player_runtime.log`
- `build_source_commit.txt`, `final_build_sha256.txt`
- `python_version.txt`, `python_packages.json`

Package the final player, Git-tracked source, academic archive, acceptance evidence, README and launch instructions together. Preserve the recorded build-source commit separately from the later documentation commit and verify per-file and archive SHA-256 checksums. An exported source snapshot does not include Git history; use the recorded commits from the published Git repository for official provenance-sensitive reproduction. The final documentation commit need not rebuild the player if it changes only documentation. Review all evidence for private paths or credentials before external distribution. Historical debug logs should not be confused with the corrected player evidence.

### Remaining research and runtime boundaries

- The local release is accepted for the tested Linux machine. No guarantee of clean-install portability, Windows/macOS builds or continuous operation on an industrial factory is made.
- FactoryReplay remains available but was not separately retested with the final corrected player.
- The server is designed for local demonstrations; monitor history is bounded and stored in memory. Authentication, durable storage, deployment security and expanded concurrent/long-running acceptance are not implied.
- Formal matched speed/telemetry matrices, complete robustness/generalization research, larger matched PPO policies, reward ablation and remaining academic deliverables are not closed by this release.
- Report the observed PPO performance honestly; all four algorithms function correctly even though SPT is the stronger nominal scheduling baseline.

## 12. Research Methodology

The research follows a simulation-based experimental methodology.

The overall methodology consists of the following stages:

1. Develop a discrete-event manufacturing simulation.
2. Implement classical dispatching rules.
3. Establish baseline scheduling performance.
4. Conduct reproducible multi-seed experiments.
5. Analyze baseline results statistically.
6. Develop a Gymnasium-compatible scheduling environment.
7. Train a MaskablePPO scheduling agent.
8. Evaluate the trained policy under equivalent conditions.
9. Compare reinforcement learning with classical scheduling methods.
10. Investigate robustness and generalization.
11. Interpret experimental findings and document research conclusions.

The primary performance metrics are:

- Makespan.
- Mean Flow Time.
- Total Tardiness.
- Mean Tardiness.
- Machine Utilization.

The evaluation will consider both scheduling efficiency and the ability to maintain performance under dynamic manufacturing conditions.

---

**Research Project:** AI-Based Dynamic Factory Production Scheduling Using Reinforcement Learning

**Current Milestone** — Academic C10.1–C10.10 and final local Unity U01–U10.3 acceptance verified; 1,359 passing tests and 21 passing subtests; corrected Linux player 2/2 final smoke tests passed

**Next Milestone** — U10.4 final archive verification and Git publication; complete the academic submission and report remaining scientific limitations

**Research Approach:** Simulation-Based Experimental Research

**Primary Reinforcement Learning Algorithm:** MaskablePPO

**Classical Baselines:** FIFO, SPT, EDD

**Simulation Framework:** SimPy

**Visualization Platform:** Unity live and replay; local browser analytics
---

# Development Update — December 18, 2026 (Final Server and Resource Regression)

> **Historical checkpoint (December 18 end of session).** The figures and task states below are retained as recorded on that day; the latest academic results and delivery priorities are in Section 8.1. All results are from the developer's reported local executions, not new experiments performed by the documentation editor. The detailed engineering Phase 11 numbering is distinct from the consolidated research roadmap in Section 10.

## 1. Session summary

The session began at **11.3.3.5.5.6.2 — Real resource failure integration tests** and ended after **registry refresh and cache invalidation (C09)** within **11.3.3.6.5 — Model cache regression**. The Python simulation, scheduling rules, reward and trained checkpoint weights were not redesigned in this session. Work focused on integration acceptance, reproducible resource measurement, bounded archive behavior and model ownership.

| Indicator | Verified result |
|---|---:|
| Python tests at start of real-resource integration | 852 |
| Real-resource failure integration cases added | 17 |
| Full suite after final server regression | 869 |
| Resource monitor unit tests added | 46 |
| **Latest full suite** | **915 passed in 49.76 s** |
| Bridge-specific suite (final server regression) | 557 passed in 44.65 s |
| Cache/registry-focused regression | 45 passed in 6.34 s |
| Baseline resource runs (smoke, short and full) | 102 |
| PPO resource runs (cold/short and full) | 96 |
| **Total repeated resource simulations** | **198** |
| Main baseline/PPO comparative dataset | 180 runs |
| Real model loads / cache hits / released models across cache experiments | 316 / 910 / 316 |
| Distinct resource-analysis figures / analysis artifacts | 23 / 56 |
| Final stopping point | C09 completed; C10 next |

The increase from 852 to 915 is 63 test cases (+7.39%); from the post-dashboard checkpoint of 697 it is 218 cases (+31.28%). These figures measure test inventory, not code coverage. Cache experiments are separate from the 198 simulations. Repeated executions of a fixed seed are engineering stability observations, not independent scientific test instances.

```mermaid
xychart-beta
    title "Verified Python test checkpoints"
    x-axis ["Post-dashboard", "Lifecycle", "Server hardening", "Real failures", "Resource monitor"]
    y-axis "Passing tests" 0 --> 1000
    bar [697, 717, 852, 869, 915]
```

## 2. Final server regression — 11.3.3.5.6

**Status: Completed for the tested local acceptance scope.** The real-resource failure integration module passed 17/17 cases in each of three repetitions (51 successful executions). Its source and README were committed and pushed as `94bb3fe` (`test(bridge): add real resource failure and recovery integration tests`), with the local and remote branches synchronized at that checkpoint.

The subsequent acceptance used an actual Uvicorn listener on loopback, a real WebSocket client, Unity Editor and the browser dashboard, in addition to in-process pytest tests.

| Area | Result |
|---|---|
| Existing HTTP API regression | 4 passed |
| Monitor regression | 11 passed |
| Lifespan regression | 12 passed |
| Full bridge regression | 557 passed, 44.65 s |
| Full project regression before resource tools | 869 passed, 49.40 s |
| Real HTTP contract | 8/8 final checks passed (root, health, capabilities, dashboard, static assets, monitor/archive, errors, OpenAPI) |
| Real WebSocket smoke | 8/8 passed; request correlation, protocol errors, recovery, session cleanup |
| Real network scheduling | 40/40 checks across FIFO, SPT, EDD and PPO |
| Browser manual acceptance | 38/38 observations (7 initial, 15 live, 6 disconnect, 10 export) |
| Browser JavaScript syntax | Passed |
| Shutdown (process/port/HTTP) | Verified after SIGTERM; listener absent and connection refused |
| Restart | 6/6 passed: healthy server, zero stale sessions/runs, 4 schedulers, 5 models, initial idle state |

The HTTP API exposed protocol 1.0, four scheduling algorithms, three robustness features and ten commands. The dashboard HTML, CSS (7,785 bytes), JavaScript (21,512 bytes) and OpenAPI document returned HTTP 200; an unknown run returned 404. The dashboard is an HTTP polling observer, not an additional simulation session. A completed Unity run can remain connected until the Unity client disconnects; after disconnect the archived run remains available. During the manual checks the dashboard continued displaying five previously completed runs after Unity disconnected.

An initial assertion expecting nine archived runs failed because only five runs existed at that moment. The four actual network regression runs were subsequently executed and the nine-run archive was verified. An early shutdown check likewise found Uvicorn still running; a targeted SIGTERM then stopped it, and a new process passed the restart checks. These intermediate failures are not counted as successful checks before their resolution. Detailed graceful-shutdown log text was not retained in the supplied terminal record.

### Fixed reference scheduling scenario

Standard 10 jobs × 3 machines, seed 42, no breakdown/setup/uncertainty, deterministic inference with `protocol_seed42_50k` for PPO. These are single-scenario regression references, not generalization evidence.

| Scheduler | Makespan ↓ | Mean flow time ↓ | Total tardiness ↓ | Overall utilization | Steps | Decisions | Events |
|---|---:|---:|---:|---:|---:|---:|---:|
| FIFO | 87.98 | 46.463 | 227.63 | 89.4143% | 43 | 32 | 64 |
| SPT | 76.25 | 35.863 | 121.63 | 80.0000% | 43 | 32 | 64 |
| EDD | 82.98 | 37.687 | 141.14 | 83.9560% | 43 | 32 | 64 |
| PPO | 97.25 | 49.565 | 260.36 | 81.9195% | 32 | 32 | 64 |

On this reference, SPT has the lowest makespan, mean flow time and total tardiness. Do not interpret successful PPO inference as superior scheduling performance.

### Live monitor evidence and shutdown

Before the final server shutdown, nine completed, disconnected runs were serialized and read back successfully (including an identical metrics check and no truncated trace). The backup contained the monitor index and nine detailed JSON files.

| Archived evidence | Count |
|---|---:|
| Runs | 9 |
| JSON files | 10 |
| Decisions | 637 |
| Events | 1,610 |
| State samples | 984 |
| Total bytes | 621,490 |

Local backup: `~/FactorySchedulingAI-backups/server-regression-20261218T165106Z/`. This is outside the repository. It includes five existing Unity runs and four new network runs. The server is intentionally process-local and does not reload archives on restart; the file backup is evidence, not an implemented persistent run store.

Browser export of comparison CSV and selected-run JSON passed manual inspection, including four algorithms in a same-scenario comparison, final KPIs and decision/event traces. An earlier automated file-discovery attempt in Downloads did not locate those files; the user subsequently confirmed normal downloads and valid exports. Automated byte/row-level CSV and JSON cross-validation against the live API remains a separate task.

### Dependency and transport notes

The tested environment uses FastAPI 0.168.0, Starlette 1.10.0, Uvicorn 0.56.0, websockets 17.4 and httpx2 2.18.1. Inspection confirmed that the installed `TestClient` inherits from `httpx2.Client`. A legacy `httpx==0.28.1` entry exists in older requirements, while the bridge requirements explicitly include httpx2; `pip check` passed. A clean-environment dependency lock and reconciliation remain pending. Real HTTP checks used curl or the Python standard library and did not require installing the legacy httpx package.

## 3. Resource regression infrastructure — 11.3.3.6.1–2

**Status: Measurement infrastructure implemented and validated.** Nine source/test files were prepared for the next Git checkpoint:

| File | Purpose |
|---|---|
| `experiments/resource_benchmarks/__init__.py` | Resource benchmark package |
| `experiments/resource_benchmarks/resource_monitor.py` | Linux process measurement, repeated collection, summaries and CSV export |
| `experiments/resource_benchmarks/websocket_runner.py` | Real WebSocket benchmark runs, terminal validation and monitor consistency |
| `experiments/resource_benchmarks/benchmark_baselines.py` | Repeated FIFO/SPT/EDD resource experiments |
| `experiments/resource_benchmarks/benchmark_ppo.py` | Repeated cold-start/warm-cache PPO experiments |
| `experiments/resource_benchmarks/analyze_resources.py` | Baseline resource statistics and figures |
| `experiments/resource_benchmarks/analyze_ppo_resources.py` | PPO-specific phase, cache, memory and timing analysis |
| `experiments/resource_benchmarks/compare_resources.py` | Matched baseline/PPO resource comparison |
| `tests/test_resource_monitor.py` | 46 resource-monitor regression cases |

### Measurement design

The monitor reads Linux `/proc/<pid>/status`, `smaps_rollup` and `fd`, uses process identity/start-time validation and records timestamps, RSS (resident memory), PSS (proportional shared memory), USS (private clean + private dirty), peak RSS (VmHWM), swap, thread count and open file descriptors. Values are in MiB (1 MiB = 1,024 KiB). It does not depend on psutil. Individual readings are not atomic across all proc files. The runner measures process-level resource usage at defined checkpoints, not allocation attribution to individual model tensors.

Hardware/environment: Intel Core i7-7700HQ (4 cores/8 threads), approximately 16 GB RAM, GTX 1050 Ti 4 GB, Ubuntu Linux 7.0.0-48-generic, Python 3.11.9, PyTorch 2.14.1+cu126, Node v22.24.0. CUDA has been validated for training; **the live bridge uses CPU inference**, as confirmed by registry configuration and benchmark metadata. The sampled idle GPU showed no compute process; this is not a GPU memory stress test.

### Idle server reference

A fresh server, no active sessions or stored runs, was sampled 30 times at one-second intervals after five seconds of stabilization.

| Metric | Initial | Final | Delta |
|---|---:|---:|---:|
| RSS (MiB) | 515.26 | 515.26 | 0.00 |
| PSS (MiB) | 503.96 | 503.96 | 0.00 |
| USS (MiB) | 500.97 | 500.97 | 0.00 |
| Peak RSS (MiB) | 515.26 | 515.26 | 0.00 |
| Swap (MiB) | 0 | 0 | 0 |
| Threads | 8 | 8 | 0 |
| File descriptors | 7 | 7 | 0 |

All seven measured metrics were constant across these 30 samples. The reusable monitor subsequently passed a real PID smoke and a ten-sample CSV export/readback comparison (858 bytes). It also passed 46 automated tests. The collection API is `collect(sample_count, interval_seconds=1.0)`.

## 4. Baseline resource benchmark — 11.3.3.6.3

**Status: Completed for the defined repeated workload.** Smoke (3), short (9) and full (90) runs yielded 102 completed baseline simulations. Smoke RSS increased by approximately 0.63 MiB; the short nine-run experiment increased RSS by 1.152 MiB. The full experiment is the comparative reference.

`results/resource_benchmarks/baseline_30x3_20261218T183807Z_62bf8a9b/`

| Parameter | Full experiment |
|---|---|
| Schedulers | FIFO, SPT, EDD |
| Repeats | 30 per scheduler (90 total) |
| Scenario | Standard 10×3, seed 42 |
| Simulation speed | 20× (wall-clock adapter cadence) |
| Per-run settle | 0.2 s |
| Archive capacity / trace limit | 60 runs / 20,000 trace items |
| Completed / failed | 90 / 0 |
| Steps / decisions / events / final KPI updates | 3,870 / 2,880 / 5,760 / 90 |
| Remaining sessions / retained runs / pruned runs | 0 / 60 / 30 |
| Elapsed benchmark time | 147.15 s (includes pre-benchmark idle collection) |

| Metric | Initial | Final | Delta |
|---|---:|---:|---:|
| RSS (MiB) | 515.301 | 520.039 | +4.738 |
| PSS (MiB) | 503.879 | 508.616 | +4.737 |
| USS (MiB) | 500.777 | 505.516 | +4.738 |
| Threads | 8 | 8 | 0 |
| File descriptors | 7 | 7 | 0 |
| Swap (MiB) | 0 | 0 | 0 |

The first run increased RSS by 0.406 MiB; the following 89 runs increased it by 4.332 MiB. During initial archive growth (runs 0–60), RSS slope was 72.79 KiB/run. Once history reached capacity, the 31 observations spanning runs 60–90 yielded RSS/PSS/USS slopes of 3.113/3.173/3.113 KiB/run and endpoint increases of 100/99/100 KiB. All 30 post-benchmark idle observations were stable within that measurement window. The full artifact validation passed nine checks.

## 5. PPO resource benchmark — 11.3.3.6.4

**Status: Completed for the defined model and repeated workload.** Two three-run experiments and one 90-run experiment yielded 96 completed PPO simulations. The short runs reproduced the large first-load increase followed by approximately 132–136 KiB of growth over the next two runs. The three independent cold-start RSS increases differed by only 12 KiB across these observations.

`results/resource_benchmarks/ppo_90_20261218T192057Z_6cee940e/`

| Parameter | Full experiment |
|---|---|
| Algorithm / model | MaskablePPO / `protocol_seed42_50k` |
| Inference device / predict mode | CPU / deterministic |
| SHA-256 | `7e858fb68d1f5a4b12b00c6785d33c3638606c532c934ef1a6927ead150dd239` |
| Scenario / speed / settle | Standard 10×3, seed 42 / 20× / 0.2 s |
| Completed / failed | 90 / 0 |
| Steps / decisions / events / final KPI updates | 2,880 / 2,880 / 5,760 / 90 |
| Remaining sessions / retained runs / pruned runs | 0 / 60 / 30 |
| Makespan across all 90 runs | 97.25 (standard deviation 0) |
| Cold execution / warm execution mean | 2.579 s / 1.024 s |
| Elapsed including pre/post idle | 158.92 s |

| Metric | Initial | Final | Delta |
|---|---:|---:|---:|
| RSS (MiB) | 515.352 | 675.473 | +160.121 |
| PSS (MiB) | 503.908 | 663.863 | +159.955 |
| USS (MiB) | 500.805 | 660.656 | +159.852 |
| Threads | 8 | 11 | +3 |
| File descriptors | 7 | 7 | 0 |
| Swap (MiB) | 0 | 0 | 0 |

The first model load and execution increased RSS by 156.309 MiB (97.62% of total observed RSS growth); the following 89 runs added 3.813 MiB. Thread count rose to 11 during first-use runtime initialization and remained there. During warm archive growth (runs 1–60), RSS/PSS/USS slopes were 64.610/64.574/64.610 KiB/run. During the bounded archive phase (60–90), the increase was 96 KiB for each measure, with slopes 2.024/1.843/2.024 KiB/run. Thirty post-benchmark idle measurements had zero endpoint change in RSS, PSS and USS. The full artifact set passed independent 12/12 checks. The three-run smoke artifact set passed nine validation checks.

Cold/warm times are end-to-end run measurements, not isolated model loading or inference latency. Cold memory includes initialization of Python/native ML runtime resources, allocator behavior, the model and the first live run; it cannot be interpreted as model weights alone.

## 6. Matched resource comparison and visualization

The main comparison contains **180 repeated runs** from two fresh server processes, each using the same machine, fixed scenario and archive capacity. Baseline results aggregate three rules (30 runs each); PPO uses the same checkpoint for all 90 runs. Both produce 2,880 decisions and 5,760 events. Step counts differ because the adapter step semantics differ.

| Resource measure | Baselines (90) | PPO (90) |
|---|---:|---:|
| Initial RSS (MiB) | 515.301 | 515.352 |
| Final RSS (MiB) | 520.039 | 675.473 |
| Total RSS growth (MiB) | 4.738 | 160.121 |
| First-run RSS growth (MiB) | 0.406 | 156.309 |
| Remaining 89 runs RSS growth (MiB) | 4.332 | 3.813 |
| Post-capacity RSS growth (KiB) | 100 | 96 |
| Post-capacity RSS slope (KiB/run) | 3.113 | 2.024 |
| Post-capacity PSS slope (KiB/run) | 3.173 | 1.843 |
| Post-capacity USS slope (KiB/run) | 3.113 | 2.024 |
| Final threads / descriptors | 8 / 7 | 11 / 7 |
| Final active sessions / archive | 0 / 60 | 0 / 60 |

```mermaid
xychart-beta
    title "Resident memory: initial and final process measurements"
    x-axis ["Baseline initial", "Baseline final", "PPO initial", "PPO final"]
    y-axis "RSS (MiB)" 0 --> 750
    bar [515.301, 520.039, 515.352, 675.473]
```

```mermaid
xychart-beta
    title "RSS growth after the 60-run archive limit"
    x-axis ["Baseline", "PPO"]
    y-axis "Growth over runs 60-90 (KiB)" 0 --> 120
    bar [100, 96]
```

The post-capacity slope decreased substantially relative to archive-growth phases in both experiments. The PPO post-capacity slopes are approximately 35% (RSS/USS) and 42% (PSS) below the baseline slopes here; the absolute differences are small, process-level and workload-specific. They are not evidence of PPO scheduling superiority or a guarantee of zero native memory leaks. The bounded archive, Python allocator and first-use runtime overhead are relevant to interpretation. Longer and concurrent stress tests remain necessary.

### Generated output inventory

| Analysis | Distinct graphics | PNG files | SVG files | Statistics/reports | Total |
|---|---:|---:|---:|---:|---:|
| Baseline resources | 7 | 7 | 7 | 3 | 17 |
| PPO resources | 9 | 9 | 9 | 3 | 21 |
| Matched resource comparison | 7 | 7 | 7 | 4 | 18 |
| **Total** | **23** | **23** | **23** | **10** | **56** |

The figures and reports cover memory growth, archive pruning, plateau/phase behavior, execution time, cold-start versus warm-cache costs, stability of process resources and comparison across algorithms. The PPO figure stems are `archive_pruning`, `cold_start_memory`, `execution_time`, `makespan_stability`, `memory_growth`, `memory_plateau`, `post_benchmark_idle`, `resource_stability` and `warm_cache_growth`. Each has PNG and SVG versions in the experiment's `analysis/figures/` directory. The analysis also exports CSV and JSON statistics (for PPO, `execution_statistics.csv`, `memory_phase_statistics.csv`, `analysis_summary.json`). Numeric/export integrity and statistical file reproducibility checks passed; final figure-by-figure visual review for publication remains pending. Generated result files are local artifacts, not automatically included in a code commit.

## 7. Model registry and cache regression — 11.3.3.6.5 (C01–C09)

The targeted cache/registry pytest selection passed all 45 cases. Standalone stress experiments then exercised real MaskablePPO checkpoints through the CPU `ModelRegistry`. The real loader was wrapped to count calls; object identity was checked on cache hits, weak references and explicit garbage collection checked model object release, and SHA-256 verified that checkpoint files were unchanged.

The server was already stopped when a new live-monitor backup was attempted. Since monitoring is process-local, the 60 in-memory detailed records could not be fetched after shutdown. The saved full PPO benchmark remained intact: 90 CSV records, 60 archived summary records in `final_monitor.json`, and nine PNG plus nine SVG figures. These recovered artifacts are not a full backup of the lost live detail traces. The empty failed-backup directory was removed.

### Cache experiment ledger

| Experiment | Real loads | Cache hits | Released model objects | Final cached models | Outcome |
|---|---:|---:|---:|---:|---|
| Single model, 100 hits | 1 | 100 | 1 | 0 | Completed |
| Five models, 500 hits | 5 | 500 | 5 | 0 | Completed |
| Repeated lifecycle I, 30 cycles | 150 | 150 | 150 | 0 | Lifecycle CSV verified; post-idle export incomplete |
| Repeated lifecycle II, 30 cycles | 150 | 150 | 150 | 0 | Completed, corrected collection call |
| Refresh/invalidation | 10 | 10 | 10 | 0 | Completed, 15 checks passed |
| **Total** | **316** | **910** | **316** | **0 in each experiment** | |

Totals include both executions of the repeated lifecycle experiment because all 150 loads/releases in each were verified. The first lifecycle experiment did not complete its post-idle data collection; it is not an additional fully completed benchmark. Summing cache hits does not count scheduler predictions or independent RL scenarios.

### Single-model stress test

Artifact: `results/resource_benchmarks/model_cache_single_20261218T201423Z/summary.json`.

- One actual load of `protocol_seed42_50k`, 100 identical-object cache hits, no repeated disk load.
- Cold RSS: 495.441 → 646.113 MiB (+150.672 MiB). Warm growth: 4 KiB in RSS/PSS/USS.
- The registry retained the object after external references were removed; `clear_cache()` reduced cached count to zero and its weak reference expired.
- Cold load latency 1.214295 s; mean cache hit 0.223437 ms; cold/hit ratio approximately 5,434.6 on this run. These are registry-operation latencies, not inference speedup.
- RSS did not return to initial levels after clear; model release is an object-lifetime observation, not a guarantee that Python/native allocators immediately return pages to the OS.
- JSON serialization/readback passed.

### Multiple-model stress test

Artifact: `results/resource_benchmarks/model_cache_multiple_20261218T201601Z/`.

Five distinct registered checkpoints (`protocol_seed42_50k`, `protocol_seed42_10k`, `protocol_seed43_50k`, `protocol_seed44_50k`, `protocol_smoke_seed42`) were loaded exactly once each, then reused 500 times in total. All five were released and final cache count was zero; checkpoint digests remained unchanged. Initial RSS was 495.891 MiB, all-model-loaded RSS 647.770 MiB, final RSS 647.816 MiB. Warm growth was 48 KiB in RSS/PSS/USS. The first load accounted for approximately 150.36 MiB, whereas the four subsequent loads added approximately 1.51 MiB in the tested loading order. The mean cache-hit latency across the reported per-model means was approximately 0.162 ms.

### Repeated cache lifecycle stress tests

Each cycle loaded all five models, verified each cache hit, removed external references, cleared the registry and verified five expired weak references. The first execution (`model_cache_lifecycle_20261218T202422Z`) preserved 30 complete CSV rows and showed 664 KiB growth from first to last cleared cycle for RSS, PSS and USS. A wrong collection keyword interrupted the subsequent reporting; the corrected run used `sample_count` and produced a complete artifact set.

**Complete reference:** `results/resource_benchmarks/model_cache_lifecycle_20261218T203503Z/`.

| Metric | RSS | PSS | USS |
|---|---:|---:|---:|
| Initial (MiB) | 496.008 | 487.351 | 487.000 |
| First cleared cycle (MiB) | 647.980 | 639.229 | 638.844 |
| Final cleared cycle (MiB) | 648.691 | 639.970 | 639.574 |
| Growth across cleared cycles 1–30 (KiB) | 728 | 759 | 748 |
| Warm slope (KiB/cycle) | 14.016 | 14.239 | 14.154 |
| Final ten-cycle slope (KiB/cycle) | 8.533 | 8.582 | 8.533 |
| Final ten-cycle range (KiB) | 64 | 64 | 64 |
| Post-benchmark idle endpoint delta (MiB) | 0 | 0 | 0 |

All 30 cycles completed: 150 actual loads, 150 cache hits, 150 released model objects, zero final cached models. Execution time was 14.977 s before the post-idle observation period. Threads rose from 8 to 11 and file descriptors remained at 4 in this standalone process (not the Uvicorn server); swap was zero. Checkpoint integrity, CSV readback and JSON readback passed. PSS varied by 1 KiB in the 30 post-idle samples; RSS and USS were constant. The remaining positive slope is small in this finite test but is not zero.

### Registry refresh and cache invalidation (C09)

Artifact: `results/resource_benchmarks/model_cache_refresh_20261218T203759Z/summary.json`.

**Result: 15/15 checks passed.** The five real checkpoints were loaded once each and verified for identity on reuse. Registry refresh invalidated the entire cache without eagerly reloading or changing the model catalog. Four unowned objects were released, while one externally retained model correctly survived. Reloading produced five new cached instances; the retained old model was distinct from the new instance and released only after its external owner was removed. Final clear released the five reloaded objects. Checkpoint SHA-256 integrity and JSON readback passed.

| Phase | RSS (MiB) | PSS (MiB) | USS (MiB) |
|---|---:|---:|---:|
| Initial | 495.723 | 487.102 | 486.742 |
| All five loaded | 647.523 | 638.813 | 638.422 |
| After refresh | 647.527 | 638.817 | 638.426 |
| After reload | 648.219 | 639.509 | 639.117 |
| Final clear | 648.219 | 639.510 | 639.117 |

Actual loads: 10; cache hits: 10; released models: 10; final cache: 0. Threads stabilized at 11, descriptors stayed at 4. This validates registry ownership and refresh behavior in a standalone process; it does not establish safety of refreshing during a concurrently active live run.

```mermaid
xychart-beta
    title "Verified cache operations across stress experiments"
    x-axis ["Single", "Five models", "Lifecycle I", "Lifecycle II", "Refresh"]
    y-axis "Operations" 0 --> 550
    bar [1, 5, 150, 150, 10]
    bar [100, 500, 150, 150, 10]
    line [1, 5, 150, 150, 10]
```

Bars in order: actual loads and cache hits; line: released objects (same count as loads).

## 8. Quality gate, repository state and reproduction

| Latest check | Result |
|---|---|
| Full Python suite | 915 passed in 49.76 s |
| Resource monitor tests | 46 passed (approximately 0.13–0.17 s in targeted runs) |
| Cache-focused selection | 45 passed, 870 deselected |
| Test collection | 915 collected |
| Ruff | All checks passed |
| Python compilation | Passed |
| JavaScript syntax | Passed |
| Dependency integrity | No broken requirements |
| Staged whitespace check | Passed |

Last confirmed remote commit is `94bb3fe` on `main`. The nine resource-benchmark/test files were staged at the development checkpoint (4,927 insertions before the README update). This documentation does not assert that the later resource tools or this README have been committed or pushed. Verify Git after installing this updated README. The cache stress scripts were executed interactively; permanent cache benchmark and comparison modules are planned, not yet listed as implemented. The new runner/analysis tools were exercised through integration runs and artifact checks; the 46 new automated cases specifically cover the resource monitor. Raw generated data, figures, models and backups should be retained separately; do not indiscriminately add ignored output or credentials to Git.

Run the static and automated validation in the tested environment:

```bash
cd ~/Projects/FactorySchedulingAI
source .venv-cuda-test/bin/activate

ruff check .
python -m compileall -q factory_sim/ baselines/ rl_env/ agents/ experiments/ bridge/ tests/
node --check bridge/dashboard/dashboard.js
python -m pip check
python -m pytest tests/test_resource_monitor.py -q --strict-markers --tb=short
python -m pytest tests/test_bridge_*.py -q --strict-markers --tb=short
python -m pytest tests/ -k "cache or registry or model_reuse or model_identity or shared_model" -v --strict-markers --tb=short
python -m pytest -q --strict-markers --tb=short
git diff --check
git diff --cached --check
```

For real-server resource reproduction, stop Unity Play Mode and any other client, back up a nonempty monitor *before* shutting down, and start a fresh server for each cold-start experiment. No new package installation is required in the validated environment.

```bash
# Terminal 1 (keep running)
python -m uvicorn bridge.server:app --host 127.0.0.1 --port 8000 --log-level info

# Terminal 2 (same project and virtual environment)
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/api/v1/monitor
pgrep -af '^python -m uvicorn bridge.server:app'
# Confirm exactly one server PID and a fresh empty monitor before setting SERVER_PID.

python -m experiments.resource_benchmarks.benchmark_baselines --help
python -m experiments.resource_benchmarks.benchmark_ppo --help
python -m experiments.resource_benchmarks.analyze_resources --help
python -m experiments.resource_benchmarks.analyze_ppo_resources --help
python -m experiments.resource_benchmarks.compare_resources --help

# Example short PPO experiment from a fresh server:
export SERVER_PID=$(pgrep -f '^python -m uvicorn bridge.server:app')
python -m experiments.resource_benchmarks.benchmark_ppo \
    --pid "$SERVER_PID" --repeats 3 --settle-seconds 0.2
```

Use the module help for the current full benchmark/analysis flags and record the selected scenario, checkpoint checksum, output directory, metadata, resource samples and summary. For a matched 90-run comparison use separate fresh server lifespans and identical scenario, speed, archive and settle settings. Do not reset the process in the middle of a warm-cache experiment. The saved experiments use the actual local checkpoints, which must be present to reproduce them.

## 9. Current engineering roadmap and next session

The **final resource regression** consists of seven main subphases; four are complete (4/7 = 57.1% by local subphase count), cache regression is in progress, and two are pending. Within the cache regression, C01–C09 are complete (9/13 = 69.2% by local checklist count). These percentages are not estimates of overall research completion or remaining effort.

| Engineering phase | Status |
|---|---|
| 11.1–11.2 Project health, architecture/protocol audit | Completed |
| 11.3.1–11.3.2 Lifecycle, disconnect/reset/stop | Completed |
| 11.3.3.1–11.3.3.4 Ownership, adapter/controller cleanup, failure handling | Completed |
| 11.3.3.5.1–11.3.3.5.5 Server ownership, WebSocket/async cleanup, lifespan and real-resource failure integration | Completed |
| 11.3.3.5.6 Final server regression | Completed for tested scope |
| 11.3.3.6.1 Idle resource measurements | Completed |
| 11.3.3.6.2 Resource benchmark infrastructure | Completed |
| 11.3.3.6.3 Baseline resource regression and analysis | Completed |
| 11.3.3.6.4 PPO resource regression and matched resource comparison | Completed |
| **11.3.3.6.5 Model cache regression** | **In progress — C09 completed; C10 next** |
| 11.3.3.6.6 Concurrent real-resource regression | Pending |
| 11.3.3.6.7 Final resource acceptance | Pending |
| 11.3.4 Deterministic speed independence | Pending |
| 11.3.5 Final lifecycle regression | Pending |
| 11.4 Advanced live telemetry | Pending |
| 11.5 Advanced dashboard analytics | Pending |
| 11.6 Persistent experiment repository | Pending |
| 11.7 Unity/dashboard synchronization | Pending |
| 11.8 End-to-end integration | Pending |
| 11.9 Documentation and release validation | Pending |

### Historical planned next step — December 19, 2026

**11.3.3.6.5 / C10 — Comparative Cache Analysis**

1. Locate the five experiment directories in the cache ledger; validate existing metadata, CSV/JSON integrity, model digests and operation counts. Treat lifecycle I as partial evidence rather than fabricating its missing idle measurements.
2. Consolidate cold-start memory, warm-cache memory and hit latency, repeated lifecycle slopes, refresh and external ownership results. Keep standalone process and Uvicorn measurements separate.
3. Produce comparative cache statistic tables, figures (PNG/SVG) and a machine-readable summary; check their actual numerical and visual consistency.
4. Then plan reusable `benchmark_model_cache.py` and `analyze_model_cache.py` modules and targeted tests; close C11–C13, including the final cache regression and artifact validation. These filenames and sequence are proposed, not existing implementations.
5. Continue with concurrent real-resource regression (multiple simultaneous sessions and shared model ownership), final resource acceptance, then deterministic speed independence (test matched outputs across playback speeds).

Avoid rerunning all prior benchmarks solely because the live server was restarted; the saved evidence remains usable. Reproduce only missing or suspect measurements. Keep a Git and artifact checkpoint before progressing to the next development phase.

## 10. Academic requirements and completion boundaries

> Historical December 18 acceptance matrix; the current nominal comparison and remaining priorities are updated in Section 8.1.

The current engineering system supports a functioning discrete-event scheduler, fixed-size masked RL, live Unity visualization and read-only web analytics. The course's AI-based factory production scheduling game/project still requires final academic and delivery acceptance beyond this working prototype. The requirement matrix below follows the supplied Fall 2026 course brief, `AI-Base Factory Product Scheduling Game Projesi.pdf` (common requirements and Project 3, printed pages 2–3, 9–10 and 21).

### Game AI Connection

The factory is the interactive game world: jobs, machine compatibility, machine state, time, setup, due dates and disturbances define the agent's environment. The MaskablePPO dispatch agent observes the factory state, masks invalid job–machine actions, chooses a feasible assignment, and changes the environment by dispatching that operation. Simulation events and the scheduling reward provide feedback for the next decision. This is an adaptive state–action–feedback loop analogous to a game AI agent selecting actions in a changing world. FIFO, SPT and EDD provide non-learning policy alternatives for identical scenarios. Unity renders the resulting shop-floor state and allows lifecycle and scenario control; the browser exposes decision/event traces and statistics. The new resource benchmarks evaluate operational stability of that game-AI integration, not the quality of its learned policy.

### Research questions

- **RQ1:** Does an RL dispatch policy reduce total tardiness and makespan relative to FIFO, EDD and SPT under dynamic job arrivals and disruption?
- **RQ2:** How does each tardiness, setup and utilization reward component affect the learned policy's behavior?

The final experiments must directly address both questions. The current reward combines elapsed time and newly completed job tardiness; explicit setup/utilization reward variants and their ablation comparisons are still required. Final paper conclusions must reflect the measured scheduling outcomes, including underperformance and limitations.

### Acceptance matrix

| Deliverable or requirement | Current state | Remaining work |
|---|---|---|
| Manufacturing model, arrivals, setup, breakdown and uncertainty | Implemented/tested | Final experimental condition coverage and interpretation |
| Classical FIFO, SPT, EDD | Implemented, evaluated including 10×3, 25×3, 50×3 | Extend to required larger factory scenarios |
| Factory scale of at least 5 machines and 50 jobs; high load at 100+ jobs | Not yet demonstrated for matched PPO and baselines | Design and verify larger/variable-size policy and scenarios; handle current job-count limit before exceeding it |
| Three workload and due-date tightness levels | Infrastructure available; final matrix pending | Define matched configuration grid and report each level |
| Masked RL / PPO | Working training, inference and compatibility validation | Final trained policy selection and optimization; current checkpoints restricted to 10×3 |
| Scientific comparison on matched scenarios | Preliminary 30-seed and held-out imitation experiments documented | Final PPO checkpoints evaluated on frozen held-out instances: at least 30 test episodes/instances for RL and at least 10 independent random seeds per stochastic configuration, without test-driven tuning |
| Reward ablation and robustness | Reward and robustness features implemented | Ablation of tardiness/setup/utilization objectives; unseen breakdown and job-mix tests; failure analysis |
| Research questions and statistics | Paired analysis methodology and preliminary results available | Answer RQ1/RQ2 with final evidence, effect sizes, uncertainty and limitations |
| Live controls and real-time game/AI connection | Unity Live and browser demonstrated; 10 protocol commands available | Formal speed-independence at 1×/2×/4×, start/pause/resume/reset/step acceptance, three selectable UI load levels and robust synchronization |
| Live KPI and scheduling inspection | Final KPIs, decision/event display, Gantt, action masks, reward graphs demonstrated | Four required live KPIs throughout runs, explicit setup/idle metrics, machine/job inspection and RL state/action/target reporting |
| UI, scene and graphics | Working live/replay prototype | Final industrial visuals, idle/working/setup/failure indicators, disruption/urgent-order notifications, camera pan/zoom or orbit, performance at 1280×720 and approximately 30 FPS |
| Export and reproducibility | CSV/JSON export, benchmark data and analysis scripts validated | Persistent run store, matched scientific exports, dependency lock, clean-environment release reproduction |
| Standalone game delivery | Pending | Unity Linux player build and execution, assets/licenses, final project/game-AI connection documentation |
| Academic presentation and paper | Preliminary documentation and figures available | Final paper, 3–5-minute demo video, 10–12-minute presentation and live demo |

The course brief requires two classical baselines (FIFO plus EDD or SPT), the RL state–action loop, reward ablation, an interactive deliverable, reproducible scientific comparisons and a matching paper. This project already implements all three classical rules. The final deliverable must still provide training curves and separate test results, disruption/ablation evidence, exported configs/data and the graphics generation code corresponding to the paper's figures. The brief specifies grade caps of 49/100 if the required AI or interactive/UI gate is unmet, 69/100 if experimental comparison/reproducibility is seriously incomplete, and 59/100 for a scientific paper with seriously incomplete research question, fair baseline, controlled protocol or result analysis. These are rubric rules, not predictions of the project's grade.

The previous Phase 10.7 held-out results concern SPT imitation checkpoints **before the first PPO update**, not proof that the trained PPO policy beats SPT. The fixed-seed resource runs establish engineering behavior and are not additional held-out scientific episodes. Test counts, resource measurements and checklist progress cannot justify an overall project completion percentage.

## 11. Open technical risks and constraints

- Model object release was observed for all tracked objects in the cache tests. Process RSS can remain high after clear. Long-duration/native memory and GPU memory leaks are not ruled out; small positive warm slopes remain measurable. Concurrent resource regression is still pending.
- The endpoint cleanup path that may mask a primary session exception when monitor disconnection also fails remains a review item. Previous targeted injected-failure tests passed; exhaustive combined failure/backpressure/security validation is outside the completed scope.
- Browser exports were manually checked, but exact export/API cross-check automation and final publication-figure visual review remain pending.
- Monitor state is bounded and in-process (history 60, trace 20,000); restart destroys live history. Archive backups and generated benchmark files must be saved before stopping the process if required.
- PPO compatibility is currently limited to 10×3; larger baseline runs do not establish scaled-policy performance. Final scientific training, reward ablation and held-out evaluation are separate from resource regression.
- Single-worker loopback development is the tested server configuration. The service is unauthenticated, not a production industrial control system. Unity compilation, 30 FPS target and standalone build acceptance remain open.
- No later resource benchmark Git publication or exact final release status is asserted until local Git verification.

---

# Development Update — December 17–18, 2026

> Historical session snapshot. Pending items and test counts below describe this date; the definitive current delivery status is in Sections 8.1, 10 and 11.1.

> Historical checkpoint ending with real-resource failure integration, before the subsequent final server and resource regression. Original test counts, roadmap state and next-session statements are retained for traceability. See the [current checkpoint](#development-update--december-18-2026-final-server-and-resource-regression) above. The research roadmap uses Phase 11 for manufacturing robustness; the separate engineering workstream uses Phase 11 for live integration and hardening (Phase 12 in the consolidated roadmap).

## 1. Executive summary

The development session focused on lifecycle consistency, resource ownership, asynchronous task cleanup and exception safety in the live Python bridge. The post-dashboard baseline of 697 passing tests was verified and expanded to 869, including 17 real resource failure integration cases added on December 18. No scheduling algorithm, reward function, scenario generator or trained PPO weights were redesigned during this session.

| Indicator | Verified checkpoint |
|---|---:|
| Initial passing tests | 697 |
| Current passing tests | 869 |
| Additional test cases | 172 |
| Test count growth | 24.68% |
| Corrected production issues | 6 |
| New test modules | 10 |
| Full suite duration | 47.97 s |

Test count growth is not measured code coverage.

## 2. Architecture and lifecycle audit

Reviewed the WebSocket protocol, controller, monitor, scheduler adapters, model registry, browser dashboard and Unity client structure. Python remains authoritative for simulation timestamps, decisions, events and final KPIs. Each WebSocket session owns its controller and simulation resources; the application owns the shared lazy CPU PPO model cache. The browser is a read-only observer.

Archived runs now follow a consistent lifecycle contract:

| Event | Archived status | End reason |
|---|---|---|
| Normal completion | completed | completed |
| Manual stop | stopped | stopped |
| Active reset | stopped | reset |
| Active disconnection | stopped | disconnected |
| Simulation failure | error | error |

Interrupted archived runs are terminal and inactive; completed metrics and recorded traces are preserved. Historical readiness fields are snapshots rather than an indication that a disconnected run can resume.

## 3. Production corrections

| Issue | Module | Correction |
|---|---|---|
| Lifecycle consistency | `bridge/monitor.py` | Normalize active archived runs after reset/disconnect |
| BRIDGE-PPO-001 | `bridge/adapters/ppo.py` | Preserve primary initialization and secondary cleanup error information |
| BRIDGE-REG-001 | `bridge/model_registry.py` | Preserve validation and cleanup error information; do not cache failed validations |
| BRIDGE-SRV-001 | `bridge/server.py` | Attempt controller cleanup even when monitor disconnection fails |
| BRIDGE-SRV-002 | `bridge/server.py` | Protect controller cleanup when monitor connection fails |
| BRIDGE-SRV-003 | `bridge/server.py` | Protect model cache cleanup during partial application startup failure |

All six corrections are covered by regression tests. A cleanup attempt is not a guarantee that a failing cleanup operation succeeds. Primary exception masking during monitor cleanup remains under investigation.

## 4. Resource ownership and validation

| Area | Validated behavior |
|---|---|
| Adapters | Engine, PPO environment and observation reference release; repeated runs; isolation |
| Controller | Reset, close, reconfiguration, initialization and step failures, truncation and recovery |
| WebSocket | Idle/running/paused disconnect, repeated connections, independent sessions |
| Async tasks | Receive cancellation and completion, receive/command/tick/send exceptions, concurrent session isolation |
| Model registry | Temporary environment cleanup, failed validation, cache reuse and invalidation |
| Application lifespan | Startup, shutdown, multiple cached models, repeated lifespans, exception cleanup and restart isolation |
| Server failure injection | Monitor connection/disconnection and partial startup failures; cleanup and recovery paths |

Weak references and explicit garbage collection validate tracked Python object lifetimes. Shared PPO models are intentionally retained across individual runs and released from the cache at application shutdown. Async tests use controlled transports and verify pending receive tasks within the event loop; debug mode and RuntimeWarning-as-error checks also passed.

## 5. Test suite evolution

| Milestone | Passing tests | Added |
|---|---:|---:|
| Post-dashboard baseline | 697 | — |
| Run lifecycle consistency | 706 | 9 |
| Lifecycle integration | 717 | 11 |
| Adapter resource cleanup | 733 | 16 |
| Controller resource cleanup | 762 | 29 |
| Failure injection | 781 | 19 |
| Truncation and registry validation | 797 | 16 |
| WebSocket resource cleanup | 815 | 18 |
| Async task cleanup | 826 | 11 |
| Application lifespan | 838 | 12 |
| Server exception hardening | 852 | 14 |
| Real resource failure integration | 869 | 17 |
| **Total** | **869** | **172** |

```mermaid
xychart-beta
    title "Bridge hardening — verified test suite growth"
    x-axis ["Start", "Lifecycle", "Integration", "Adapter", "Controller", "Failure", "Registry", "WebSocket", "Async", "Lifespan", "Server", "Real failures"]
    y-axis "Passing tests" 0 --> 900
    line [697, 706, 717, 733, 762, 781, 797, 815, 826, 838, 852, 869]
```

### New regression modules

| File | Test cases |
|---|---:|
| `tests/test_bridge_run_lifecycle.py` | 9 |
| `tests/test_bridge_lifecycle_integration.py` | 11 |
| `tests/test_bridge_resource_cleanup.py` | 16 |
| `tests/test_bridge_controller_cleanup.py` | 29 |
| `tests/test_bridge_failure_cleanup.py` | 32 |
| `tests/test_bridge_websocket_cleanup.py` | 18 |
| `tests/test_bridge_async_cleanup.py` | 11 |
| `tests/test_bridge_server_lifespan.py` | 12 |
| `tests/test_bridge_server_failure.py` | 14 |
| `tests/test_bridge_server_resource_failure.py` | 17 |

The existing `tests/test_bridge_model_registry.py` was extended by three cases (25 to 28), bringing the total increase to 172 including the latest integration module.

## 6. Scheduling regression consistency

Existing automatic completion reference scenarios continued to pass:

| Scheduler | Reference makespan | Status |
|---|---:|---|
| FIFO | 87.98 | Passed |
| SPT | 76.25 | Passed |
| EDD | 82.98 | Passed |
| MaskablePPO (`protocol_seed42_50k`) | 97.25 | Passed |

Controller–adapter equivalence, decision/event stream consistency, scaled baseline execution and real PPO inference regression tests passed. Real-model equivalence covers three checkpoints, three scenario seeds (42, 123, 2026), and Standard/Combined conditions (18 configurations). These are software regression results, not new scientific benchmark estimates or evidence of PPO superiority. Historical held-out and interactive experiment results are retained below.

## 7. Quality gate and reproduction

```bash
cd ~/Projects/FactorySchedulingAI
source .venv-cuda-test/bin/activate

ruff check . && \
python -m compileall -q bridge/ tests/ && \
python -m pip check && \
node --check bridge/dashboard/dashboard.js && \
python -m pytest -q && \
git diff --check
```

| Check | Result |
|---|---|
| Ruff | Passed |
| Python compilation | Passed |
| Dependency integrity | No broken requirements |
| Dashboard JavaScript syntax | Passed at preceding checkpoint |
| Full pytest suite | 869 passed in 47.97 s |
| Real resource failure stability | 17/17 passed in each of three runs |
| Git whitespace validation | Passed |

Real-model tests require the local trained checkpoints. Review actual test output and skips when reproducing on a different machine.

## 8. Engineering workstream roadmap

| Engineering phase | Status |
|---|---|
| 11.1 Project health check | Completed |
| 11.2 Architecture and protocol audit | Completed |
| 11.3.1 Run lifecycle consistency | Completed |
| 11.3.2 Disconnect, reset and stop | Completed |
| 11.3.3.1 Resource ownership audit | Completed |
| 11.3.3.2 Adapter cleanup | Completed |
| 11.3.3.3 Controller cleanup | Completed |
| 11.3.3.4 Failure and exception cleanup | Completed |
| 11.3.3.5.1 Server ownership audit | Completed |
| 11.3.3.5.2 WebSocket cleanup | Completed |
| 11.3.3.5.3 Async task cleanup | Completed |
| 11.3.3.5.4 Server lifespan and cache | Completed |
| 11.3.3.5.5 Server failure injection and recovery | In progress |
| 11.3.3.5.5.6.1 Real resource integration source audit | Completed |
| 11.3.3.5.5.6.2 Real resource failure integration tests | Completed |
| 11.3.3.5.6 Final server regression | Next |
| 11.3.3.6 Final resource regression | Pending |
| 11.3.4 Deterministic speed independence | Pending |
| 11.3.5 Final lifecycle regression | Pending |
| 11.4 Advanced real-time telemetry | Pending |
| 11.5 Advanced dashboard analytics | Pending |
| 11.6 Persistent experiment repository | Pending |
| 11.7 Unity and dashboard synchronization | Pending |
| 11.8 End-to-end integration testing | Pending |
| 11.9 Documentation and release validation | Pending |

## 9. Real resource failure integration — December 18, 2026

**Engineering phase 11.3.3.5.5.6.2: Completed.**

Added `tests/test_bridge_server_resource_failure.py` with 17 integration cases using the FastAPI WebSocket test interface and real scheduling resources. Failure injection targets selected operations rather than replacing the entire scheduling stack with fake adapters. No production source changes were required for this increment.

| Group | Scope | Passing cases |
|---|---|---:|
| A | FIFO, SPT and EDD runner initialization and step failures | 6 |
| B | PPO environment reset, model inference, environment step and cleanup failures | 4 |
| C | Recovery, automatic tick failure, monitor consistency, repeated failure cycles, concurrent isolation and shared model cache preservation | 7 |
| **Total** | | **17** |

The tests exercise structured failure responses, terminal ERROR state, release of tracked simulation resources, preservation of primary and secondary exception information, recovery on the same connection, archived run consistency and isolation of healthy sessions. Shared PPO models are retained intentionally by the application cache. The repeated-cycle case exercises all four schedulers.

### Final validation

| Check | Result |
|---|---|
| Full collection | 869 tests in 2.36 s |
| Full regression | 869 passed in 47.97 s |
| Ruff | All checks passed |
| Full Python compilation | Passed |
| Dependency integrity | No broken requirements found |
| Git whitespace checks | Passed, including new test file |

| Stability run | Passed | Duration |
|---|---:|---:|
| 1 | 17/17 | 9.15 s |
| 2 | 17/17 | 9.30 s |
| 3 | 17/17 | 9.12 s |
| **Total** | **51/51** | **27.57 s** |

Mean stability-run duration: 9.19 s. No failures were observed in these three runs. These results do not establish exhaustive race-freedom or native memory leak elimination.

```mermaid
xychart-beta
    title "Real resource failure integration - stability runs"
    x-axis ["Run 1", "Run 2", "Run 3"]
    y-axis "Duration (seconds)" 0 --> 12
    bar [9.15, 9.30, 9.12]
```

### Reproduction

```bash
python -m pytest tests/test_bridge_server_resource_failure.py -v --tb=long
ruff check .
python -m compileall -q factory_sim/ baselines/ rl_env/ agents/ experiments/ bridge/ tests/
python -m pip check
python -m pytest -q --tb=short
for run in 1 2 3; do
    python -m pytest tests/test_bridge_server_resource_failure.py -q --tb=short || break
done
git diff --check
```

The local validation was performed on branch `main`, based on commit `c50bc07` (`fix(bridge): harden lifecycle, resource cleanup and exception safety`). At validation time the new test module was untracked and the existing tracked files were unchanged. Publication is a separate step.

### Historical next engineering checkpoint

At this checkpoint the next scheduled task was **11.3.3.5.6 — Final server regression** (subsequently completed; see current update). Consolidate server acceptance and review remaining failure paths before closing the resource-hardening workstream. Then proceed to 11.3.3.6 final resource regression and 11.3.4 deterministic speed independence. The successful full Python regression does not replace these separate acceptance tasks or real Unity/network validation.

## 10. Remaining limitations

- Python reference and async task tests do not establish exhaustive native RAM or GPU memory leak elimination.
- Actual Uvicorn process shutdown and deterministic equivalence across playback speeds require further validation.
- Monitor history remains bounded, process-local and in-memory; persistence and advanced live KPI telemetry are planned.
- Unity industrial visualization, compilation/runtime acceptance and standalone build require separate local verification.
- Matched-checkpoint live exports, final statistical interpretation and clean-environment reproducibility remain research/delivery tasks.
- Git commit and remote publication must be verified separately; this documentation records the tested local checkpoint.

---

# Development Update — December 15, 2026

> Historical session snapshot. Pending items and test counts below describe this date; the definitive current delivery status is in Sections 8.1, 10 and 11.1.

> Historical checkpoint for December 15. Original test counts, results and pending tasks are retained as recorded on that date. See the [latest December 18 update](#development-update--december-18-2026-final-server-and-resource-regression) for the December 18 engineering status; see Section 8.1 for the latest academic checkpoint.

## 1. Executive summary and delivery status

The project has progressed from a tested Python scheduling controller to an interactive Python–Unity–browser system. The discrete-event simulator remains the authoritative source of scheduling decisions, timestamps and final performance metrics. Unity controls and visualizes the live run; the browser observes that same run without executing a second scheduler.

| Milestone | Status at the end of December 15 |
|---|---|
| Python domain models, SimPy engine and manufacturing robustness | Implemented and previously tested |
| FIFO, SPT, EDD and MaskablePPO integration | Implemented and tested |
| Incremental runner, decision tracking, deadlock detection, adapter equivalence | Implemented and tested |
| FastAPI WebSocket lifecycle and automatic event streaming | Implemented; 31 server tests passed |
| Live Unity C# client and FactoryLive scene | Implemented; Standard SPT and PPO visibly completed in the Unity Editor |
| Offline FactoryReplay scene | Preserved as a separate replay mode |
| Real-time browser analytics dashboard | Implemented; live runs and CSV/JSON exports exercised on the local machine |
| Standard and Combined scenarios, all four scheduling algorithms | Eight comparison rows exported and reviewed; PPO checkpoint consistency issue identified |
| Industrial CNC-style factory redesign, Unity Gantt and comparison analytics | Patch prepared; application, Unity compilation and runtime verification pending |
| Linux standalone live player | Build tooling prepared in the industrial patch; build and execution pending |
| Final scientific comparison | Prior multi-seed/held-out research retained; consistent live robustness evaluation and interpretation pending |
| Final delivery documentation | Updated through December 15; clean-install and final release verification pending |

**Latest user-confirmed full Python test suite: 686 passed in 16.09 seconds, with zero failures and zero skips reported.** The dashboard patch introduces 11 additional parameterized test cases; the anticipated total is 697 if the rest of the suite is unchanged. That total has not yet been confirmed by a complete local run and is not a verified passing result.

## 2. Current system architecture

```mermaid
flowchart LR
    U["Unity 6 / C# — FactoryLive"] <-->|"WebSocket protocol 1.0"| W["FastAPI / Uvicorn"]
    W <--> C["SimulationController — per connection"]
    C --> F["SchedulerAdapterFactory"]
    F --> B["BaselineAdapter: FIFO, SPT, EDD"]
    F --> P["PPOAdapter: MaskablePPO"]
    B --> R["Incremental SchedulingRunner"]
    P --> G["Gymnasium FactoryEnv"]
    M["ModelRegistry — lazy CPU model cache"] --> P
    R --> S["SimPy factory simulation"]
    G --> S
    C --> W
    W --> H["LiveMonitor — state, decisions, events, metrics"]
    H --> A["Read-only monitor HTTP API"]
    A --> D["Browser dashboard: charts, history, CSV/JSON"]
```

The system has three complementary layers:

1. **Research and simulation:** Python / SimPy, baseline dispatch rules, Gymnasium and MaskablePPO. This layer performs the actual computation and provides reproducible results.
2. **Interactive visualization:** Unity 6.3 LTS (6000.3.27f2), using C# and the live WebSocket protocol. The user configures the factory, selects an algorithm and operates the simulation lifecycle.
3. **Observation and reporting:** FastAPI monitor endpoints and a local HTML/CSS/JavaScript analytics interface. No second scheduler, duplicate simulation, external chart CDN or additional frontend framework is required.

### Main files added or changed during this session

| File / module | Role |
|---|---|
| `bridge/server.py` | Real controller routing, asynchronous simulation steps, live WebSocket messages and dashboard HTTP routes |
| `tests/test_bridge_server.py` | WebSocket lifecycle, completion, isolation, invalid transition, model recovery and robustness tests |
| `bridge/monitor.py` | Run capture, session state, bounded in-memory history and trace samples |
| `bridge/dashboard/index.html`, `dashboard.css`, `dashboard.js` | Local read-only dashboard, charts, run comparison and downloads |
| `bridge/dashboard/README.md` | Dashboard usage, API and limitations |
| `tests/test_bridge_monitor.py` | Monitor consistency, isolation, read-only behavior and retention tests |
| `unity-client/Assets/Scripts/BridgeMessageModels.cs` | C# protocol payloads and message models |
| `unity-client/Assets/Scripts/BridgeWebSocketClient.cs` | Desktop WebSocket communication |
| `unity-client/Assets/Scripts/LiveSimulationController.cs` | Unity connection, commands and message handling |
| `unity-client/Assets/Scripts/LiveFactoryView.cs` | Live machine and workpiece visualization |
| `unity-client/Assets/Scripts/LiveSimulationDashboard.cs` | In-game control center, agent inspection and final KPIs |
| `unity-client/Assets/Editor/FactoryLiveSceneBuilder.cs` | Create/open live scene and editor utilities |
| `unity-client/Assets/Scripts/FactoryReplayView.cs` | Replay initialization limited to the replay scene |
| `unity-client/LIVE_SETUP.md` | Unity launch, controls, validation and local demo instructions |

The industrial patch additionally introduces `LiveRunAnalytics.cs` and its Unity metadata, and extends the live scene builder, protocol models, factory view, controller, dashboard and setup guide. These industrial changes are a prepared next-step patch, not part of the confirmed running Unity version.

## 3. Live Python WebSocket bridge

The temporary bridge state and command placeholders were replaced with real integration of `SimulationController`, `SchedulerAdapterFactory` and `ModelRegistry`.

- Real session initialization and configuration for all four schedulers.
- Asynchronous execution with automatic stepping while running.
- Pause, resume, paused single-step, stop, reset, state retrieval and speed control.
- Structured errors with protocol version and request ID handling; recovery from invalid commands and failed model loading.
- Independently isolated simulation state and run IDs per WebSocket session.
- Scheduling decisions, machine events, simulation state and final KPI streaming.
- Cleanup when clients disconnect; shared lazy PPO model registry.
- Standard and industrial robustness scenarios supported by the existing simulation engine.

### Local endpoints and protocol

| Endpoint | Purpose |
|---|---|
| `http://127.0.0.1:8000/` | JSON service status (not the dashboard) |
| `http://127.0.0.1:8000/health` | Health check |
| `http://127.0.0.1:8000/api/v1/capabilities` | Protocol, scheduler support, feature flags, available commands and models |
| `ws://127.0.0.1:8000/ws` | WebSocket command and event channel |
| `http://127.0.0.1:8000/dashboard` | Live browser analytics |
| `http://127.0.0.1:8000/api/v1/monitor` | Connected sessions and captured run summaries |
| `http://127.0.0.1:8000/api/v1/monitor/runs/{run_id}` | Detailed state, metrics, events, decisions and samples for a run |

Protocol version: **1.0**. Commands: `ping`, `configure`, `start`, `pause`, `resume`, `step`, `stop`, `reset`, `get_state`, `set_speed`.

The stream includes `connected`, `pong`, `configured`, `ack`, `state_update`, `agent_decision`, `machine_event`, `kpi_update`, `run_completed` and `error` messages. A capability-level `simulation_ready: false` on startup is normal before a client starts a simulation; `live_simulation_supported: true` confirms live mode is supported.

Playback cadence is based on a **0.5-second base interval** divided by the requested speed multiplier (0.1–20). Actual delivery also depends on scheduling and inference latency. This is adapter-step pacing, not a fixed mapping between simulated time and wall-clock time. Baselines and PPO may use different numbers of steps for the same number of operations; step count and playback duration are not scheduling-quality metrics.

### Model discovery

The live server reported five available MaskablePPO checkpoints, each for the current fixed 10-job / 3-machine model architecture:

| Model ID | Model seed | Requested training steps | Actual training steps | Best checkpoint step |
|---|---:|---:|---:|---:|
| `protocol_seed42_10k` | 42 | 10,000 | 10,240 | 4,096 |
| `protocol_seed42_50k` | 42 | 50,000 | 50,176 | 4,096 |
| `protocol_seed43_50k` | 43 | 50,000 | 50,176 | 22,528 |
| `protocol_seed44_50k` | 44 | 50,000 | 50,176 | 16,384 |
| `protocol_smoke_seed42` | 42 | 1,024 | 1,024 | 1,024 |

The requested training budget and the selected best checkpoint step are distinct. The scenario seed is also distinct from the PPO model training seed. The bridge can use CPU inference with trained local checkpoint files, without retraining a model for each run.

## 4. Unity live integration

Unity Hub opens the existing project folder `unity-client/`; it is not an importable Unity package. The FactoryLive scene is created or opened from the `FactorySchedulingAI` editor menu.

The Unity control center supports:

- Connect, disconnect and ping the Python backend.
- PPO, FIFO, SPT and EDD selection; model checkpoint selection for PPO.
- Scenario seed, job and machine count.
- Machine breakdown, processing time uncertainty and sequence-dependent setup toggles.
- Configure, start, pause, resume, step, stop, reset, get state and apply speed.
- Machine operational states: idle, processing, setup and down.
- Symbolic job pallets and factory floor visualization.
- Latest scheduling decision: job, operation, selected machine and simulation timestamp.
- PPO inspection: action index, valid action count, action mask, observation size, reward and cumulative reward.
- Decision and event counters, final performance metrics and recent event history.

Two Unity-specific problems were identified and addressed during integration:

1. The minimal Unity project initially lacked the audio module, causing CS1069 for `AudioListener` in the new live factory view. The unnecessary audio listener usage was removed; Unity subsequently opened without the reported compilation error.
2. The offline replay bootstrap originally ran after every scene load, unintentionally creating the replay visualization alongside FactoryLive. The bootstrap was restricted to the FactoryReplay scene, separating offline replay from live mode.

Unity Editor screenshots confirmed `COMPLETED` for the SPT and 50k PPO reference runs, with visible final machine states and agent information. The simulation and metrics match the Python bridge reference values. All completed pallets appear green. The visual workpieces are symbolic and do not implement physical material transport or exact inventory/release tracking.

## 5. Web dashboard and scientific reporting

The browser initially returned the root API's JSON status. Rather than replacing that API, a dedicated local dashboard was added at `/dashboard`. It observes the same server-owned run that Unity controls.

### Real-time visualizations and reporting features

- Connection/session and selected run status, simulated time, steps, decision and event counts.
- Machine Gantt timeline for processing, setup and breakdown/repair intervals, including interrupted and resumed activity.
- Decision/event progress series and PPO cumulative reward chart.
- Latest agent decision, action mask, observation size and immediate reward.
- Event type distribution and recent event history.
- Makespan, mean flow time, total tardiness, mean tardiness and overall machine utilization.
- Final utilization by machine and job completion-time visualization.
- Five comparative KPI charts for the same scenario and seed.
- Run history, selected-run view and follow-latest option.
- CSV export of comparison results and detailed JSON export for the selected run.

The browser requests monitor state every approximately 500 ms after the previous request completes; detailed trace data are refreshed on revision changes. This is near-real-time observation via HTTP polling, not an additional WebSocket scheduler. Final KPI values are obtained from Python, not estimated from charts. The observer must not advance a paused run.

The monitor groups comparable runs by equivalent scenario configuration (all scenario settings except scenario ID). The default is the newest completed run per scheduling algorithm; a selected completed run may replace its own algorithm's comparison slot. Model ID and deterministic prediction mode are displayed. These comparisons report individual runs, not population averages.

The monitor retains current runs and at most 60 archived runs in process memory, with a maximum of 20,000 trace rows per type per run. It has no persistent database and does not restore history after a backend restart. Export important data before restarting the server. Missing or truncated trace timestamps must not be used to fabricate Gantt segments.

## 6. Reproducible live experiment protocol

The two reviewed exports use the following common scenario settings:

| Parameter | Value |
|---|---|
| Scenario ID | `unity_10x3` |
| Scenario seed | 42 |
| Jobs / machines | 10 / 3 |
| Operations per job | 2–4 |
| Nominal processing time range | 3–12 simulation time units |
| Maximum job release time | 20 |
| Due-date factor | 1.5 |
| Total operations in this seeded instance | 32 |
| PPO prediction mode | Deterministic |

| Scenario | Breakdown | Processing time uncertainty | Sequence-dependent setup |
|---|---|---|---|
| Standard | Off | 0 | Off |
| Breakdown only (additional acceptance test) | M1, t=25; repair duration 5 | 0 | Off |
| Uncertainty only (additional acceptance test) | Off | 20% | Off |
| Setup only (additional acceptance test) | Off | 0 | 3 families; time scale 1.0 |
| Combined | M1, t=25–30 | 20% | 3 families; time scale 1.0 |

To compare algorithms fairly, hold every scenario setting constant, run each scheduler separately to completion and change only the algorithm. Keep the same PPO checkpoint and deterministic flag across conditions; playback speed may change the viewing cadence but should not change computed metrics. The three additional single-factor acceptance scenarios remain to be recorded through the final Unity/browser workflow.

## 7. Standard scenario — verified CSV results

Source: browser export `factory-comparison.csv`, December 15. All four rows contain the same Standard scenario and 32 decisions / 64 machine events.

| Scheduler | PPO checkpoint | Steps | Makespan ↓ | Mean flow time ↓ | Total tardiness ↓ | Mean tardiness ↓ | Utilization (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| FIFO | — | 43 | 87.98 | 46.46 | 227.63 | 22.76 | 89.41 |
| SPT | — | 43 | **76.25** | **35.86** | **121.63** | **12.16** | 80.00 |
| EDD | — | 43 | 82.98 | 37.69 | 141.14 | 14.11 | 83.96 |
| PPO | `protocol_smoke_seed42` | 32 | 83.74 | 44.64 | 214.77 | 21.48 | **91.55** |

The separate earlier Unity/real-WebSocket reference for **`protocol_seed42_50k`** is 97.25 makespan, 260.36 total tardiness, 32 adapter steps, 32 decisions and 64 machine events. The Unity screenshot also displayed mean flow time 49.57, mean tardiness 26.04 and approximately 81.9% utilization. This reference is not the PPO row in the Standard CSV. The two checkpoints are not interchangeable.

The Standard detailed run export (`factory-run-6ecbab6def274c4a968c1481e802d072.json`, EDD) was reviewed against the CSV row:

- 43 monotonically ordered step samples, 32 scheduling decisions, 32 operation starts and 32 operation completions.
- All 10 job completion times present; no machine operation overlap detected in the trace.
- Independently reconstructed utilization matches the final metrics: M1 81.95%, M2 89.18%, M3 80.74%; overall 83.96%.
- No trace truncation or execution error identified in the reviewed run.

## 8. Combined scenario — verified CSV results

Source: browser export `factory-comparison (1).csv`, December 15. All three robustness features are enabled, with identical configuration and seed across all four schedulers. The PPO model is `protocol_seed42_50k` with deterministic prediction.

| Scheduler | Steps | Decisions | Machine events | Makespan ↓ | Mean flow time ↓ | Total tardiness ↓ | Mean tardiness ↓ | Utilization (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FIFO | 52 | 32 | 79 | 96.25 | 51.34 | 276.41 | 27.64 | **83.50** |
| SPT | 64 | 32 | 103 | **94.31** | **44.08** | **203.82** | **20.38** | 70.09 |
| EDD | 55 | 32 | 85 | 98.89 | 45.19 | 214.92 | 21.49 | 74.46 |
| PPO (50k) | 32 | 32 | 89 | 107.28 | 57.83 | 341.35 | 34.13 | 77.14 |

Displayed values are rounded; the original CSV and JSON retain full numerical precision. All four agents completed the 32-operation workload. Event counts differ because machine allocation choices create different setup sequences and interruption patterns.

```mermaid
xychart-beta
    title "Combined scenario — makespan (seed 42, lower is better)"
    x-axis ["FIFO", "SPT", "EDD", "PPO 50k"]
    y-axis "Simulation time units" 0 --> 120
    bar [96.25, 94.31, 98.89, 107.28]
```

```mermaid
xychart-beta
    title "Combined scenario — total tardiness (lower is better)"
    x-axis ["FIFO", "SPT", "EDD", "PPO 50k"]
    y-axis "Simulation time units" 0 --> 360
    bar [276.41, 203.82, 214.92, 341.35]
```

### Combined PPO detailed trace validation

Source: `factory-run-d58898a331f04247af8d15653c22cc94.json`.

| Validation | Observed result |
|---|---|
| Run outcome | Completed; no error or trace truncation |
| Observation / action space | 109 / 30 |
| Scheduling decisions and step samples | 32 / 32 |
| Action masking | All 32 selected actions valid according to their masks |
| Operation starts and completions | 32 + 32 events |
| Setup starts and completions | 11 + 11 events; total setup duration 22 |
| Breakdown / repair start / repair completion | 1 + 1 + 1 events |
| Total machine events | 89 |
| M1 breakdown and repair | Simulation times 25 and 30; downtime 5 |
| Final cumulative reward | Approximately −0.8937813; consistent with sum of per-decision rewards |
| Jobs completed | 10 |
| Machine utilization | M1 73.42%, M2 68.85%, M3 89.15% |

The trace was also checked for monotonically ordered samples, non-overlapping machine activities and consistency of completion times and utilization. Productive operation time is distinguished from setup and down time in the utilization calculation.

### Interpretation and limitations

- On this seed, SPT achieves the lowest makespan, mean flow time and tardiness in both reviewed scenarios. FIFO has the highest combined-scenario productive utilization; utilization alone does not establish better scheduling.
- Combined SPT makespan is approximately 12.10% below the 50k PPO makespan. PPO does not outperform SPT or EDD on the reported Combined time/tardiness metrics.
- Relative to Standard, makespan increases by approximately 9.41% for FIFO, 23.68% for SPT, 19.17% for EDD and 10.32% for the 50k PPO **reference** (97.25 → 107.28). The PPO increase uses the separately verified 50k Standard run, not the 1,024-step smoke checkpoint in the Standard CSV.
- A smaller percentage degradation does not necessarily imply better absolute performance or stronger general robustness. These are single-seed observations, not statistical evidence of general superiority.
- Before the final matched-model analysis, repeat the Standard PPO run with `protocol_seed42_50k` and re-export the four-row Standard comparison. Preserve full scenario settings, seed, model ID, prediction mode and run IDs.
- The prior multi-seed held-out experiments elsewhere in this README remain distinct from these interactive acceptance tests. Final research claims should use paired multi-seed comparisons, report uncertainty and, where appropriate, statistical tests; do not substitute these eight interactive runs for the held-out dataset.

The four original browser export files were supplied and reviewed; their inclusion in the Git repository has not yet been verified. Preserve them under a clearly named results directory with scenario/checkpoint labels, alongside new consistent-checkpoint exports.

## 9. Industrial Unity visualization — prepared, not yet locally validated

A subsequent patch, `factory_unity_industrial.patch`, was prepared to improve presentation quality for the final demonstration without changing the Python scheduling engine.

Planned changes contained in the patch:

- Original procedural CNC-style workcells with machine enclosure, control console, status indicators, spindle/table, floor safety markings and a symbolic production buffer.
- Improved camera framing and screen-space machine labels to avoid oversized overlapping world-space labels.
- Event-driven workpiece and machine animation, with activity indicated through processing, setup, down and idle states.
- `LiveRunAnalytics.cs`: event-derived processing/setup/down spans, interruption/resume handling and completed-run comparison.
- **Live timeline** tab: time-stamped Gantt intervals reflecting actual Python events.
- **Compare runs** tab: five selectable KPI comparisons for equivalent scenario configurations and seed, with checkpoint identification.
- In-Unity **Open web dashboard** link.
- Editor analytics validation and Linux standalone build utilities.

The Unity comparison history is local to the current Play Mode session, bounded and cleared when exiting Play Mode. The browser maintains its independent server-side history and supports export. The patch was checked against the earlier Unity scripts and underwent source-level validation; however, the Unity Editor compiler, render output, interactive execution and built Linux player were not verified for this new patch. At this checkpoint there is no confirmation that the user has applied it. Treat this enhancement as the first task for the next session.

## 10. Launch and reproduce

Use the existing compatible virtual environment and locally saved models. Avoid reinstalling PyTorch/CUDA unnecessarily.

### Terminal 1 — Python live bridge

```bash
cd ~/Projects/FactorySchedulingAI
source .venv-cuda-test/bin/activate

# If bridge requirements are not already installed:
# python -m pip install -r requirements-bridge.txt

python -m uvicorn bridge.server:app --host 127.0.0.1 --port 8000
```

Keep this terminal running. Use one worker and keep the server bound to localhost.

### Terminal 2 — inspect service

```bash
cd ~/Projects/FactorySchedulingAI
source .venv-cuda-test/bin/activate

curl -s http://127.0.0.1:8000/health | python -m json.tool
curl -s http://127.0.0.1:8000/api/v1/capabilities | python -m json.tool
```

Expect healthy status, protocol 1.0, four schedulers and the model list. The exact discovered model list depends on local checkpoint availability.

### Unity and browser

1. In Unity Hub open `~/Projects/FactorySchedulingAI/unity-client` with Unity 6000.3.27f2.
2. Open `FactorySchedulingAI → Create or Open Live Factory Scene`, and enter Play Mode.
3. Open the browser at http://127.0.0.1:8000/dashboard.
4. In Unity, connect to `ws://127.0.0.1:8000/ws`.
5. Select SPT, seed 42, 10 jobs, 3 machines, and disable all three robustness options. Click **Configure scenario**, then **Start**.
6. Optionally increase speed to 20× using **Apply speed**. A completed Standard SPT run should show 76.25 makespan, 121.63 total tardiness, 80.00% utilization, 43 steps, 32 decisions and 64 events.
7. Check that the browser mirrors this run, showing the same final KPIs and events. It should not control or start an independent run.
8. Reset/reconfigure and repeat FIFO, EDD and PPO using the same parameters. Select `protocol_seed42_50k` explicitly for PPO.
9. Enable all three robustness toggles. Configure and execute each algorithm separately again, keeping the seed and all other parameters unchanged. Inspect setup/down events in the timeline.
10. Select the desired scenario/run in the browser, export comparison CSV and individual run JSON. Export before closing/restarting the backend.

## 11. Automated testing and manual acceptance

### Latest user-confirmed automated results

| Check | Result |
|---|---|
| Controller integration before today's server patch | 56 passed (December 14) |
| Server/WebSocket tests after live integration | **31 passed in 10.06 s** |
| Ruff full repository check | All checks passed |
| Python compileall | Passed (no reported errors) |
| pip check | No broken requirements found |
| Complete Python suite after live bridge patch | **686 passed in 16.09 s** |
| HTTP /health and /api/v1/capabilities on running Uvicorn | Passed |
| Real SPT WebSocket client smoke test | Passed; 32 decisions, 64 events, makespan 76.25 |
| Unity Editor Standard SPT and 50k PPO completion | Observed |
| Standard / Combined dashboard CSV and selected JSON exports | Produced and reviewed |
| Monitor tests (11 new collected cases expected) and full post-dashboard regression | Local rerun required |
| Industrial Unity editor/runtime tests and Linux standalone build | Pending |

The live WebSocket test suite validates valid commands, invalid transitions, binary/invalid JSON input, automatic completion for the four schedulers, independent sessions, model-load failure recovery and robustness events. It increased the previously confirmed suite from 672 to 686 passing tests (+14).

### Commands for next regression checkpoint

```bash
cd ~/Projects/FactorySchedulingAI
source .venv-cuda-test/bin/activate

python -m pytest tests/test_bridge_server.py -v --tb=short -rs
python -m pytest tests/test_bridge_monitor.py -v --tb=short -rs
ruff check .
python -m compileall -q factory_sim/ baselines/ bridge/ rl_env/ agents/ experiments/ tests/
python -m pip check
python -m pytest -q --tb=short -rs
git diff --check
git status --short
```

The expected new total is 697 if no other tests change, but the actual pytest result must be recorded. Real-model tests depend on available local model files; review skips rather than describing skipped tests as passed.

### Final manual acceptance checklist

- [ ] Apply the prepared industrial Unity patch and verify Git whitespace status.
- [ ] Confirm zero Unity C# compilation errors and validate message models and live analytics via editor menus.
- [ ] Confirm FactoryLive and FactoryReplay remain independent.
- [ ] Reproduce Standard SPT reference and matched-checkpoint PPO reference, and compare Unity/browser values.
- [ ] Verify pause stops progress, one manual step advances once, resume continues, stop/reset work, and speed only changes step cadence.
- [ ] Test disconnect/reconnect and confirm a new session is configured rather than resuming a closed session.
- [ ] Test four schedulers under breakdown-only, uncertainty-only, setup-only and Combined configurations; verify Gantt, events, KPIs and final status.
- [ ] Save same-checkpoint Standard/Combined CSV and detailed JSON evidence, with scenario/model identifiers.
- [ ] Test in-Unity comparison, Gantt and browser charts after the industrial upgrade; ensure different scenario configurations are not mixed.
- [ ] Confirm clean Linux player build and execute it against the local Python bridge.
- [ ] Run complete Python regression, static checks and dependency check; record actual final results.
- [ ] Verify final source files, required Unity assets and .meta files, scene, result figures, README and reproducibility instructions in Git; exclude generated caches and temporary builds.

## 12. Next session — December 16, 2026

Priority is to complete the delivery-ready application and validation rather than adding unrelated features.

1. Apply `factory_unity_industrial.patch` using `git apply --check` before applying. Resolve any conflicts without overwriting prior local fixes.
2. In Unity, run **FactorySchedulingAI → Validate Live Message Models** and **Validate Live Analytics**, then inspect the industrial scene in Play Mode. Compare live Gantt and results with the browser.
3. Run the final automated regression commands and record actual post-dashboard totals.
4. Finish the matched-model experiment exports and single-factor robustness acceptance tests. Keep the machine, scenario and model settings fixed for comparisons.
5. Verify standalone Linux build using the industrial patch's **FactorySchedulingAI → Build Live Linux Player** utility (Linux Build Support required), save the scene and test the built player with Uvicorn running.
6. Capture final demonstration screenshots/results, organize the delivery files, update README with verified outcomes and record a Git checkpoint. Complete the academic interpretation and final submission documentation.

### Known limitations and delivery safeguards

- PPO checkpoints presently support only 10 jobs × 3 machines (109 observations, 30 actions); larger baseline workloads are not evidence of an equivalent scaled PPO model.
- Single-seed interactive comparisons do not establish generalization or statistical significance.
- The local monitor is unauthenticated, process-local and bounded; use a single worker on loopback. Production deployment would require authentication, persistence, and additional concurrency/backpressure/security validation.
- A disconnected live session cannot be resumed from the browser or by reconnecting; a new run is needed.
- Unity is an event-driven visual simulation, not a physical transport or real industrial PLC/digital twin control system.
- The industrial patch, standalone player and complete post-dashboard suite remain unverified on the user's machine. Clean environment dependency reproduction and Git release status require final verification.
- The appropriate research conclusion must report where the tested PPO policy underperforms classical dispatch rules, not claim improvement merely because an RL model is used.


---

# Development Update — December 14, 2026

> Historical session snapshot. Pending items and test counts below describe this date; the definitive current delivery status is in Sections 8.1, 10 and 11.1.

> Historical checkpoint recorded on December 14. Its status, figures, pending milestones and target architecture describe that day only; see the [latest December 18 update](#development-update--december-18-2026-final-server-and-resource-regression) for the December 18 engineering state; see Section 8.1 for the latest academic checkpoint.

## Current Project Status

FactorySchedulingAI has reached a major development milestone:
the Python scheduling backend, reinforcement learning inference
layer, incremental simulation mechanism, and simulation lifecycle
controller have been implemented and validated.

The project is transitioning from offline experimental evaluation
towards interactive, real-time factory simulation using Unity.

| Indicator | Current Status |
|---|---:|
| Automated tests | 672 passed |
| Failed tests | 0 |
| Skipped tests | 0 |
| Ruff violations | 0 |
| Compilation errors | 0 |
| Broken dependencies in active environment | 0 |
| Supported scheduling algorithms | 4 |
| Concrete scheduler adapters | 2 |
| Discovered trained PPO checkpoints | 5 |
| Full test suite execution time | 9.00 seconds |

## 1. Factory Simulation Robustness

The discrete-event simulation engine has been extended to
support more realistic industrial production conditions.

Implemented capabilities:

- Machine breakdown and repair events.
- Processing time uncertainty.
- Sequence-dependent setup times.
- Product family-based setup configurations.
- Combined robustness scenarios.
- Scaled factory configurations.
- Machine availability and reservation management.
- Scheduling deadlock detection.
- Reproducible scenario generation using random seeds.

These extensions provide a foundation for evaluating scheduling
algorithms under dynamic and uncertain production conditions.

The robustness experiment scripts are available under `scripts/`,
including the Phase 11.1–11.5 pilot experiments, paired pilot
evaluation, training utilities, and pilot audit utilities.

## 2. Incremental Scheduling Runner

The original batch-oriented SchedulingRunner has been extended
to support incremental simulation execution.

Supported execution modes:

| Method | Description |
|---|---|
| `run()` | Execute the complete simulation in batch mode |
| `start()` | Initialize incremental execution |
| `step()` | Process the next simulation timestamp |
| `is_started` | Report whether execution has started |
| `is_done` | Report successful simulation completion |

Events occurring at the same simulation timestamp are processed
together until the scheduling process completes.

The existing batch execution API remains backward compatible.

### Batch and Incremental Equivalence

Equivalence testing was performed using FIFO, SPT, and EDD
under multiple scenario configurations and random seeds.

Validated scenarios:

- Standard factory scenario.
- Machine breakdown.
- Processing time uncertainty.
- Sequence-dependent setup.
- Combined robustness.
- Scaled 20-job, 5-machine scenario.
- Scaled combined robustness scenario.

The robustness equivalence suite includes 54 scheduler, seed, and scenario combinations, in addition to the standard scenario tests.

The following outputs were identical between batch and
incremental execution in the tested configurations:

- Simulation completion time.
- Simulation event logs.
- Makespan.
- Mean flow time.
- Total tardiness.
- Mean tardiness.
- Machine utilization.
- Job completion times.

This validation supports the consistency of the incremental
execution mechanism with the existing experimental pipeline.

## 3. Scheduling Decision Tracking

An independent scheduling decision history has been implemented.

Each recorded decision contains:

- Simulation timestamp.
- Job identifier.
- Operation identifier.
- Machine identifier.

The TimedSchedulingDecision data model is immutable.

The SchedulingRunner exposes:

- `decision_history`
- `decision_count`

Decision records are maintained separately from simulation
event logs to preserve the existing event structure.

Validated properties include immutability, timestamp ordering,
snapshot isolation, operation-event consistency, and batch
versus incremental decision equivalence.

## 4. Incremental Deadlock Validation

Dedicated tests verify that infeasible scheduling scenarios
produce an appropriate runtime error.

The validation covers:

- Immediate scheduling deadlocks.
- Deadlocks after delayed job release.
- Failed simulations not being marked as completed.
- Absence of operation events for infeasible operations.

The dedicated deadlock test suite contains four tests.

## 5. Python-Unity Bridge Architecture

A dedicated bridge package has been introduced to separate
simulation execution from visualization and communication.

```text
bridge/
├── __init__.py
├── schemas.py
├── protocol.py
├── model_registry.py
├── scenario_factory.py
├── simulation_controller.py
├── server.py
└── adapters/
    ├── __init__.py
    ├── base.py
    ├── baseline.py
    ├── ppo.py
    └── factory.py
```

The bridge architecture uses:

- Pydantic data validation.
- Versioned JSON communication protocol.
- FastAPI WebSocket infrastructure.
- Dependency injection.
- Scheduler Adapter Pattern.
- Factory Pattern.
- Independent simulation session state.
- Shared PPO model registry and model caching.

The communication protocol is currently version 1.0.

## 6. Baseline Scheduler Adapter

The BaselineAdapter provides a unified incremental execution
interface for classical scheduling algorithms.

Supported algorithms:

- FIFO — First In, First Out.
- SPT — Shortest Processing Time.
- EDD — Earliest Due Date.

Implemented capabilities:

- Scenario initialization.
- Incremental scheduling execution.
- Scheduling decision streaming.
- Simulation event streaming.
- Event and decision cursor management.
- Final KPI calculation.
- Configuration isolation.
- JSON serialization.
- Resource lifecycle management.

All 52 dedicated BaselineAdapter tests passed.

Eighteen batch-versus-adapter equivalence configurations
were validated using three algorithms, three random seeds,
and two scenario types.

## 7. MaskablePPO Adapter

The PPOAdapter integrates previously trained MaskablePPO
policies into the incremental simulation architecture.

The existing Gymnasium environment, reward function,
action masking mechanism, and trained checkpoints are reused.

Implemented capabilities:

- Model loading through ModelRegistry.
- CPU-based deterministic inference.
- Environment initialization and reset.
- Observation tracking.
- Action mask extraction and validation.
- Action decoding.
- Job, operation, and machine identification.
- Step reward tracking.
- Cumulative reward tracking.
- Simulation event streaming.
- Episode termination handling.
- Final KPI extraction.
- Invalid action rejection.
- Inference failure handling.
- Resource cleanup.

The current trained models use:

| Parameter | Value |
|---|---:|
| Jobs | 10 |
| Machines | 3 |
| Observation dimensions | 109 |
| Discrete actions | 30 |

The existing trained models are limited to their compatible
observation and action space configurations.

Scaled baseline scenarios are supported independently of
these PPO model dimensions.

### PPO Model Registry

The following model identifiers are available in the
development environment:

| Model ID | Training protocol |
|---|---|
| protocol_seed42_10k | 10k |
| protocol_seed42_50k | 50k |
| protocol_seed43_50k | 50k |
| protocol_seed44_50k | 50k |
| protocol_smoke_seed42 | Smoke training |

Model checkpoints are loaded lazily and cached by the registry.

Model files are excluded from Git by design.

## 8. Real Model Evaluation Equivalence

The PPOAdapter was validated against the existing academic
evaluation pipeline using real trained MaskablePPO models.

Experiment matrix:

- Three trained PPO checkpoints.
- Scenario seeds: 42, 123, and 2026.
- Standard and combined robustness scenarios.
- Deterministic CPU inference.

Total real-model equivalence tests: 18.

All 18 tests passed without skips in the local development
environment.

Validated equivalence properties:

- Episode reward.
- Episode length.
- Action sequence.
- Simulation completion time.
- Simulation event log.
- Final performance metrics.
- Action mask validity.
- Successful job completion.

An additional 45 PPOAdapter tests passed, including six
mock-policy evaluation equivalence configurations.

These results demonstrate execution consistency under the
tested configurations. They do not establish that PPO
outperforms classical scheduling algorithms.

## 9. Scheduler Adapter Factory

The SchedulerAdapterFactory provides a common construction
interface for all supported scheduling algorithms.

```text
SchedulerAdapterFactory
├── BaselineAdapter
│   ├── FIFO
│   ├── SPT
│   └── EDD
└── PPOAdapter
    └── MaskablePPO
```

Implemented features:

- Scheduler-specific adapter selection.
- Shared ModelRegistry dependency.
- Lazy initialization.
- Independent adapter instances.
- Configuration forwarding.
- Resource isolation.
- Callable factory interface.
- Unsupported scheduler rejection.

All 29 dedicated factory tests passed.

All four algorithms were also executed successfully through
the factory using real simulation environments.

## 10. Simulation Controller

The SimulationController provides a common lifecycle
management interface for all scheduling algorithms.

Supported operations:

- Configure.
- Start.
- Pause.
- Resume.
- Manual step.
- Automatic tick.
- Stop.
- Reset.
- Set simulation speed.
- Retrieve simulation state.
- Close simulation resources.

Supported simulation states:

```text
IDLE
CONFIGURED
RUNNING
PAUSED
COMPLETED
STOPPED
ERROR
```

The controller maintains simulation time, run identifiers,
step counters, decision counters, configuration, error
information, and final performance metrics.

Simulation speed configuration is implemented. Actual
wall-clock pacing will be introduced by the asynchronous
WebSocket simulation loop.

### Controller Integration Validation

All four scheduling algorithms were executed through the
real SimulationController and SchedulerAdapterFactory.

Validated capabilities:

- Simulation initialization and completion.
- Pause and resume behavior.
- Manual stepping.
- Stop and reset behavior.
- Speed configuration.
- State serialization.
- Event and decision streaming.
- Controller-versus-adapter equivalence.
- Independent simulation sessions.
- Model cache reuse.
- Model loading failure recovery.
- Scheduler reconfiguration.
- Scaled baseline robustness scenarios.

Test results:

- Simulation Controller unit tests: 39 passed.
- Real Controller integration tests: 56 passed.
- Controller-versus-adapter equivalence: 8 passed.

## 11. Integrated Scheduler Smoke Test Results

Scenario configuration:

- 10 jobs.
- 3 machines.
- Scenario seed 42.
- Standard production scenario.
- PPO checkpoint: protocol_seed42_50k.

| Metric | FIFO | SPT | EDD | MaskablePPO |
|---|---:|---:|---:|---:|
| Makespan | 87.98 | 76.25 | 82.98 | 97.25 |
| Mean flow time | 46.463 | 35.863 | 37.687 | 49.565 |
| Total tardiness | 227.63 | 121.63 | 141.14 | 260.36 |
| Mean tardiness | 22.763 | 12.163 | 14.114 | 26.036 |
| Machine utilization (%) | 89.41 | 80.00 | 83.96 | 81.92 |
| Adapter steps | 43 | 43 | 43 | 32 |
| Scheduling decisions | 32 | 32 | 32 | 32 |
| Simulation events | 64 | 64 | 64 | 64 |

All four schedulers completed the simulation successfully.

SPT achieved the lowest makespan and total tardiness in this
specific smoke test.

These results are integration validation results, not a
replacement for the held-out multi-seed experimental
evaluation protocol.

Adapter step counts are not directly comparable performance
metrics because baseline and PPO adapters use different
execution granularities.

## 12. Unity Replay Prototype

An initial Unity replay client is available under
`unity-client/`.

```text
unity-client/
├── Assets/
│   ├── Editor/
│   │   └── ReplayBuild.cs
│   ├── Resources/
│   │   ├── CombinedReplay.json
│   │   └── ReplaySurface.shader
│   ├── Scenes/
│   │   └── FactoryReplay.unity
│   └── Scripts/
│       ├── FactoryReplayView.cs
│       └── ReplayTimeline.cs
├── Packages/
├── ProjectSettings/
└── README.md
```

The existing prototype is designed for replaying previously
generated simulation data.

The replay export utility is located at:

```text
scripts/export_unity_replay.py
```

The replay implementation will be preserved while introducing
a separate live simulation mode.

Real-time Python-to-Unity communication has not yet been
completed.

## 13. Target System Architecture

```mermaid
flowchart TD
    U[Unity 3D Client]
    W[FastAPI WebSocket Server]
    C[Simulation Controller]
    F[Scheduler Adapter Factory]
    B[Baseline Adapter]
    P[PPO Adapter]
    R[Incremental Scheduling Runner]
    E[Gymnasium Environment]
    M[Model Registry]
    S[Factory Simulation Engine]

    U -.-> W
    W -.-> C
    C --> F
    F --> B
    F --> P
    B --> R
    P --> E
    M --> P
    R --> S
    E --> S
```

Dotted links indicate pending live integration.

The Python scheduler backend and controller integration have
been validated.

The WebSocket server currently provides preliminary protocol
and connection infrastructure. Full controller command
routing and automatic event streaming remain pending.

## 14. Automated Testing Progress

| Development milestone | Passing tests |
|---|---:|
| Initial reference checkpoint | 270 |
| Simulation Controller | 309 |
| Incremental Runner | 355 |
| Robustness Equivalence | 436 |
| Scheduling Decision Tracking | 468 |
| Incremental Deadlock Validation | 472 |
| Baseline Adapter | 524 |
| MaskablePPO Adapter | 569 |
| Real Model Equivalence | 587 |
| Scheduler Adapter Factory | 616 |
| Controller Integration | 672 |

Total increase: 402 passing tests.

Relative increase: 148.89%.

```mermaid
xychart-beta
    title "Automated Test Suite Growth"
    x-axis ["Initial", "Controller", "Runner", "Robustness", "Decisions", "Deadlock", "Baseline", "PPO", "Models", "Factory", "Integration"]
    y-axis "Passing Tests" 0 --> 700
    line [270, 309, 355, 436, 468, 472, 524, 569, 587, 616, 672]
```

## 15. Development Environment

The current development environment includes:

- Linux.
- Python 3.11.9.
- NVIDIA GeForce GTX 1050 Ti.
- PyTorch with CUDA 12.6 support.
- Gymnasium.
- Stable-Baselines3.
- SB3-Contrib.
- MaskablePPO.
- SimPy.
- FastAPI.
- Pydantic.
- Uvicorn.
- Pytest.
- Ruff.
- Unity.

The active Python virtual environment is:

```bash
source .venv-cuda-test/bin/activate
```

PPO adapter integration tests use CPU inference.

Additional bridge dependencies are recorded in:

```text
requirements-bridge.txt
```

To install bridge dependencies into an existing compatible
Python environment:

```bash
python -m pip install -r requirements-bridge.txt
```

The existing CUDA-compatible environment should be preserved.
A fully reproducible clean-environment installation has not
yet been independently validated.

## 16. Quality Assurance

Run the complete automated test suite:

```bash
python -m pytest -q --tb=short -rs
```

Run static analysis:

```bash
ruff check .
```

Run compilation checks:

```bash
python -m compileall -q \
    factory_sim/ baselines/ bridge/ \
    rl_env/ agents/ experiments/ tests/
```

Check installed dependency consistency:

```bash
python -m pip check
```

Check Git whitespace consistency:

```bash
git diff --check
```

Latest validated result:

```text
672 passed in 9.00s
All checks passed!
No broken requirements found.
```

Real-model tests require locally available trained
checkpoints. Tests may be skipped when those checkpoints
are unavailable.

## 17. Project Roadmap

### Completed Milestones

- [x] Factory Simulation Engine.
- [x] FIFO, SPT, and EDD scheduling algorithms.
- [x] Benchmark and statistical analysis.
- [x] Gymnasium RL environment.
- [x] MaskablePPO training and evaluation.
- [x] Industrial robustness scenarios.
- [x] Bridge schemas and communication protocol.
- [x] Model Registry and Scenario Factory.
- [x] Simulation Controller.
- [x] Incremental Scheduling Runner.
- [x] Scheduling Decision Tracking.
- [x] Baseline Adapter.
- [x] MaskablePPO Adapter.
- [x] Real Model Evaluation Equivalence.
- [x] Scheduler Adapter Factory.
- [x] Controller and Real Adapter Integration.

### Remaining Milestones

- [ ] WebSocket Command Handler.
- [ ] Asynchronous Simulation Loop.
- [ ] Real-Time Event Streaming.
- [ ] WebSocket Integration Tests.
- [ ] Unity C# WebSocket Client.
- [ ] Unity Live Factory Simulation.
- [ ] Unity UI and AI Dashboard.
- [ ] End-to-End Integration Testing.
- [ ] Final Experiments and Documentation.

Roadmap completion: 16 of 25 milestones (64%).

This percentage represents milestone count, not an estimate
of remaining development effort.

## 18. Next Development Phase

The next development session will focus on connecting the
existing FastAPI WebSocket server to the SimulationController.

Planned tasks:

1. Replace temporary WebSocket session state with the real
   SimulationController.
2. Inject SchedulerAdapterFactory and ModelRegistry.
3. Implement start, pause, resume, step, and stop commands.
4. Integrate configure, reset, get_state, and set_speed.
5. Implement structured error responses.
6. Preserve request ID and protocol version handling.
7. Implement an asynchronous simulation execution loop.
8. Apply real-time simulation speed control.
9. Stream scheduling decisions and machine events.
10. Stream simulation state and final KPI updates.
11. Implement connection cleanup and session isolation.
12. Validate the complete WebSocket communication pipeline.
13. Connect the Unity C# client.

## 19. Known Limitations and Future Validation

The following areas require further implementation or testing:

- Actual wall-clock simulation speed control.
- Concurrent PPO inference safety.
- WebSocket message ordering and backpressure.
- WebSocket disconnect and reconnection handling.
- PPO truncation edge cases.
- Environment reset failure cleanup.
- Live Unity animation synchronization.
- Real-time factory visualization.
- PPO generalization to larger observation and action spaces.
- Clean-environment dependency reproducibility.
- Final held-out experimental validation.

The existing test results establish correctness for the
tested configurations, not unrestricted production readiness.

## 20. Development Checkpoint

Date: December 14, 2026.

Status: Python scheduler backend and controller integration
validated.

Next milestone: WebSocket Command Handler.

The current development checkpoint preserves the existing
academic evaluation pipeline while introducing the foundation
for real-time interactive factory simulation.
