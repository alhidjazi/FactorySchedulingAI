# AI-Based Dynamic Factory Production Scheduling

![Tests](https://img.shields.io/badge/tests-672%20passed-brightgreen) ![Ruff](https://img.shields.io/badge/Ruff-passing-brightgreen) ![Held-out scenarios](https://img.shields.io/badge/held--out%20scenarios-30-blue)

**Last verified: December 14, 2026**

**Current milestone:** Python scheduler backend and controller integration validated (672 tests). **Next:** WebSocket Command Handler. See [Development Update](#development-update--december-14-2026).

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
| Unity / C# | Replay visualization and planned live client |

### Current Development Environment

The GPU validation environment has been tested with:

| Component | Configuration |
|---|---|
| Operating System | Ubuntu 26.04.1 |
| Python | 3.11 |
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

**Hardware consideration:** The GTX 1050 Ti has Compute Capability 6.1. GPU compatibility depends on the installed PyTorch build and its supported CUDA architectures. CUDA functionality has been verified using a compatible test environment.

## 4. Project Architecture

```text
FactorySchedulingAI/
├── agents/
│   ├── train_maskable_ppo.py
│   └── evaluate_maskable_ppo.py
├── baselines/                 # FIFO, SPT, EDD and scheduling runner
├── bridge/                    # Protocol, adapters and controller
├── scripts/                   # Robustness pilots and replay export
├── unity-client/              # Unity replay prototype
├── configs/
├── datasets/
├── experiments/
│   ├── scenarios.py
│   ├── benchmark.py
│   ├── results.py
│   ├── analyze_results.py
│   ├── statistical_tests.py
│   ├── plot_results.py
│   └── compare_schedulers.py
├── factory_sim/               # Domain models, simulation and metrics
├── rl_env/
│   └── factory_env.py
├── tests/
│   ├── test_rl_env.py
│   ├── test_ppo_evaluation.py
│   ├── test_compare_schedulers.py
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

*Note: The architecture illustrates the main project modules. Additional files and subdirectories may exist as development progresses.*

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

**Status: Held-out evaluation completed**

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
| 10.7 | Held-out evaluation and paired statistical analysis | Completed |

`agents/evaluate_maskable_ppo.py` loads a saved model, checks observation/action space compatibility, uses deterministic prediction with action masks, enforces a maximum operation count, rejects invalid actions and truncated episodes, and exports baseline-compatible metrics. Episode reward and length are reported in the terminal but not yet persisted in CSV.

`experiments/compare_schedulers.py` validates schemas, scenario consistency, paired seeds, duplicates, missing/non-finite values, tardiness and utilization consistency. It calculates descriptive statistics, relative mean improvement and paired win/tie/loss counts, and exports four CSV files. Both default and explicit CLI paths were successfully tested.

## 6. Testing and Code Quality

**Latest verified: December 14, 2026 — 672 passed in 9.00 seconds.**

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

The main benchmark dataset contains 300 runs: 270 classical baseline runs across three factory sizes and 30 PPO runs on the 10x3 scenario. The paired 10x3 comparison contains 120 runs (30 per scheduler). The smoke test is not counted separately.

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
| 10.7 | Held-out evaluation and paired statistical analysis | Completed |
| 11 | Advanced manufacturing scenarios and robustness | Implemented and tested; final experimental interpretation pending |
| 12 | Unity visualization | Replay prototype and Python backend ready; live WebSocket integration pending |
| 13 | Final research documentation | Planned |

Phase 10.6 evaluated the 10k and 50k training budgets across multiple model seeds. SPT initialization substantially reduced validation tardiness relative to random initialization. Phase 10.7 used the imitation checkpoint for each model seed. A verified dependency lock remains planned.

The current model is restricted to 10x3: observation/action dimensions are 109/30, compared with 244/75 for 25x3 and 469/150 for 50x3. Separate models or a redesigned variable-size representation are required. Breakdown injection, processing uncertainty and sequence-dependent setup are now implemented and tested. Final robustness experiment interpretation remains pending.

## 11. Future Unity-Based Factory Visualization

**Status: Replay prototype available — live integration pending**

After validating the SimPy simulation and reinforcement learning research pipeline, Unity will be introduced as a visual factory simulation layer.

The purpose of the Unity integration is to provide a three-dimensional representation of factory operations and scheduling decisions.

Potential visualization features include:

- Three-dimensional factory layout.
- Production machines and workstations.
- Job movement between machines.
- Machine operational states.
- Machine breakdown and repair visualization.
- Real-time scheduling decisions.
- Production progress visualization.
- Comparison of classical scheduling and PPO-based decisions.

The research simulation engine will remain the primary source of scheduling logic and experimental data.

Unity will initially serve as a visualization and interactive simulation layer rather than replacing the SimPy research environment.

The Python Bridge architecture and preliminary WebSocket infrastructure are implemented; live controller routing and Unity communication remain pending.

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

**Current Milestone** — Controller and real adapter integration validated

**Next Milestone** — WebSocket Command Handler

**Research Approach:** Simulation-Based Experimental Research

**Primary Reinforcement Learning Algorithm:** MaskablePPO

**Classical Baselines:** FIFO, SPT, EDD

**Simulation Framework:** SimPy

**Visualization Platform:** Unity (replay prototype; live mode pending)
---

# Development Update — December 14, 2026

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