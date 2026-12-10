# AI-Based Dynamic Factory Production Scheduling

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

**Hardware consideration:** The GTX 1050 Ti has Compute Capability 6.1. GPU compatibility depends on the installed PyTorch build and its supported CUDA architectures. CUDA functionality has been verified using a compatible test environment.

## 4. Project Architecture

```text
FactorySchedulingAI/
├── agents/
│   ├── __init__.py
│   └── train_maskable_ppo.py
│
├── baselines/
│   ├── fifo.py
│   ├── spt.py
│   ├── edd.py
│   └── runner.py
│
├── configs/
│
├── datasets/
│
├── experiments/
│   ├── analyze_results.py
│   ├── statistical_tests.py
│   └── plot_results.py
│
├── factory_sim/
│   ├── models/
│   ├── simulation.py
│   └── metrics.py
│
├── logs/
│
├── models/
│
├── results/
│   └── figures/
│
├── rl_env/
│   ├── __init__.py
│   └── factory_env.py
│
├── tests/
│   ├── test_baselines.py
│   ├── test_simulation.py
│   ├── test_metrics.py
│   ├── test_benchmarks.py
│   ├── test_statistical_tests.py
│   └── test_rl_env.py
│
├── run_benchmarks.py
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

Three performance comparison figures have been generated:

1. `makespan_comparison.png`
2. `mean_flow_time_comparison.png`
3. `total_tardiness_comparison.png`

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

**Status: Implementation Started — Initial Training Validation in Progress**

The reinforcement learning training infrastructure has been introduced using Stable-Baselines3 and SB3-Contrib.

The selected algorithm is:

**MaskablePPO (Proximal Policy Optimization with Invalid Action Masking).**

MaskablePPO was selected because the factory scheduling environment contains dynamically changing valid and invalid scheduling actions.

Implemented and prepared functionality includes:

- MaskablePPO integration.
- Factory environment initialization.
- Observation and action space integration.
- Dynamic action masking.
- Reproducible random seed configuration.
- Device selection for CPU or CUDA.
- Model training configuration.
- Model persistence.

The GPU development environment was independently validated using PyTorch.

**GPU Validation**

| Test | Result |
|---|---|
| NVIDIA GPU Detection | Successful |
| CUDA Availability | True |
| CUDA Tensor Allocation | Successful |
| CUDA Matrix Multiplication | Successful |
| GTX 1050 Ti | Successfully detected |
| MaskablePPO CartPole Training | Successful |

A 512-timestep MaskablePPO CartPole training test was successfully executed using the GTX 1050 Ti.

The action-masking mechanism was also validated independently using the CartPole test environment.

**Important distinction:** Successful CartPole GPU training verifies the compatibility of the selected reinforcement learning stack with the GPU. It does not establish that factory scheduling training has converged or that the factory agent outperforms the classical baselines.

A short factory-environment training run has also been initiated for initial integration validation.

The following training command is used for this test:

```bash
python -m agents.train_maskable_ppo \
    --total-timesteps 2000 \
    --seed 42 \
    --device cuda
```

The factory-specific training results and learning performance still require verification.

Remaining tasks:

- Verify successful completion of factory-environment training.
- Inspect training reward progression.
- Monitor learning stability.
- Integrate and verify TensorBoard monitoring.
- Validate checkpoint and final model persistence.
- Investigate training convergence.
- Perform independent policy evaluation.
- Evaluate the trained model using unseen random seeds.

### Phase 10: Reinforcement Learning Experimental Evaluation

**Status: Planned**

After validating the PPO training process, the trained agent will be evaluated against the classical scheduling algorithms.

The experimental evaluation will include:

- PPO versus FIFO.
- PPO versus SPT.
- PPO versus EDD.
- Evaluation using identical factory scenarios.
- Independent evaluation seeds.
- Different production workload levels.
- Dynamic job arrival scenarios.
- Machine breakdown and repair scenarios.
- Processing time uncertainty.
- Sequence-dependent setup times.
- Different due-date tightness levels.
- Generalization across unseen scenarios.
- Statistical significance analysis.
- Effect size evaluation.
- Performance visualization.

The evaluation will investigate whether reinforcement learning provides measurable improvements over classical dispatching rules under dynamic manufacturing conditions.

## 6. Testing and Code Quality

**Latest confirmed full test result: 87 passed**

The project includes automated tests covering the domain models, simulation engine, scheduling algorithms, benchmark infrastructure, statistical analysis, and reinforcement learning environment.

Latest confirmed full test execution:

```text
87 passed
```

The RL environment test module contains 11 tests covering:

- Environment initialization.
- Observation space validation.
- Action space validation.
- Deterministic reset behavior.
- Random seed handling.
- Action mask correctness.
- Invalid action handling.
- Episode completion.
- Deadlock detection.

Gymnasium `check_env` validation was also successful.

Run the complete test suite:

```bash
python -m pytest -v
```

Run tests in quiet mode:

```bash
python -m pytest -q
```

Run reinforcement learning environment tests:

```bash
python -m pytest tests/test_rl_env.py -v
```

Run code quality checks:

```bash
ruff check .
```

**Code quality note:** Ruff import-order issues identified in the analysis scripts require final verification.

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

## 8. Reproducibility

Reproducibility is an important part of the research methodology.

The project uses controlled random seeds to ensure that scheduling algorithms can be compared under equivalent production conditions.

The experimental infrastructure supports:

- Reproducible factory scenario generation.
- Seed-controlled simulation execution.
- Identical scenario evaluation across scheduling algorithms.
- Automated metric collection.
- CSV-based result storage.
- Multi-seed statistical analysis.
- Independent reinforcement learning evaluation.

Python dependencies are recorded in:

```text
requirements.txt
```

Random seeds are explicitly controlled in the simulation and reinforcement learning environment to support repeatable experiments.

## 9. Current Project Status

The following components have been implemented:

- Development environment and project infrastructure.
- Domain models and factory management.
- Discrete-event factory simulation engine.
- Machine breakdown and repair handling.
- Classical scheduling algorithms (FIFO, SPT, EDD).
- Scheduling runner.
- Simulation performance metrics.
- Reusable benchmark infrastructure.
- Three production benchmark scenarios.
- Multi-seed experimental execution.
- Statistical summary generation.
- Statistical comparison infrastructure.
- Performance visualization.
- Gymnasium-compatible reinforcement learning environment.
- 109-dimensional observation space.
- 30-action discrete scheduling space.
- Dynamic action masking.
- Deterministic environment resets.
- MaskablePPO training infrastructure.
- Initial CUDA and GPU validation.
- Automated reinforcement learning environment tests.

**Latest confirmed full test result: 87 passed.**

### Current Development Stage

**Gymnasium Environment Completed — MaskablePPO Training and Baseline Statistical Interpretation in Progress.**

The classical baseline infrastructure has been evaluated using 270 experiments across three production scenarios and 30 random seeds per scheduler/scenario combination.

The statistical analysis infrastructure and performance visualization have been implemented.

The Gymnasium environment has been integrated with the SimPy simulation engine and successfully validated.

The GPU development environment has also been tested using the NVIDIA GTX 1050 Ti.

The next major milestone is to validate factory-specific MaskablePPO training and establish a reproducible evaluation pipeline for comparing the trained reinforcement learning agent against FIFO, SPT, and EDD.

## 10. Upcoming Development Roadmap

| Phase | Development Objective | Status |
|---|---|---|
| 1 | Development Environment | Completed |
| 2 | Domain Models | Completed |
| 3 | Factory Simulation Engine | Completed |
| 4 | Classical Scheduling Baselines | Completed |
| 5 | Simulation Performance Metrics | Completed |
| 6 | Benchmark Infrastructure | Completed |
| 7 | Statistical Analysis and Visualization | Implemented |
| 8 | Gymnasium RL Environment | Completed |
| 9 | MaskablePPO Agent and Training | In Progress |
| 10 | RL Experimental Evaluation | Planned |
| 11 | Advanced Scenario Evaluation and Robustness Analysis | Planned |
| 12 | Final Research Analysis and Documentation | Planned |
| 13 | Unity-Based Factory Visualization | Planned |

## 11. Future Unity-Based Factory Visualization

**Status: Planned — Not Yet Integrated**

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

The integration architecture and communication mechanism between Python and Unity will be developed in a later phase.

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

**Current Milestone:** Gymnasium Environment Completed — MaskablePPO Training Validation

**Next Milestone:** Factory-Specific PPO Training and Independent Policy Evaluation

**Research Approach:** Simulation-Based Experimental Research

**Primary Reinforcement Learning Algorithm:** MaskablePPO

**Classical Baselines:** FIFO, SPT, EDD

**Simulation Framework:** SimPy

**Future Visualization Platform:** Unity