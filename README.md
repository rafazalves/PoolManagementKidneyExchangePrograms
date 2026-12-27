# Pool Management in Kidney Exchange Programs

Dynamic simulation of a Kidney Exchange Program (KEP) with incompatible, half-compatible, and compatible pairs. It compares two hierarchical policies and maximum cardinality matching with two offline benchmarks.

## Requirements

- Python 3.11 or higher (the experiments in the article used Python 3.11.0).
- Gurobi Optimizer with a valid license (the experiments used version 12.0.3). See https://www.gurobi.com/ for installation instructions.

## Installation

In the root directory:

```
pip install -e .
```

The dependencies are defined in `pyproject.toml` and are installed automatically.

## Policies

| Article | Name in `run_kep.py` |
|---|---|
| Policy 1: Hierarchical with Waiting Time | `hier_with_wt` |
| Policy 2: Hierarchical without Waiting Time | `hier_no_wt` |
| Policy 3: Maximum Cardinality | `max_cardinality` |
| Policy 4: Static (Max Cardinality) | `static` |
| Policy 4: Static Hierarchical | `static_hierarchical` |

## Usage

Run all commands from the root directory.

### 1. Generate the instances

The 100 instances used in the article are already in `data/`. To generate them again:

```
python scripts/run_generate.py
python scripts/run_generate_acceptance_variations.py
```

The first command creates 100 instances of 24 years (seeds 1 to 100) in `data/`. The second creates the scenarios for the 0%, 25%, 50%, and 75% acceptance rates.

### 2. Run the simulations

Baseline (90-day match runs) for each horizon. The 6- and 12-year horizons are prefixes of the 24-year instances:

```
python scripts/run_kep.py all --years 24
python scripts/run_kep.py all --years 12
python scripts/run_kep.py all --years 6
```

Alternative match-run intervals, saved in `results_60day_matchrun/` and `results_120day_matchrun/`:

```
python scripts/run_kep.py all_dynamic --years 24 --period 60
python scripts/run_kep.py all_dynamic --years 24 --period 120
```

To run a single policy and acceptance rate:

```
python scripts/run_kep.py hier_with_wt --years 24 --percentages 50
```

### 3. Process and plot the results

```
python scripts/process_results.py all
python scripts/plot_results.py compare
```

`process_results.py` also saves the statistical tests, in `processed_results/statistical_tests/`. For the other scenarios, give the folders:

```
python scripts/process_results.py all --input-dir results_60day_matchrun --output-dir processed_results_60day_matchrun
python scripts/plot_results.py compare --input-dir processed_results_60day_matchrun --output-dir plot_results_60day_matchrun
```

## Tests

```
pip install -e .[test]
pytest
```

This will run all the tests implemented and generate a test coverage report.
