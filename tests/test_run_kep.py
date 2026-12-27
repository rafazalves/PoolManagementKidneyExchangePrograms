import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parent.parent / "scripts" / "run_kep.py"
spec = importlib.util.spec_from_file_location("run_kep", SCRIPT)
run_kep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_kep)


@pytest.fixture
def calls(tmp_path, monkeypatch):
    """Runs in a temporary folder with 1 instance, and replaces both simulators to record their arguments."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_kep, "NUMBER_OF_INSTANCES", 1)
    recorded = {"dynamic": [], "static": []}
    monkeypatch.setattr(run_kep, "simulator", lambda *args: recorded["dynamic"].append(args))
    monkeypatch.setattr(run_kep, "simulator_static", lambda *args: recorded["static"].append(args))
    return recorded

@pytest.mark.parametrize("period, results_dir, expected", [
    (90, None, "results"),
    (60, None, "results_60day_matchrun"),
    (120, None, "results_120day_matchrun"),
    (90, "results_1day_arrivals", "results_1day_arrivals"),
])
def test_results_dir(period, results_dir, expected):
    """Each interval should have its own folder, unless a folder is given."""
    assert run_kep.get_results_dir(period, results_dir) == expected

def test_period_and_folders_reach_the_simulator(calls, tmp_path):
    run_kep.run_simulation("max_cardinality", 24, 50, period=60, data_dir="data_1day_arrivals")

    args = calls["dynamic"][0]
    assert args[0] == 24
    assert args[1] == "./data_1day_arrivals/50_percentage/pool_1.csv"
    assert args[2] == "./data_1day_arrivals/arcs_1.txt"
    assert args[3] == 60, "The match-run interval should reach the simulator."
    assert (tmp_path / "results_60day_matchrun/24_year_simulation/kep_max_cardinality/50_acceptance/results_1.csv").exists()

def test_defaults_are_unchanged(calls, tmp_path):
    run_kep.run_simulation("max_cardinality", 24, 50)

    assert calls["dynamic"][0][1] == "./data/50_percentage/pool_1.csv"
    assert calls["dynamic"][0][3] == 90
    assert (tmp_path / "results/24_year_simulation/kep_max_cardinality/50_acceptance/results_1.csv").exists()

@pytest.mark.parametrize("selection, n_dynamic, n_static", [
    ("all", 3, 2),
    ("all_dynamic", 3, 0),
    ("static_hierarchical", 0, 1),
])
def test_solver_selection(calls, selection, n_dynamic, n_static):
    run_kep.execute_batch(selection, 6, [0])

    assert len(calls["dynamic"]) == n_dynamic
    assert len(calls["static"]) == n_static

def test_errors_are_reported_and_old_ones_removed(calls, tmp_path, monkeypatch, capsys):
    error_file = tmp_path / "results/6_year_simulation/kep_max_cardinality/0_acceptance/error_1.txt"
    error_file.parent.mkdir(parents=True)
    error_file.write_text("old error")

    run_kep.run_simulation("max_cardinality", 6, 0)
    assert not error_file.exists(), "Errors from previous runs should be removed."
    assert "Done." in capsys.readouterr().out

    monkeypatch.setattr(run_kep, "simulator", lambda *args: open(args[10], "w").close())
    run_kep.run_simulation("max_cardinality", 6, 0)
    assert "ERROR" in capsys.readouterr().out
