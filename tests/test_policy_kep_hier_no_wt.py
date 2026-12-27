from unittest.mock import MagicMock, patch

import gurobipy as gp
import pytest

import kep.policies.policy_kep_hier_no_wt as solver_no_wt
from kep.compatibility_graph import Digraph


def test_priority_compatibility_no_wt(load_kep_data):
    """
    Test priority compatibility without waiting time.
    
    Scenario:
    - Cycle A: 0 -> 1 -> 4 -> 0.
      Consists of pairs 0, 1, 4.
      
    - Cycle B: 0 -> 2 -> 3 -> 0.
      Consists of pairs 0, 2, 3.

    All pairs have COMPATIBILITY=1 (Incompatible).
    All pairs have the same waiting time, except pair 2 which has been waiting longer. Since in this solver we do not consider waiting time, it should not affect the outcome.

    Expected Result:
    Cycle A or B should be chosen, because if all pairs have same compatibility and we ignore waiting time, both cycles have equal "normal" weight. 
    However, since we use a random weight tie-breaker, we expect one of the cycles to be chosen based on the random weight assigned.
    """

    # Load the files for the test
    digraph, data = load_kep_data("pool1_test_solver.csv", "arc1_test_solver.txt")

    # Execute the solver
    outputlist, selected_structures = solver_no_wt.solver(digraph, data, max_cycle=3, max_chain=3, state=None)

    print(f"\n[DEBUG] Selected structures: {selected_structures}")

    assert len(outputlist) == 6, "The outputlist should have exactly 6 elements."
    assert outputlist[0] == 7, f"Should have 7 nodes, but got {outputlist[0]}."

    # There should be exactly 1 cycle chosen (because they share node 0, they are mutually exclusive)
    assert len(selected_structures) == 1, "Should have chosen only 1 cycle due to conflict on node 0."

    assert outputlist[4] == 1, "Should have exactly 1 cycle selected."
    assert outputlist[5] == 0, "Should have exactly 0 chains selected."

    cycle = selected_structures[0]

    # Check if the nodes of the winning cycle are exactly {0, 2, 3} or {0, 1, 4} depending on random weight
    assert set(cycle) == {0, 2, 3} or set(cycle) == {0, 1, 4}, \
        f"Priority Error: The solver chose cycle {cycle} instead of cycle [0, 2, 3] or [0, 1, 4]."

    # Since the cycle [0, 2, 3] or [0, 1, 4] has 3 incompatible pairs, the total should be 3.
    assert outputlist[2] == 3, f"Expected to count 3 incompatible pairs, but counted {outputlist[2]}."

def test_priority_incompatible_vs_half(load_kep_data):
    """  
    Test priority compatibility.
    
    Scenario:
    - Cycle A: 0 -> 1 -> 4 -> 0.
      Consists of pairs 0, 1, 4.
      
    - Cycle B: 0 -> 2 -> 3 -> 0.
      Consists of pairs 0, 2, 3.

    All pairs have COMPATIBILITY=1 (Incompatible) except pair 2 which has COMPATIBILITY=2 (Half-Compatible).
    All pairs have the same waiting time, except pair 2 which has been waiting longer. Since in this solver we do not consider waiting time, it should not affect the outcome.

    Expected Result:
    Cycle A has a higher weight and should be chosen, because pair 2 is half-compatibility which makes Cycle B less favorable than Cycle A, which has all incompatible pairs.

    - Chain A: 5 -> 6.
    The solver also returns a chain with an altruistic donor (pair 5) donating to pair 6.
    """

    # Load the files for the test
    digraph, data = load_kep_data("pool2_test_solver.csv", "arc2_test_solver.txt")

    # Execute the solver
    outputlist, selected_structures = solver_no_wt.solver(digraph, data, max_cycle=3, max_chain=3, state=None)

    print(f"\n[DEBUG] Selected structures: {selected_structures}")

    assert len(outputlist) == 6, "The outputlist should have exactly 6 elements."
    assert outputlist[0] == 8, f"Should have 8 nodes, but got {outputlist[0]}."

    # There should be exactly 1 cycle chosen (because they share node 0, they are mutually exclusive) and 1 chain (5->6)
    assert len(selected_structures) == 2, "Should have chosen only 1 cycle due to conflict on node 0, and 1 chain (5->6)."

    assert outputlist[4] == 1, "Should have exactly 1 cycle selected."
    assert outputlist[5] == 1, "Should have exactly 1 chain selected."

    cycle = selected_structures[0]

    # Check if the nodes of the winning cycle are exactly {0, 1, 4}
    assert set(cycle) == {0, 1, 4}, \
        f"Priority Error: The solver chose cycle {cycle} instead of cycle [0, 1, 4] (which has more incompatible pairs)."

    chain = selected_structures[1]

    # Check if the chain is exactly [5, 6]
    assert chain == [5, 6], "Priority Error: The solver chose chain {chain} instead of chain [5, 6]."

    # Since the cycle [0, 1, 4] has 3 incompatible pairs plus the pair 6 from the chain, the total should be 4.
    assert outputlist[2] == 4, f"Expected to count 4 incompatible pairs, but counted {outputlist[2]}."

def test_solver_empty_graph():
    """Tests if the solver handles an empty graph well."""
    g = Digraph()
    g.nv = 0
    g.verts = []

    data = {}

    results, structures = solver_no_wt.solver(g, data, 2, 2, {})

    # Should return zeros and empty list
    assert results == [0, 0, 0, 0, 0, 0], "Expected all zero results for empty graph."
    assert structures == [], "Expected empty structures list for empty graph."

# Function to configure the Gurobi mock
def configure_mock_gurobi(mock_model_class):
    """
    Configure the Gurobi mock to simulate model behavior.
    """
    mock_instance = mock_model_class.return_value
    mock_variable = MagicMock()
    mock_variable.X = 0.0

    mock_instance.addVar.return_value = mock_variable
    mock_instance.addVars.return_value.__getitem__.return_value = mock_variable
    mock_instance.getVars.return_value = [mock_variable]

    return mock_instance

def test_logs_and_reverse_execution(load_kep_data, monkeypatch, capsys):
    digraph, data = load_kep_data("pool2_test_solver.csv", "arc2_test_solver.txt")

    # Make LOG True and REVERSE 1
    monkeypatch.setattr(solver_no_wt, "LOG", True)
    monkeypatch.setattr(solver_no_wt, "REVERSE", 1)

    with patch("kep.policies.policy_kep_hier_no_wt.gp.Model") as MockModel:
        mock_instance = configure_mock_gurobi(MockModel)
        mock_instance.status = gp.GRB.OPTIMAL

        def side_effect_add_var(*args, **kwargs):
            name = kwargs.get('name', '')
            mock_var = MagicMock()
            mock_var.VarName = name

            # Force cycle 0 and chain 0 to be selected
            if name == "c_0" or name == "s_0":
                mock_var.X = 1.0
            else:
                mock_var.X = 0.0
            return mock_var

        mock_instance.addVar.side_effect = side_effect_add_var
        mock_instance.addVars.return_value = {i: MagicMock(X=0.0) for i in range(100)}

        solver_no_wt.solver(digraph, data, max_cycle=3, max_chain=3, state=None)


    captured = capsys.readouterr()

    # Log verifications
    assert "Generating cycles..." in captured.out
    assert "Generating chains..." in captured.out

    # Check if cycle 0 and chain 0 were selected
    assert " > Selected Cycle ID 0:" in captured.out
    assert " > Selected Chain ID 0:" in captured.out

def test_gurobi_infeasible(load_kep_data, monkeypatch, capsys):
    '''
    Test Gurobi infeasibible status handling.
    '''
    digraph, data = load_kep_data("pool2_test_solver.csv", "arc2_test_solver.txt")

    with patch("kep.policies.policy_kep_hier_no_wt.gp.Model") as MockModel:
        mock_instance = MockModel.return_value
        mock_instance.status = gp.GRB.INFEASIBLE
        mock_instance.addVars.return_value = MagicMock()

        with pytest.raises(RuntimeError, match="Infeasible at lex level"):
            solver_no_wt.solver(digraph, data, max_cycle=3, max_chain=3, state=None)

def test_gurobi_timelimit(load_kep_data):
    """
    Test Gurobi status other than OPTIMAL or INFEASIBLE (in this test: TIME_LIMIT).
    This hits the 'continue' statement.
    """
    digraph, data = load_kep_data("pool2_test_solver.csv", "arc2_test_solver.txt")

    with patch("kep.policies.policy_kep_hier_no_wt.gp.Model") as MockModel:
        mock_instance = MockModel.return_value
        mock_instance.status = gp.GRB.TIME_LIMIT
        mock_instance.SolCount = 0

        # Mock addVars so that accessing x[i].X does not fail
        mock_variable = MagicMock()
        mock_variable.X = 0.0
        mock_variable.VarName = "c_0"
        mock_instance.addVar.return_value = mock_variable

        outputlist, selected_structures = solver_no_wt.solver(digraph, data, max_cycle=3, max_chain=3, state=None)

        assert outputlist[3] > 0, "Should have counted unsolved problems due to TIME_LIMIT."

        # The code should continue execution and return a valid list
        assert len(outputlist) == 6, "The outputlist should have exactly 6 elements."

def test_tie_breaking_is_reproducible(build_kep):
    """
    Altruist 0 can donate to any of 8 equal pairs. The same epoch must always give the same choice,
    but the choice should still vary between epochs.
    """
    nodes = [(4, 0.0)] + [(1, 0.0)] * 8
    adj_list = [list(range(1, 9))] + [[] for _ in range(8)]

    def choose(epoch):
        digraph, data = build_kep(nodes, adj_list, epoch=epoch)
        return tuple(solver_no_wt.solver(digraph, data, 3, 3, {})[1][0])

    assert len({choose(1) for _ in range(10)}) == 1, "The same epoch should always give the same result."
    assert len({choose(epoch) for epoch in range(1, 21)}) > 1, "Ties should not always favor the same pair."

def test_time_limit_keeps_priority(build_kep, time_limited_model, monkeypatch):
    """
    If the first level (Incompatible) stops at the time limit with a feasible solution,
    the next levels cannot reduce the value found.

    - Cycle A: 0 <-> 1 (2 incompatible pairs)
    - Cycle B: 0 -> 2 -> 3 -> 0 (1 incompatible and 2 half-compatible pairs)
    """
    digraph, data = build_kep([(1, 0.0), (1, 0.0), (2, 0.0), (2, 0.0)], [[1, 2], [0], [3], [0]])
    monkeypatch.setattr(solver_no_wt.gp, "Model", time_limited_model(limited_call=1))

    outputlist, selected = solver_no_wt.solver(digraph, data, 3, 3, {})

    assert [set(c) for c in selected] == [{0, 1}], "The incompatible pairs should keep their priority."
    assert outputlist[2] == 2, "Should have matched 2 incompatible pairs."
    assert outputlist[3] == 1, "The unsolved level should be counted."

def test_time_limit_in_final_stage_is_counted(build_kep, time_limited_model, monkeypatch):
    """
    With a single class there is 1 lexicographic level, so the 2nd optimization is the final tie-breaker.
    """
    digraph, data = build_kep([(1, 0.0), (1, 0.0)], [[1], [0]])
    monkeypatch.setattr(solver_no_wt.gp, "Model", time_limited_model(limited_call=2))

    outputlist, _ = solver_no_wt.solver(digraph, data, 3, 3, {})

    assert outputlist[3] == 1, "The unsolved final stage should be counted."
