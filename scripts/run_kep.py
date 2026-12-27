import argparse
import os
import sys

from kep.constants import *

# Import simulators
from kep.simulation import simulator, simulator_static

# Import all policies
from kep.policies import (
    policy_kep_hier_with_wt,
    policy_kep_hier_no_wt,
    policy_kep_max_cardinality,
)

# Configuration Dictionary for each policy
POLICY_CONFIGS = {
    "hier_with_wt": {
        "func": policy_kep_hier_with_wt.solver,
        "folder": "kep_hier_with_wt",
        "name": "HierWithWT",
        "is_static": False
    },
    "hier_no_wt": {
        "func": policy_kep_hier_no_wt.solver,
        "folder": "kep_hier_no_wt",
        "name": "HierNoWT",
        "is_static": False
    },
    "max_cardinality": {
        "func": policy_kep_max_cardinality.solver,
        "folder": "kep_max_cardinality",
        "name": "MaxCardinality",
        "is_static": False
    },
    "static": {
        "func": policy_kep_max_cardinality.solver,
        "folder": "kep_static",
        "name": "Static",
        "is_static": True  # Flag to use simulator_static
    },
    "static_hierarchical": {
        "func": policy_kep_hier_no_wt.solver,
        "folder": "kep_static_hierarchical",
        "name": "StaticHierarchical",
        "is_static": True  # Uses simulator_static with the hierarchical policy without waiting time
    }
}

# Default acceptance percentages to run
DEFAULT_PERCENTAGES = [0, 25, 50, 75, 100]

def get_results_dir(period, results_dir=None):
    """90 days uses 'results'; other intervals use their own folder (e.g. 'results_60day_matchrun')."""
    if results_dir is not None:
        return results_dir
    if period == MATCHING_PERIOD_DAYS:
        return "results"
    return f"results_{period}day_matchrun"

def run_simulation(solver_key, simulyears=None, percentage_immuno=None, period=MATCHING_PERIOD_DAYS,
                   data_dir="data", results_dir=None):
    if solver_key not in POLICY_CONFIGS:
        print(f"Error: Solver '{solver_key}' not found. Choose from: {list(POLICY_CONFIGS.keys())}")
        return

    config = POLICY_CONFIGS[solver_key]

    # Simulation Settings
    n_instances = NUMBER_OF_INSTANCES
    simulyears = simulyears if simulyears is not None else SIMULATION_YEARS
    max_cycle = MAX_CYCLE_LENGTH
    max_chain = MAX_CHAIN_LENGTH
    # If not given as an argument, use the default value from constants.py
    percentage_immuno = percentage_immuno if percentage_immuno is not None else ACCEPTANCE_IMMUNOSUPPRESSION_PERCENTAGE

    # Dynamic output directory based on the chosen solver and percentage
    output_dir = f"./{get_results_dir(period, results_dir)}/{simulyears}_year_simulation/{config['folder']}/{percentage_immuno}_acceptance/"

    # Ensure directory exists
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    print(f"\n--- Running {config['name']} | Acceptance: {percentage_immuno}% | Horizon: {simulyears}y | Period: {period} days ---")
    print(f"Output Directory: {output_dir}")

    for instance_id in range(1, n_instances + 1):
        # Input file paths
        charact_path = f"./{data_dir}/{percentage_immuno}_percentage/pool_{instance_id}.csv"
        graph_path = f"./{data_dir}/arcs_{instance_id}.txt"

        # Output file paths
        results_file = os.path.join(output_dir, f"results_{instance_id}.csv")
        history_file = os.path.join(output_dir, f"history_{instance_id}.csv")
        matched_file = os.path.join(output_dir, f"matched_{instance_id}.csv")
        error_file = os.path.join(output_dir, f"error_{instance_id}.txt")

        # Clear files
        open(results_file, "w").close()
        open(history_file, "w").close()
        open(matched_file, "w").close()
        if os.path.exists(error_file):
            os.remove(error_file)

        # Write header of results file
        with open(results_file, "w") as f:
            f.write("Instance,Period,MaxCycle,MaxChain,Name,Epoch,NNodes,SolverVerts,Transplants,Incompat,Unsolved,Cycles,Chains,Immuno,Timeouts,Compatible_Left,Half_Compatible_Left,AvgWait,IterSolverTime\n")

        print(f"Instance {instance_id}...", end=" ", flush=True)

        # Execute the correct simulator
        if config['is_static']:
            # Static simulator for static solvers
            simulator_static(
                simulyears, charact_path, graph_path,
                max_cycle, max_chain,
                config['func'],  # The solver function
                results_file, matched_file, history_file, error_file,
                instance_id, config['name']
            )
        else:
            # Dynamic simulator
            simulator(
                simulyears, charact_path, graph_path, period,
                max_cycle, max_chain,
                config['func'],  # The solver function
                results_file, matched_file, history_file, error_file,
                instance_id, config['name']
            )
        if os.path.exists(error_file):
            print(f"ERROR (see {error_file})")
        else:
            print("Done.")


def execute_batch(solver_selection, simulyears, percentages, **options):
    """Runs the selected solvers for each of the given acceptance percentages."""
    for pct in percentages:
        print(f"\n=======================================================")
        print(f"       STARTING BATCH FOR {pct}% IMMUNOSUPPRESSION")
        print(f"=======================================================")
        
        if solver_selection == "all":
            for key in POLICY_CONFIGS.keys():
                run_simulation(key, simulyears=simulyears, percentage_immuno=pct, **options)

        elif solver_selection == "all_dynamic":
            for key, config in POLICY_CONFIGS.items():
                if not config['is_static']:
                    run_simulation(key, simulyears=simulyears, percentage_immuno=pct, **options)

        else:
            run_simulation(solver_selection, simulyears=simulyears, percentage_immuno=pct, **options)


if __name__ == "__main__":

    # Check if arguments were passed (Automation Mode)
    if len(sys.argv) > 1:
        parser = argparse.ArgumentParser(description="Run KEP Simulation")
        parser.add_argument("solver", choices=list(POLICY_CONFIGS.keys()) + ["all", "all_dynamic"], help="Which solver to run")
        parser.add_argument("--years", type=int, default=None, help="Simulation years (e.g. 6, 12, 24)")
        parser.add_argument("--percentages", nargs="+", type=int, default=None, 
                            help="List of acceptance percentages (e.g. --percentages 0 25 50 75 100). Default runs all.")
        parser.add_argument("--period", type=int, default=MATCHING_PERIOD_DAYS,
                            help="Days between match runs (e.g. 60, 90, 120). Only affects dynamic solvers.")
        parser.add_argument("--data-dir", default="data", help="Folder with the instances (default: data)")
        parser.add_argument("--results-dir", default=None,
                            help="Output folder (default: results, or results_<period>day_matchrun)")
        args = parser.parse_args()
        if args.data_dir != "data" and args.results_dir is None:
            parser.error("--data-dir requires --results-dir, to avoid overwriting the main results")

        selection = args.solver
        simulyears = args.years
        target_percentages = args.percentages if args.percentages is not None else DEFAULT_PERCENTAGES
        options = {"period": args.period, "data_dir": args.data_dir, "results_dir": args.results_dir}

    # If no arguments passed (Interactive Mode)
    else:
        print("\n--- KEP Simulation Selector ---")
        menu = list(POLICY_CONFIGS.keys()) + ["all", "all_dynamic"]

        for i, opt in enumerate(menu, 1):
            if opt == "all":
                name = "Run ALL Solvers (Static + Dynamic)"
            elif opt == "all_dynamic":
                name = "Run ALL Dynamic Solvers (No Static)"
            else:
                name = POLICY_CONFIGS[opt]['name']

            print(f"{i}. {name} ({opt})")

        try:
            choice = int(input("\nSelect a number to run: "))
            if 1 <= choice <= len(menu):
                selection = menu[choice - 1]
            else:
                print("Invalid selection.")
                sys.exit(1)
        except ValueError:
            print("Please enter a number.")
            sys.exit(1)

        # Choose the percentages in interactive mode
        print("\n--- Acceptance Percentages ---")
        print("1. Run ALL percentages (0, 25, 50, 75, 100)")
        print(f"2. Run only DEFAULT constant ({ACCEPTANCE_IMMUNOSUPPRESSION_PERCENTAGE}%)")
        print("3. Enter custom list (e.g. 0 50 100)")
        
        pct_choice = input("Select option (default 1): ").strip()
        if pct_choice == "2":
            target_percentages = [ACCEPTANCE_IMMUNOSUPPRESSION_PERCENTAGE]
        elif pct_choice == "3":
            raw_input = input("Enter percentages separated by spaces: ")
            target_percentages = [int(x) for x in raw_input.split()]
        else:
            target_percentages = DEFAULT_PERCENTAGES

        simulyears = None
        options = {}

    # Run the simulation for the chosen percentages
    execute_batch(selection, simulyears, target_percentages, **options)
