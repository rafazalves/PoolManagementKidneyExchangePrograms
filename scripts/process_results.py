import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import warnings
from scipy import stats

from kep.constants import *

POLICY_CONFIGS = {
    "hier_with_wt": {
        "folder": "kep_hier_with_wt",
        "name": "HierWithWT"
    },
    "hier_no_wt": {
        "folder": "kep_hier_no_wt",
        "name": "HierNoWT"
    },
    "max_cardinality": {
        "folder": "kep_max_cardinality",
        "name": "MaxCardinality"
    },
    "static": {
        "folder": "kep_static",
        "name": "Static"
    },
    "static_hierarchical": {
        "folder": "kep_static_hierarchical",
        "name": "StaticHierarchical"
    }
}

ACCEPTANCE_RATES = [0, 25, 50, 75, 100]
YEARS = [6, 12, 24]

BASE_RESULTS_DIR = "results"
BASE_OUTPUT_DIR = "processed_results"

def compute_ci_95(series):
    clean = series.dropna()
    n = len(clean)
    if n == 0: return 0.0, 0.0, 0.0, 0.0, 0
    mean_val = float(clean.mean())
    if n < 2: return mean_val, 0.0, mean_val, mean_val, n
    std_val = float(clean.std(ddof=1))
    ci_margin = stats.t.ppf(0.975, df=n - 1) * (std_val / np.sqrt(n))
    return mean_val, std_val, mean_val - ci_margin, mean_val + ci_margin, n

def paired_statistical_test(series_a, series_b):
    df_pair = pd.DataFrame({'A': series_a, 'B': series_b}).dropna()
    if len(df_pair) < 2: return np.nan, np.nan, np.nan, np.nan, "ns"
    diff = df_pair['A'] - df_pair['B']
    non_zero_diff = diff[diff != 0]
    if len(non_zero_diff) == 0: return 0.0, 1.0, 0.0, 0.0, "ns"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = stats.wilcoxon(df_pair['A'], df_pair['B'], zero_method='wilcox', alternative='two-sided')
        stat_val, p_val = float(res.statistic), float(res.pvalue)

    std_diff = diff.std(ddof=1)
    cohens_dz = float(diff.mean() / std_diff) if std_diff > 0 else 0.0

    n_nz = len(non_zero_diff)
    ranks = stats.rankdata(np.abs(non_zero_diff))
    rank_biserial = float((np.sum(ranks[non_zero_diff > 0]) - np.sum(ranks[non_zero_diff < 0])) / (n_nz * (n_nz + 1) / 2.0))
    sig = "***" if p_val < 0.001 else ("**" if p_val < 0.01 else ("*" if p_val < 0.05 else "ns"))
    return stat_val, p_val, cohens_dz, rank_biserial, sig

def load_data(input_dir):
    print("Loading Data...")

    # Load Results Files (results_*.csv)
    result_files = glob.glob(os.path.join(input_dir, "results_*.csv"))
    print(f"Found {len(result_files)} results files.")

    results_list = []
    for f in result_files:
        try:
            df = pd.read_csv(f, skipinitialspace=True)
            df.columns = df.columns.str.strip()
            results_list.append(df)
        except Exception as e:
            print(f"Error reading {f}: {e}")

    if results_list:
        results_df = pd.concat(results_list, ignore_index=True)
        results_df = results_df.sort_values(by=['Instance', 'Epoch']).reset_index(drop=True)
    else:
        results_df = pd.DataFrame()

    # Load History Files (history_*.csv)
    history_files = glob.glob(os.path.join(input_dir, "history_*.csv"))
    print(f"Found {len(history_files)} history files.")

    history_list = []
    for f in history_files:
        try:
            df = pd.read_csv(f, skipinitialspace=True)
            df.columns = df.columns.str.strip()
            instance_id = int(os.path.basename(f).split('_')[1].split('.')[0])
            df['Instance'] = instance_id
            history_list.append(df)
        except Exception as e:
            print(f"Error reading {f}: {e}")

    if history_list:
        history_df = pd.concat(history_list, ignore_index=True)
        history_df = history_df.sort_values(by=['Instance', 'Arrival']).reset_index(drop=True)
    else:
        history_df = pd.DataFrame()

    return results_df, history_df

def load_matched_data(input_dir):
    """
    Load the data from matched_*.csv files.
    Expects lines in the format: "Epoch:ID1,ID2,ID3..."
    Ex: "2:4,19,13"
    """
    print("Loading Matched Data...")
    files = glob.glob(os.path.join(input_dir, "matched_*.csv"))
    
    parsed_data = []
    
    for f in files:
        # Extract instance ID from filename (e.g., matched_0.csv -> 0)
        try:
            basename = os.path.basename(f)
            instance_id = int(basename.split('_')[1].split('.')[0])
        except:
            instance_id = 0 # Fallback
            
        with open(f, 'r') as file:
            for line in file:
                line = line.strip()
                if not line or ':' not in line: continue
                
                parts = line.split(':')
                epoch = int(parts[0])
                ids_str = parts[1]

                parsed_data.append({
                    'Instance': instance_id,
                    'Epoch': epoch,
                    'MatchString': ids_str
                })
                
    return pd.DataFrame(parsed_data)

def analyze_performance(results_df, output_dir):
    """
    Analyse the solver's performance (execution time).
    Generate two CSV files:
    1. solver_time_per_instance.csv: Average time per epoch for each instance.
    2. solver_time_summary.csv: Global average, standard deviation, and confidence interval.
    """
    
    # 1. Calculate the average solver time per epoch for each instance
    per_instance_df = results_df.groupby('Instance')['IterSolverTime'].mean().reset_index()
    per_instance_df.rename(columns={'IterSolverTime': 'Avg_Solver_Time_Sec'}, inplace=True)
    
    # Save the per-instance performance data
    per_instance_path = os.path.join(output_dir, 'solver_time_per_instance.csv')
    per_instance_df.to_csv(per_instance_path, index=False)
    print(f"   -> Saved: {per_instance_path}")

    # 2. Calculate global statistics (mean, std, confidence interval)
    mean_val, std_val, ci_lower, ci_upper, count = compute_ci_95(per_instance_df['Avg_Solver_Time_Sec'])

    summary_data = {
        'Metric': ['Solver Time (s)'],
        'Mean': [mean_val],
        'Std_Dev': [std_val],
        'CI_Lower_95': [ci_lower],
        'CI_Upper_95': [ci_upper],
        'N_Instances': [count]
    }
    
    summary_df = pd.DataFrame(summary_data)
    
    # Save the summary performance data
    summary_path = os.path.join(output_dir, 'solver_time_summary.csv')
    summary_df.to_csv(summary_path, index=False)
    print(f"   -> Saved: {summary_path}")

def analyze_outcomes(history_df, output_dir):
    """
    Analyze the outcomes of the matches.
    Generate two CSV files:
    1. outcomes_per_instance.csv: Count of each status (MATCHED, IMMUNO, etc.) and their rates per instance.
    2. outcomes_summary.csv: Global statistics.
    """

    # 1. Initial Filtering (remove altruists)
    if history_df.empty:
        print("   [WARN] No history data to analyze.")
        return

    print("   -> Generating Pairs & Outcomes Analysis...")

    if 'Description' in history_df.columns:
        df_pairs = history_df[history_df['Description'] != 'altruist'].copy()
        print(f"      (Altruists excluded. Analyzed Pairs: {len(df_pairs)})")
    else:
        df_pairs = history_df.copy()

    if df_pairs.empty:
        print("   [WARN] History data is empty after filtering altruists.")
        return

    # 2. Calculate Outcomes per Instance
    outcomes_df = df_pairs.pivot_table(
        index='Instance', 
        columns='Status', 
        aggfunc='size', 
        fill_value=0
    )

    if 'HALF_COMPATIBLE_LEFT' in outcomes_df.columns:
        if 'TIMEOUT' not in outcomes_df.columns:
            outcomes_df['TIMEOUT'] = 0
        outcomes_df['TIMEOUT'] += outcomes_df['HALF_COMPATIBLE_LEFT']

    # Ensure that all expected status columns are present, even if they have zero counts
    expected_statuses = ['MATCHED', 'IMMUNO', 'COMPATIBLE_LEFT', 'TIMEOUT', 'UNMATCHED_END']
    for status in expected_statuses:
        if status not in outcomes_df.columns:
            outcomes_df[status] = 0

    outcomes_df = outcomes_df[expected_statuses].sort_index()

    # 3. Calculate Total Pairs, ATO, and Rates
    outcomes_df['Total_Pairs'] = outcomes_df[expected_statuses].sum(axis=1)
    outcomes_df['ATO'] = outcomes_df['MATCHED'] + outcomes_df['IMMUNO']

    # Rates for each status and ATO
    for status in expected_statuses:
        outcomes_df[f'{status}_Rate'] = outcomes_df[status] / outcomes_df['Total_Pairs']
    outcomes_df['ATO_Rate'] = outcomes_df['ATO'] / outcomes_df['Total_Pairs']

    # Save the per-instance outcomes data
    per_instance_path = os.path.join(output_dir, 'outcomes_per_instance.csv')
    outcomes_df.to_csv(per_instance_path)
    print(f"      -> Saved: {per_instance_path}")

    # 4. Calculate Global Statistics
    summary_list = []
    
    stats_cols = expected_statuses + ['ATO', 'Total_Pairs'] + [f'{s}_Rate' for s in expected_statuses] + ['ATO_Rate']
    
    N = len(outcomes_df)

    for col in stats_cols:
        mean_val, std_val, ci_lower, ci_upper, n_val = compute_ci_95(outcomes_df[col])
        summary_list.append({
            'Metric': col,
            'Mean': mean_val,
            'Std_Dev': std_val,
            'CI_Lower_95': ci_lower,
            'CI_Upper_95': ci_upper,
            'N_Instances': n_val
        })

    summary_df = pd.DataFrame(summary_list)

    # Save the summary outcomes data
    summary_path = os.path.join(output_dir, 'outcomes_summary.csv')
    summary_df.to_csv(summary_path, index=False)
    print(f"      -> Saved: {summary_path}")

def analyze_match_types(history_df, output_dir):
    """
    Analize the structure of the matches:
    1. Cycle vs Chain (How many pairs were matched via cycles vs chains).
    2. Size of Matches (How many pairs in 2-way cycles vs 3-way cycles).
    """
    
    if history_df.empty: 
        return

    print("   -> Generating Match Structure Analysis (Cycles vs Chains)...")

    # Only keep "MATCHED" pairs for this analysis, and exclude altruists
    if 'Description' in history_df.columns:
        df_matched = history_df[
            (history_df['Status'].isin(['MATCHED'])) & 
            (history_df['Description'] != 'altruist')
        ].copy()
    else:
        df_matched = history_df[history_df['Status'].isin(['MATCHED'])].copy()

    if df_matched.empty:
        print("      [WARN] No matches found to analyze types.")
        return

    # 1. Pairs matched via cycles vs chains
    type_counts = df_matched.groupby(['Instance', 'MatchType']).size().unstack(fill_value=0)
    
    # Ensure columns for both Cycle and Chain exist, even if some instances don't have one of them
    for col in ['Cycle', 'Chain']:
        if col not in type_counts.columns:
            type_counts[col] = 0
            
    type_counts['Total_Matched'] = type_counts['Cycle'] + type_counts['Chain']
    type_counts['Cycle_Fraction'] = type_counts['Cycle'] / type_counts['Total_Matched']
    type_counts['Chain_Fraction'] = type_counts['Chain'] / type_counts['Total_Matched']

    # Save per instance data
    type_path = os.path.join(output_dir, 'match_types_per_instance.csv')
    type_counts.to_csv(type_path)

    # 2. Size of Matches (2-way vs 3-way)
    # To analyze the size of matches, we need to group by 'MatchGroup' and 'Epoch' within each instance.
    # Note: MatchGroup is the ID of the cycle/chain.
    
    size_data = []

    for instance_id, group in df_matched.groupby('Instance'):
        # Aggregate by Epoch + MatchType + MatchGroup to count how many pairs are in each cycle/chain
        # Ex: Epoch 1, Cycle, GroupID 5 -> 3 lines (3 pairs in a 3-way cycle)
        sizes = group.groupby(['Epoch', 'MatchType', 'MatchGroup']).size().reset_index(name='Size')
        
        cycles = sizes[sizes['MatchType'] == 'Cycle']
        chains = sizes[sizes['MatchType'] == 'Chain']
        
        # Count how many pairs are in 2-way cycles and how many in 3-way cycles
        pairs_in_2_cycles = cycles[cycles['Size'] == 2]['Size'].sum()
        pairs_in_3_cycles = cycles[cycles['Size'] == 3]['Size'].sum()
        
        # For chains, we can have variable sizes, so we just sum all pairs in chains
        pairs_in_chains = chains['Size'].sum()

        size_data.append({
            'Instance': instance_id,
            'Pairs_in_2_Cycles': pairs_in_2_cycles,
            'Pairs_in_3_Cycles': pairs_in_3_cycles,
            'Pairs_in_Chains': pairs_in_chains,
            'Total_Matched': pairs_in_2_cycles + pairs_in_3_cycles + pairs_in_chains
        })

    size_df = pd.DataFrame(size_data).sort_values(by='Instance')

    # Save per instance data
    size_path = os.path.join(output_dir, 'match_sizes_per_instance.csv')
    size_df.to_csv(size_path, index=False)

    # 3. Global summary of match types and sizes
    summary_list = []
    
    # A. Summarize Types (Cycle vs Chain)
    for col in ['Cycle', 'Chain', 'Chain_Fraction', 'Cycle_Fraction']:
        mean_val, std_val, ci_lower, ci_upper, _ = compute_ci_95(type_counts[col])
        summary_list.append({
            'Metric': f'Type_{col}',
            'Mean': mean_val,
            'Std': std_val,
            'CI_Upper': ci_upper,
            'CI_Lower': ci_lower
        })

    # B. Summarize Sizes (2-way vs 3-way vs Chains)
    for col in ['Pairs_in_2_Cycles', 'Pairs_in_3_Cycles', 'Pairs_in_Chains']:
        mean_val, std_val, ci_lower, ci_upper, _ = compute_ci_95(size_df[col])
        summary_list.append({
            'Metric': f'Size_{col}',
            'Mean': mean_val,
            'Std': std_val,
            'CI_Upper': ci_upper,
            'CI_Lower': ci_lower
        })

    summary_df = pd.DataFrame(summary_list)
    sum_path = os.path.join(output_dir, 'match_structure_summary.csv')
    summary_df.to_csv(sum_path, index=False)
    print(f"      -> Saved: {sum_path}")

def analyze_demographics(history_df, output_dir):
    """
    Analyze the demographics of the pairs (Compatibility, Blood, PRA)
    Generate 2 CSV files for each metric:
    1. demographics_<metric>_per_instance.csv
    2. demographics_<metric>_summary.csv
    """

    if history_df.empty:
        print("   [WARN] No history data.")
        return

    print("   -> Generating Demographics Analysis...")

    if 'Description' in history_df.columns:
        df = history_df[history_df['Description'] != 'altruist'].copy()
    else:
        df = history_df.copy()

    if df.empty:
        return

    # Map the compatibility codes to labels for better readability
    compat_map = {1: 'Incompatible', 2: 'Half-Compatible', 3: 'Compatible'}
    if 'Compatibility' in df.columns:
        df['Compat_Label'] = df['Compatibility'].map(compat_map)
    
    # Create binary columns for each status to facilitate counting
    df['is_matched'] = (df['Status'] == 'MATCHED').astype(int)
    df['is_immuno'] = (df['Status'] == 'IMMUNO').astype(int)
    df['is_timeout'] = df['Status'].isin(['TIMEOUT', 'HALF_COMPATIBLE_LEFT']).astype(int)
    df['is_comp_left'] = (df['Status'] == 'COMPATIBLE_LEFT').astype(int)
    df['is_unmatched'] = (df['Status'] == 'UNMATCHED_END').astype(int)
    all_instances = sorted(df['Instance'].unique())

    # Auxiliary function to process each demographic group and generate the CSV files
    def _process_group(group_cols, filename_suffix):
        # A. Analyze per Instance
        # Aggregate by Instance + group_cols to get counts and rates
        gb = df.groupby(['Instance'] + group_cols)
        
        agg_df = gb.agg(
            Total=('PairID', 'count'),
            Matched=('is_matched', 'sum'),
            Immuno=('is_immuno', 'sum'),
            Compatible_Left=('is_comp_left', 'sum'),
            Timeout=('is_timeout', 'sum'),
            Unmatched_End=('is_unmatched', 'sum')
        ).reset_index()

        # Ensure a complete grid with all instances
        unique_groups = df[group_cols].drop_duplicates().dropna()
        df_inst_grid = pd.DataFrame({'Instance': all_instances, '_k': 1})
        unique_groups['_k'] = 1
        full_grid = pd.merge(df_inst_grid, unique_groups, on='_k').drop('_k', axis=1)
        agg_df = pd.merge(full_grid, agg_df, on=['Instance'] + group_cols, how='left').fillna(0)

        agg_df['KEP_MatchRate'] = np.where(agg_df['Total'] > 0, agg_df['Matched'] / agg_df['Total'], np.nan)
        agg_df['Total_TransplantRate'] = np.where(
            agg_df['Total'] > 0,
            (agg_df['Matched'] + agg_df['Immuno']) / agg_df['Total'],
            np.nan
        )

        inst_path = os.path.join(output_dir, f'demographics_{filename_suffix}_per_instance.csv')
        agg_df.to_csv(inst_path, index=False)

        metrics = ['Total', 'Matched', 'Immuno', 'Compatible_Left', 'Timeout', 'Unmatched_End', 'KEP_MatchRate', 'Total_TransplantRate']
        
        summary_list = []
        
        unique_groups = agg_df[group_cols].drop_duplicates()
        
        for _, row_group in unique_groups.iterrows():
            mask = pd.Series([True] * len(agg_df))
            for col in group_cols:
                mask = mask & (agg_df[col] == row_group[col])
            
            subset = agg_df[mask]
            n_instances = len(subset)

            record = {col: row_group[col] for col in group_cols}
            record['N_Instances'] = n_instances # 100 instances

            for m in metrics:
                mean_val, std_val, ci_lower, ci_upper, _ = compute_ci_95(subset[m])

                record[f'{m}_Mean'] = mean_val
                record[f'{m}_Std'] = std_val
                record[f'{m}_CI_Lower'] = ci_lower
                record[f'{m}_CI_Upper'] = ci_upper
            
            summary_list.append(record)
        
        summary_df = pd.DataFrame(summary_list)
        summary_df = summary_df.sort_values(by=group_cols)

        # Save Summary CSV
        sum_path = os.path.join(output_dir, f'demographics_{filename_suffix}_summary.csv')
        summary_df.to_csv(sum_path, index=False)
        print(f"      -> Saved Analysis: {filename_suffix}")

    # ---------------------------------------------------------
    # Executions for different demographic groupings
    # ---------------------------------------------------------

    # 1. For Compatibility (Incompatible, Half-Compatible, Compatible)
    if 'Compat_Label' in df.columns:
        _process_group(['Compat_Label'], 'compatibility')

    # 2. For Blood Type (A, B, AB, O)
    if 'BloodPatient' in df.columns:
        _process_group(['BloodPatient'], 'blood')

    # 3. For PRA (Low, Medium, High)
    if 'PRA' in df.columns:
        _process_group(['PRA'], 'pra')

    # 4. For Blood + Compatibility (ex: Blood A & Incompatible)
    if 'BloodPatient' in df.columns and 'Compat_Label' in df.columns:
        _process_group(['BloodPatient', 'Compat_Label'], 'blood_and_compat')

    # 5. For PRA + Compatibility (ex: PRA High & Incompatible)
    if 'PRA' in df.columns and 'Compat_Label' in df.columns:
        _process_group(['PRA', 'Compat_Label'], 'pra_and_compat')

def analyze_pool_evolution(results_df, history_df, output_dir):
    """
    Analyze the temporal evolution of the Pool (by Epoch).
    Metrics to analyze:
    All pool sizes count the pairs that take part in each match run (altruistic donors excluded).
    1. Pool_Total: all pairs.
    2. Pool_Incompatible: incompatible pairs.
    3. Pool_Patient_O and Pool_Patient_O_Donor_AB: pairs with blood type O patients (and AB donors).
    4. Timeouts in each epoch.
    """

    if history_df.empty or results_df.empty:
        print("   [WARN] Missing data for pool evolution analysis.")
        return

    print("   -> Generating Pool Evolution Analysis...")

    if 'Description' in history_df.columns:
        hist_pairs = history_df[history_df['Description'] != 'altruist'].copy()
    else:
        hist_pairs = history_df.copy()

    # Define period_days based on the 'Period' column in results_df if it exists, otherwise default to 90
    if 'Period' in results_df.columns:
        period_days = results_df['Period'].iloc[0]
    else:
        period_days = 90 

    # 1. Construct the evolution data by iterating through each instance and epoch
    evolution_data = []

    hist_grouped = hist_pairs.groupby('Instance')
    res_grouped = results_df.groupby('Instance')

    for instance_id, res_group in res_grouped:
        
        if instance_id not in hist_grouped.groups:
            continue
            
        hist_group = hist_grouped.get_group(instance_id)

        # Order by Epoch to ensure we process in the correct temporal order
        res_group = res_group.sort_values('Epoch')

        for _, row in res_group.iterrows():
            epoch = row['Epoch']
            # Current day in the simulation corresponding to this epoch
            current_day = epoch * period_days

            previous_day = current_day - period_days

            # A. Pairs that take part in this match run. Matched and withdrawn pairs are recorded with
            # the day of the match run, so they are still counted (Departure >= current_day)
            active_mask = (hist_group['Arrival'] <= current_day) & (hist_group['Departure'] >= current_day)
            active_pairs = hist_group[active_mask]

            # Total pairs (altruistic donors excluded)
            pool_total = active_pairs.shape[0]

            # Incompatible pairs (Compatibility == 1)
            count_incomp = active_pairs[active_pairs['Compatibility'] == 1].shape[0]

            # Patients with Blood Type O
            count_O = active_pairs[active_pairs['BloodPatient'] == 'O'].shape[0]

            # Patients with Blood Type O + Donor with Blood Type AB
            count_O_AB = active_pairs[
                (active_pairs['BloodPatient'] == 'O') & 
                (active_pairs['BloodDonor'] == 'AB')
            ].shape[0]

            # B. Calculate how many timeouts occurred during this epoch (Departure between previous_day and current_day)
            timeouts_epoch = hist_group[
                (hist_group['Status'].isin(['TIMEOUT', 'HALF_COMPATIBLE_LEFT'])) & 
                (hist_group['Departure'] > previous_day) & 
                (hist_group['Departure'] <= current_day)
            ].shape[0]

            evolution_data.append({
                'Instance': instance_id,
                'Epoch': epoch,
                'Simulation_Day': current_day,
                'Pool_Total': pool_total,
                'Pool_Patient_O': count_O,
                'Pool_Patient_O_Donor_AB': count_O_AB,
                'Pool_Incompatible': count_incomp,
                'Timeouts_In_Epoch': timeouts_epoch
            })

    evo_df = pd.DataFrame(evolution_data)

    if evo_df.empty:
        print("   [WARN] No evolution data generated.")
        return

    # Save the per-instance evolution data
    per_instance_path = os.path.join(output_dir, 'pool_evolution_per_instance.csv')
    evo_df.to_csv(per_instance_path, index=False)

    # 2. Calculate global statistics by Epoch (mean, std, confidence interval)
    summary_list = []
        
    metrics = ['Pool_Total', 'Pool_Patient_O', 'Pool_Patient_O_Donor_AB', 'Pool_Incompatible', 'Timeouts_In_Epoch']
    
    # Aggregate by Epoch
    grouped_epoch = evo_df.groupby('Epoch')

    for epoch, group in grouped_epoch:
        n_instances = len(group)
        record = {'Epoch': epoch, 'Simulation_Day': group['Simulation_Day'].iloc[0], 'N_Instances': n_instances}

        for m in metrics:
            mean_val, std_val, ci_lower, ci_upper, _ = compute_ci_95(group[m])

            record[f'{m}_Mean'] = mean_val
            record[f'{m}_Std'] = std_val
            record[f'{m}_CI_Lower'] = ci_lower
            record[f'{m}_CI_Upper'] = ci_upper
        
        summary_list.append(record)

    summary_df = pd.DataFrame(summary_list)
    
    # Save the summary evolution data
    summary_path = os.path.join(output_dir, 'pool_evolution_summary.csv')
    summary_df.to_csv(summary_path, index=False)
    print(f"      -> Saved: {summary_path}")

def analyze_waiting_times(history_df, output_dir):
    """
    Analyze the waiting times of the matched pairs.
    """

    if history_df.empty:
        print("   [WARN] No history data for waiting times.")
        return

    print("   -> Generating Waiting Times Analysis...")

    if 'Description' in history_df.columns:
        df = history_df[history_df['Description'] != 'altruist'].copy()
    else:
        df = history_df.copy()

    compat_map = {1: 'Incompatible', 2: 'Half-Compatible', 3: 'Compatible'}
    if 'Compatibility' in df.columns:
        df['Compat_Label'] = df['Compatibility'].map(compat_map)

    matched_mask = df['Status'].isin(['MATCHED'])
    df_matched = df[matched_mask].copy()

    if df_matched.empty:
        print("   [WARN] No matches found. Skipping wait time analysis.")
        return

    # Auxiliary function to process waiting times for different groups
    def _process_wait_group(group_cols, filename_suffix):
        if not group_cols:
            gb = df_matched.groupby(['Instance'])
            group_keys = [] 
        else:
            gb = df_matched.groupby(['Instance'] + group_cols)
            group_keys = group_cols

        # A. Per Instance Analysis
        agg_df = gb.agg(
            Count=('WaitTime', 'count'),
            Mean_Wait=('WaitTime', 'mean'),
            Median_Wait=('WaitTime', 'median'),
            Max_Wait=('WaitTime', 'max')
        ).reset_index()

        inst_path = os.path.join(output_dir, f'waittime_{filename_suffix}_per_instance.csv')
        agg_df.to_csv(inst_path, index=False)

        # B. Global Summary
        summary_list = []
        
        if not group_keys:
            unique_groups = [None]
        else:
            unique_groups = agg_df[group_keys].drop_duplicates()
            unique_groups = [row.to_dict() for _, row in unique_groups.iterrows()]

        for group_dict in unique_groups:
            if group_dict is None:
                subset = agg_df
                record = {'Group': 'All Matched'}
            else:
                record = {}
                mask = pd.Series([True] * len(agg_df))
                for k, v in group_dict.items():
                    mask = mask & (agg_df[k] == v)
                    record[k] = v
                subset = agg_df[mask]

            n_instances = len(subset)
            record['N_Instances_With_Matches'] = n_instances

            metrics_to_summarize = ['Mean_Wait', 'Median_Wait', 'Max_Wait']
            
            for m in metrics_to_summarize:
                mean_val, std_val, ci_lower, ci_upper, _ = compute_ci_95(subset[m])

                record[f'{m}_GlobalAvg'] = mean_val
                record[f'{m}_Std'] = std_val
                record[f'{m}_CI_Lower'] = ci_lower
                record[f'{m}_CI_Upper'] = ci_upper

            summary_list.append(record)

        summary_df = pd.DataFrame(summary_list)
        
        if group_keys:
            summary_df = summary_df.sort_values(by=group_keys)

        sum_path = os.path.join(output_dir, f'waittime_{filename_suffix}_summary.csv')
        summary_df.to_csv(sum_path, index=False)
        print(f"      -> Saved Waiting Time Analysis: {filename_suffix}")


    # 1. General (All Matched Pairs)
    _process_wait_group([], 'general')

    # 2. By Compatibility
    if 'Compat_Label' in df.columns:
        _process_wait_group(['Compat_Label'], 'compatibility')

    # 3. By Blood Type divided by Compatibility
    if 'BloodPatient' in df.columns and 'Compat_Label' in df.columns:
        _process_wait_group(['BloodPatient', 'Compat_Label'], 'blood_and_compat')

    # 4. PRA divided by Compatibility
    if 'PRA' in df.columns and 'Compat_Label' in df.columns:
        _process_wait_group(['PRA', 'Compat_Label'], 'pra_and_compat')

def analyze_waiting_times_top_10_percent(history_df, output_dir):
    """
    Analyze the waiting times for the top 10% of pairs with the longest waiting times (Worst Case).
    
    Generate 2 CSV files:
    1. waittime_top10_global_per_instance.csv: Detailed data for each instance.
    2. waittime_top10_global_summary.csv: Global summary.
    """
    
    if history_df.empty:
        print("   [WARN] No history data provided.")
        return

    print("   -> Generating Waiting Times Analysis (Top 10% Worst Cases)...")

    if 'Description' in history_df.columns:
        df = history_df[history_df['Description'] != 'altruist'].copy()
    else:
        df = history_df.copy()

    # Only analyze the waiting times of those who were actually transplanted (MATCHED)
    df = df[df['Status'] == 'MATCHED']

    if df.empty:
        print("   [WARN] No matched pairs found for Top 10% analysis.")
        return

    per_instance_stats = []

    # 1. Processing by Instance
    for instance_id, group in df.groupby('Instance'):
        if group.empty:
            continue

        # Organize the group by WaitTime in descending order to get the worst cases at the top
        group_sorted = group.sort_values(by='WaitTime', ascending=False)
        
        # Count how many pairs are in this instance
        total_pairs = len(group_sorted)
        
        # Calculate how many pairs correspond to the top 10%
        n_top = int(np.ceil(total_pairs * 0.10))
        
        if n_top == 0:
            continue

        # Get the subset of the top 10% worst cases for this instance
        top_10_subset = group_sorted.head(n_top)
        
        s_sum = top_10_subset['WaitTime'].sum()
        s_mean = top_10_subset['WaitTime'].mean()
        s_count = len(top_10_subset)
        s_max = top_10_subset['WaitTime'].max()
        s_min = top_10_subset['WaitTime'].min()
        
        # Store the statistics for this instance
        per_instance_stats.append({
            'Instance': instance_id,
            'Instance_Waiting_Time_Mean': s_mean,
            'Top10_Sum': s_sum,
            'Top10_Count': s_count,
            'Max_WaitTime': s_max,
            'Min_WaitTime': s_min
        })

    if not per_instance_stats:
        print("   [WARN] Could not calculate averages (no data in top 10%).")
        return

    df_per_instance = pd.DataFrame(per_instance_stats)
    df_per_instance = df_per_instance.sort_values(by='Instance')

    # Save the detailed per-instance data
    detailed_path = os.path.join(output_dir, 'waittime_top10_global_per_instance.csv')
    df_per_instance.to_csv(detailed_path, index=False)
    print(f"      -> Saved (Instance Details): {detailed_path}")

    # 2. Calculate global summary statistics based on the per-instance means of the top 10% worst cases
    global_mean, std_val, ci_lower, ci_upper, n_instances = compute_ci_95(
        df_per_instance['Instance_Waiting_Time_Mean']
    )
    sum_of_means = df_per_instance['Instance_Waiting_Time_Mean'].sum()
    global_max = df_per_instance['Max_WaitTime'].max()
    global_min = df_per_instance['Min_WaitTime'].min()

    summary_data = {
        'Global_Mean': [global_mean],
        'Global_Mean_CI_Lower': [ci_lower],
        'Global_Mean_CI_Upper': [ci_upper],
        'Sum_of_Instance_Means': [sum_of_means],
        'N_Instances_Processed': [n_instances],
        'Max_Wait_Global': [global_max],
        'Min_Wait_Global': [global_min]
    }
    
    summary_df = pd.DataFrame(summary_data)
    
    # Save the global summary data
    summary_path = os.path.join(output_dir, 'waittime_top10_global_summary.csv')
    summary_df.to_csv(summary_path, index=False)
    print(f"      -> Saved (Global Summary): {summary_path}")

def analyze_waiting_times_top10_by_compatibility(history_df, output_dir):
    """
    Analyze the waiting times for the top 10% of pairs with the longest waiting times (Worst Case),
    by Compatibility Type.

    Generates 2 CSV files:
    - waittime_top10_compatibility_per_instance.csv
    - waittime_top10_compatibility_summary.csv
    """
    
    if history_df.empty:
        print("   [WARN] No history data provided.")
        return

    print("   -> Generating Waiting Times Analysis by Compatibility (Top 10% Worst Cases)...")

    if 'Description' in history_df.columns:
        df = history_df[history_df['Description'] != 'altruist'].copy()
    else:
        df = history_df.copy()

    # Only keep MATCHED pairs for this analysis
    df = df[df['Status'] == 'MATCHED']

    if df.empty:
        print("   [WARN] No matched pairs found for analysis.")
        return

    # Map the compatibility codes to labels for better readability
    comp_map = {1: 'Incompatible', 2: 'Half-Compatible', 3: 'Compatible'}
    
    per_instance_stats = []

    # 1. Processing by Instance and Compatibility Type
    df = df[df['Compatibility'].isin([1, 2, 3])]

    for (instance_id, comp_type), group in df.groupby(['Instance', 'Compatibility']):
        if group.empty:
            continue

        # Order the group by WaitTime in descending order to get the worst cases at the top
        group_sorted = group.sort_values(by='WaitTime', ascending=False)
        
        # Count how many pairs exist
        total_pairs = len(group_sorted)
        
        # Calculate 10% of the pairs
        n_top = int(np.ceil(total_pairs * 0.10))
        
        if n_top == 0:
            continue

        # Get the subset of the top 10% worst cases for this instance and compatibility type
        top_10_subset = group_sorted.head(n_top)
        
        s_sum = top_10_subset['WaitTime'].sum()
        s_mean = top_10_subset['WaitTime'].mean()
        s_count = len(top_10_subset)
        s_max = top_10_subset['WaitTime'].max()
        s_min = top_10_subset['WaitTime'].min()
        
        comp_label = comp_map.get(comp_type, f"Type_{comp_type}")

        per_instance_stats.append({
            'Instance': instance_id,
            'Compatibility_ID': comp_type,
            'Compatibility': comp_label,
            'Instance_Mean': s_mean,
            'Top10_Sum': s_sum,
            'Top10_Count': s_count,
            'Max_WaitTime': s_max,
            'Min_WaitTime': s_min
        })

    if not per_instance_stats:
        print("   [WARN] Could not calculate averages (no data found).")
        return

    df_per_instance = pd.DataFrame(per_instance_stats)
    # Order by Instance and then by Compatibility ID for better readability
    df_per_instance = df_per_instance.sort_values(by=['Instance', 'Compatibility_ID'])

    detailed_path = os.path.join(output_dir, 'waittime_top10_compatibility_per_instance.csv')
    df_per_instance.to_csv(detailed_path, index=False)
    print(f"      -> Saved (Detailed): {detailed_path}")

    # 2. Calculation of Global Summary
    summary_list = []

    # Iterate through each compatibility type to calculate global statistics
    for comp_id, group_res in df_per_instance.groupby('Compatibility_ID'):
        
        comp_label = group_res['Compatibility'].iloc[0]

        global_mean, std_val, ci_lower, ci_upper, n_instances = compute_ci_95(
            group_res['Instance_Mean']
        )
        sum_of_means = group_res['Instance_Mean'].sum()
        global_max = group_res['Max_WaitTime'].max()
        global_min = group_res['Min_WaitTime'].min()

        summary_list.append({
            'Compatibility_ID': comp_id,
            'Compatibility': comp_label,
            'Global_Mean': global_mean,
            'Global_Mean_CI_Lower': ci_lower,
            'Global_Mean_CI_Upper': ci_upper,
            'Sum_of_Instance_Means': sum_of_means,
            'N_Instances_Processed': n_instances,
            'Max_Wait_Global': global_max,
            'Min_Wait_Global': global_min
        })

    summary_df = pd.DataFrame(summary_list)
    summary_df = summary_df.sort_values(by='Compatibility_ID')

    summary_path = os.path.join(output_dir, 'waittime_top10_compatibility_summary.csv')
    summary_df.to_csv(summary_path, index=False)
    print(f"      -> Saved (Global Summary): {summary_path}")

def analyze_outcomes_binned_histogram_incompatible(history_df, output_dir):
    """
    Generate data for the line graph (frequency histogram) with 90-day bins,
    ONLY for Incompatible pairs (Compatibility = 1).
    Categories:
    1. MATCHED
    2. UNMATCHED_END
    3. TIMEOUT
    """
    print("   -> Generating Binned Histogram Data (Incompatible Only)...")

    if history_df.empty:
        return

    if 'Description' in history_df.columns:
        df = history_df[history_df['Description'] != 'altruist'].copy()
    else:
        df = history_df.copy()

    # Filter only Incompatible pairs (Compatibility == 1)
    if 'Compatibility' not in df.columns:
        print("      [WARN] 'Compatibility' missing. Cannot filter incompatible pairs.")
        return
        
    df = df[df['Compatibility'] == 1].copy()

    # Define bins from 0 to 24 years (in days) with a step of 90 days
    max_days = 24 * 360
    bins = np.arange(0, max_days + 91, 90)

    n_instances = history_df['Instance'].nunique()
    if n_instances == 0: n_instances = 1

    # Separate the DataFrame into the three categories based on 'Status'
    df_matched = df[df['Status'] == 'MATCHED'].copy()
    df_unmatched = df[df['Status'] == 'UNMATCHED_END'].copy()
    df_timeout = df[df['Status'] == 'TIMEOUT'].copy()

    # Auxiliary function to get binned counts for a given subset of data
    def get_binned_counts(sub_df, bins):
        if sub_df.empty:
            return pd.Series(0, index=bins[:-1])
        return pd.cut(sub_df['WaitTime'], bins=bins, labels=bins[:-1], include_lowest=True).value_counts().sort_index()

    counts_matched = get_binned_counts(df_matched, bins)
    counts_unmatched = get_binned_counts(df_unmatched, bins)
    counts_timeout = get_binned_counts(df_timeout, bins)

    hist_df = pd.DataFrame({
        'Bin_Start_Day': counts_matched.index,
        'Count_Matched': counts_matched.values / n_instances,
        'Count_Unmatched': counts_unmatched.values / n_instances,
        'Count_Timeout': counts_timeout.values / n_instances
    })

    # Save CSV
    file_path = os.path.join(output_dir, 'histogram_outcomes_binned_incompatible.csv')
    hist_df.to_csv(file_path, index=False)
    print(f"      -> Saved: {file_path}")

def run_analysis(solver_key):
    # Verify if the provided solver key exists in the configuration
    if solver_key not in POLICY_CONFIGS:
        print(f"Solver key '{solver_key}' not found in configuration.")
        return
    
    config = POLICY_CONFIGS[solver_key]
    solver_name = config['name']
    solver_folder = config['folder']

    print(f"==========================================")
    print(f"Starting Analysis for Solver: {solver_name}")
    print(f"==========================================")

    # 1. Loop for each year scenario
    for year in YEARS:
        print(f"\n>>> Analyzing Year Scenario: {year} Years <<<")

        # 2. Loop for each acceptance rate (0, 25, 50, 75, 100)
        for acceptance in ACCEPTANCE_RATES:
            
            folder_relative_path = f"{year}_year_simulation/{solver_folder}/{acceptance}_acceptance"
            input_dir = os.path.join(BASE_RESULTS_DIR, folder_relative_path)
            output_dir = os.path.join(BASE_OUTPUT_DIR, folder_relative_path)

            if not os.path.exists(input_dir):
                print(f"[SKIP] Folder not found: {input_dir}")
                continue

            print(f"\nProcessing: {year} Years | {acceptance}% Acceptance")
            if not os.path.exists(output_dir):
                os.makedirs(output_dir)

            # Load data
            results_df, history_df = load_data(input_dir)
            matched_df = load_matched_data(input_dir)

            if results_df.empty or history_df.empty or matched_df.empty:
                print(f"      [WARN] No data found for {acceptance}%. Skipping.")
                continue

            # Keep only the pairs that arrived within the horizon (6, 12 or 24 years)
            history_df = history_df[history_df['Arrival'] <= year * 360].copy()
            
            print(" [Running Standard Analysis]")

            analyze_performance(results_df, output_dir)
            analyze_outcomes(history_df, output_dir)
            analyze_match_types(history_df, output_dir)
            analyze_demographics(history_df, output_dir)

            if solver_key != 'static' and solver_key != 'static_hierarchical':
                analyze_waiting_times_top_10_percent(history_df, output_dir)
                analyze_waiting_times_top10_by_compatibility(history_df, output_dir)

                analyze_waiting_times(history_df, output_dir)

                analyze_outcomes_binned_histogram_incompatible(history_df, output_dir)
                
                analyze_pool_evolution(results_df, history_df, output_dir)
            else:
                print("Skipping Pool Evolution for 'static' solver.")

            # ===========================================================================================
            # EXTRA ANALYSIS: (Only for Year 24) AFTER WARM-UP, FIRST 20 EPOCHS & LAST 20 EPOCHS
            # ===========================================================================================
            if year == 24 and solver_key != 'static' and solver_key != 'static_hierarchical':
                # AFTER WARM-UP
                warm_up_epoch = 24
                print(f"\n [EXTRA] Running 'After Warm-Up' Analysis (Epochs > {warm_up_epoch})...")

                # Create Sub-directory for Warm-Up Analysis
                warmup_output_dir = os.path.join(output_dir, "after_warm_up")
                if not os.path.exists(warmup_output_dir):
                    os.makedirs(warmup_output_dir)

                # Filter Data
                results_wu = results_df[results_df['Epoch'] > warm_up_epoch].copy()
                
                if 'Epoch' in history_df.columns:
                    history_wu = history_df[history_df['Epoch'] > warm_up_epoch].copy()
                else:
                    history_wu = history_df.copy() # Fallback

                if not results_wu.empty and not history_wu.empty:
                    analyze_performance(results_wu, warmup_output_dir)
                    analyze_outcomes(history_wu, warmup_output_dir)
                    analyze_match_types(history_wu, warmup_output_dir)
                    analyze_demographics(history_wu, warmup_output_dir)
                    analyze_waiting_times_top_10_percent(history_wu, warmup_output_dir)
                    analyze_waiting_times_top10_by_compatibility(history_wu, warmup_output_dir)
                    analyze_waiting_times(history_wu, warmup_output_dir)
                    print(f"Saved 'After Warm-Up' analysis to: {warmup_output_dir}")
                else:
                    print(" [SKIP] No data left after warm-up filtering.")

                # LAST 20 EPOCHS
                max_epoch = results_df['Epoch'].max()
                cutoff_epoch = max_epoch - 20
                print(f"\n [EXTRA] Running Last 20 Epochs Analysis (Epochs > {cutoff_epoch})...")

                # Create Sub-directory
                last_epochs_output_dir = os.path.join(output_dir, "last_20_epochs")
                if not os.path.exists(last_epochs_output_dir):
                    os.makedirs(last_epochs_output_dir)

                # Filter Data
                results_le = results_df[results_df['Epoch'] > cutoff_epoch].copy()
                
                if 'Epoch' in history_df.columns:
                    history_le = history_df[history_df['Epoch'] > cutoff_epoch].copy()
                else:
                    history_le = history_df.copy() # Fallback

                if not results_le.empty and not history_le.empty:
                    analyze_performance(results_le, last_epochs_output_dir)
                    analyze_outcomes(history_le, last_epochs_output_dir)
                    analyze_match_types(history_le, last_epochs_output_dir)
                    analyze_demographics(history_le, last_epochs_output_dir)
                    analyze_waiting_times_top_10_percent(history_le, last_epochs_output_dir)
                    analyze_waiting_times_top10_by_compatibility(history_le, last_epochs_output_dir)
                    analyze_waiting_times(history_le, last_epochs_output_dir)
                    print(f"Saved 'Last 20 Epochs' analysis to: {last_epochs_output_dir}")
                else:
                    print(" [SKIP] No data left after last 20 epochs filtering.")
                
                # FIRST 20 EPOCHS
                first_epochs = 20
                period = results_df['Period'].iloc[0] if 'Period' in results_df.columns else 90
                cutoff_day = first_epochs * period
                print(f"\n [EXTRA] Running First 20 Epochs Analysis (Epochs <= {first_epochs})...")

                # Create Sub-directory
                first_epochs_output_dir = os.path.join(output_dir, "first_20_epochs")
                if not os.path.exists(first_epochs_output_dir):
                    os.makedirs(first_epochs_output_dir)

                # Filter Data
                results_fe = results_df[results_df['Epoch'] <= first_epochs].copy()

                if 'Epoch' in history_df.columns and not history_df.empty:
                    # Include all pairs that ARRIVED up to the cutoff day
                    history_fe = history_df[history_df['Arrival'] <= cutoff_day].copy()
                    
                    # Ignore future events
                    # If a pair left (Departure) AFTER the cutoff, for this analysis they are still considered present.
                    future_mask = (history_fe['Departure'] > cutoff_day) | (history_fe['Epoch'] > first_epochs)
                    
                    if future_mask.any():
                        # Define status as 'UNMATCHED_END' (they were in the pool at the end of this period)
                        history_fe.loc[future_mask, 'Status'] = 'UNMATCHED_END'
                        history_fe.loc[future_mask, 'WaitTime'] = cutoff_day - history_fe.loc[future_mask, 'Arrival']
                        
                        # Clean information about future events that are not relevant for this period
                        history_fe.loc[future_mask, 'MatchType'] = np.nan
                        history_fe.loc[future_mask, 'MatchGroup'] = np.nan
                        history_fe.loc[future_mask, 'Epoch'] = first_epochs

                else:
                    history_fe = pd.DataFrame()
                    
                    if 'Epoch' in history_df.columns:
                        history_fe = history_df[history_df['Epoch'] <= first_epochs].copy()
                    else:
                        history_fe = history_df.copy() # Fallback

                if not results_fe.empty and not history_fe.empty:
                    analyze_performance(results_fe, first_epochs_output_dir)
                    analyze_outcomes(history_fe, first_epochs_output_dir)
                    analyze_match_types(history_fe, first_epochs_output_dir)
                    analyze_demographics(history_fe, first_epochs_output_dir)
                    analyze_waiting_times_top_10_percent(history_fe, first_epochs_output_dir)
                    analyze_waiting_times_top10_by_compatibility(history_fe, first_epochs_output_dir)
                    analyze_waiting_times(history_fe, first_epochs_output_dir)
                    print(f"Saved 'First 20 Epochs' analysis to: {first_epochs_output_dir}")
                else:
                    print(" [SKIP] No data left after first 20 epochs filtering.")            

    print(f"\nResults for {solver_name} processed successfully.")

def _apply_holm_correction(df_res, group_cols):
    if df_res.empty:
        return df_res
    df_res['p_adj_holm'] = np.nan
    for _, idx in df_res.groupby(group_cols).groups.items():
        pvals = df_res.loc[idx, 'p_value'].values
        valid_mask = ~np.isnan(pvals)
        if not np.any(valid_mask):
            continue
        valid_p = pvals[valid_mask]
        m = len(valid_p)
        order = np.argsort(valid_p)
        sorted_p = valid_p[order]
        adj_sorted = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * sorted_p))
        adj_valid = np.empty_like(adj_sorted)
        adj_valid[order] = adj_sorted
        full_adj = np.full(len(pvals), np.nan)
        full_adj[valid_mask] = adj_valid
        df_res.loc[idx, 'p_adj_holm'] = full_adj

    df_res['Significance_Holm'] = df_res['p_adj_holm'].apply(
        lambda p: "ns" if pd.isna(p) else ("***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns")))
    )
    return df_res

def run_statistical_comparisons():
    stats_output_dir = os.path.join(BASE_OUTPUT_DIR, "statistical_tests")
    os.makedirs(stats_output_dir, exist_ok=True)
    policy_pairs = [
        ("hier_with_wt", "max_cardinality"), ("hier_no_wt", "max_cardinality"), ("hier_with_wt", "hier_no_wt"),
        ("static", "hier_with_wt"), ("static", "hier_no_wt"), ("static", "max_cardinality"),
        ("static_hierarchical", "hier_with_wt"), ("static_hierarchical", "hier_no_wt"),
        ("static", "static_hierarchical")
    ]
    regimes_24y = ["full", "after_warm_up", "first_20_epochs", "last_20_epochs"]

    def _compare_dirs(records_list, meta, d_a, d_b, label_a, label_b):
        if not (os.path.exists(d_a) and os.path.exists(d_b)):
            return

        def _add_test(cat, sub, met, s_a, s_b):
            df_pair = pd.DataFrame({'A': s_a, 'B': s_b}).dropna()
            n_paired = len(df_pair)
            ma, stda, cila, ciua, _ = compute_ci_95(df_pair['A'])
            mb, stdb, cilb, ciub, _ = compute_ci_95(df_pair['B'])
            mdiff, _, cild, ciud, _ = compute_ci_95(df_pair['A'] - df_pair['B'])
            w, p, dz, r_rb, sig = paired_statistical_test(df_pair['A'], df_pair['B'])
            fmt = ".4f" if "Rate" in met else ".2f"
            rec = dict(meta)
            rec.update({
                'Category': cat, 'Subgroup': sub, 'Metric': met, 'N_Paired': n_paired,
                'Group_A': label_a, 'Mean_A': ma, 'Std_A': stda, 'CI95_A': f"[{cila:{fmt}}, {ciua:{fmt}}]",
                'Group_B': label_b, 'Mean_B': mb, 'Std_B': stdb, 'CI95_B': f"[{cilb:{fmt}}, {ciub:{fmt}}]",
                'Mean_Diff': mdiff, 'CI95_Diff': f"[{cild:{fmt}}, {ciud:{fmt}}]",
                'Wilcoxon_Stat': w, 'p_value': p, 'Significance': sig,
                'Cohens_dz': dz, 'Rank_Biserial_r': r_rb
            })
            records_list.append(rec)

        # 1. Global Outcomes
        fa, fb = os.path.join(d_a, "outcomes_per_instance.csv"), os.path.join(d_b, "outcomes_per_instance.csv")
        if os.path.exists(fa) and os.path.exists(fb):
            dfa, dfb = pd.read_csv(fa).set_index('Instance'), pd.read_csv(fb).set_index('Instance')
            for c in ['MATCHED', 'IMMUNO', 'ATO', 'COMPATIBLE_LEFT', 'TIMEOUT', 'MATCHED_Rate', 'TIMEOUT_Rate', 'ATO_Rate']:
                if c in dfa.columns and c in dfb.columns:
                    _add_test('Global_Outcomes', 'All', c, dfa[c], dfb[c])

        # 2. Demographics
        for suf, gcol in [('compatibility', 'Compat_Label'), ('blood', 'BloodPatient'), ('pra', 'PRA')]:
            fa, fb = os.path.join(d_a, f"demographics_{suf}_per_instance.csv"), os.path.join(d_b, f"demographics_{suf}_per_instance.csv")
            if os.path.exists(fa) and os.path.exists(fb):
                dfa, dfb = pd.read_csv(fa), pd.read_csv(fb)
                for gval in dfa[gcol].dropna().unique():
                    sa, sb = dfa[dfa[gcol] == gval].set_index('Instance'), dfb[dfb[gcol] == gval].set_index('Instance')
                    for c in ['Matched', 'Immuno', 'Compatible_Left', 'Timeout', 'KEP_MatchRate', 'Total_TransplantRate']:
                        if c in sa.columns and c in sb.columns:
                            _add_test(f'Demographics_{suf}', gval, c, sa[c], sb[c])

        # 2B. Combined Demographics (Blood+Compat and PRA+Compat - RQ2)
        for suf, col1, col2 in [('blood_and_compat', 'BloodPatient', 'Compat_Label'), ('pra_and_compat', 'PRA', 'Compat_Label')]:
            fa, fb = os.path.join(d_a, f"demographics_{suf}_per_instance.csv"), os.path.join(d_b, f"demographics_{suf}_per_instance.csv")
            if os.path.exists(fa) and os.path.exists(fb):
                dfa, dfb = pd.read_csv(fa), pd.read_csv(fb)
                for (v1, v2), sa_grp in dfa.groupby([col1, col2]):
                    sb_grp = dfb[(dfb[col1] == v1) & (dfb[col2] == v2)]
                    sa, sb = sa_grp.set_index('Instance'), sb_grp.set_index('Instance')
                    for c in ['Matched', 'Timeout', 'KEP_MatchRate']:
                        if c in sa.columns and c in sb.columns:
                            _add_test(f'Demographics_{suf}', f"{v1}_{v2}", c, sa[c], sb[c])

        # 3. Tempos de Espera (Geral, Compatibilidade, Combinados e Top 10%)
        fa, fb = os.path.join(d_a, "waittime_general_per_instance.csv"), os.path.join(d_b, "waittime_general_per_instance.csv")
        if os.path.exists(fa) and os.path.exists(fb):
            dfa, dfb = pd.read_csv(fa).set_index('Instance'), pd.read_csv(fb).set_index('Instance')
            for c in ['Mean_Wait', 'Median_Wait', 'Max_Wait']:
                if c in dfa.columns and c in dfb.columns:
                    _add_test('WaitingTime_General', 'All', c, dfa[c], dfb[c])

        fa, fb = os.path.join(d_a, "waittime_compatibility_per_instance.csv"), os.path.join(d_b, "waittime_compatibility_per_instance.csv")
        if os.path.exists(fa) and os.path.exists(fb):
            dfa, dfb = pd.read_csv(fa), pd.read_csv(fb)
            for clbl in dfa['Compat_Label'].dropna().unique():
                sa, sb = dfa[dfa['Compat_Label'] == clbl].set_index('Instance'), dfb[dfb['Compat_Label'] == clbl].set_index('Instance')
                for c in ['Mean_Wait', 'Median_Wait', 'Max_Wait']:
                    if c in sa.columns and c in sb.columns:
                        _add_test('WaitingTime_Compatibility', clbl, c, sa[c], sb[c])

        for suf, col1, col2 in [('blood_and_compat', 'BloodPatient', 'Compat_Label'), ('pra_and_compat', 'PRA', 'Compat_Label')]:
            fa, fb = os.path.join(d_a, f"waittime_{suf}_per_instance.csv"), os.path.join(d_b, f"waittime_{suf}_per_instance.csv")
            if os.path.exists(fa) and os.path.exists(fb):
                dfa, dfb = pd.read_csv(fa), pd.read_csv(fb)
                for (v1, v2), sa_grp in dfa.groupby([col1, col2]):
                    sb_grp = dfb[(dfb[col1] == v1) & (dfb[col2] == v2)]
                    sa, sb = sa_grp.set_index('Instance'), sb_grp.set_index('Instance')
                    for c in ['Mean_Wait', 'Median_Wait', 'Max_Wait']:
                        if c in sa.columns and c in sb.columns:
                            _add_test(f'WaitingTime_{suf}', f"{v1}_{v2}", c, sa[c], sb[c])

        fa, fb = os.path.join(d_a, "waittime_top10_global_per_instance.csv"), os.path.join(d_b, "waittime_top10_global_per_instance.csv")
        if os.path.exists(fa) and os.path.exists(fb):
            dfa, dfb = pd.read_csv(fa).set_index('Instance'), pd.read_csv(fb).set_index('Instance')
            if 'Instance_Waiting_Time_Mean' in dfa.columns and 'Instance_Waiting_Time_Mean' in dfb.columns:
                _add_test('WaitingTime_Top10_Worst', 'All', 'Top10_Mean_Wait', dfa['Instance_Waiting_Time_Mean'], dfb['Instance_Waiting_Time_Mean'])

        fa, fb = os.path.join(d_a, "waittime_top10_compatibility_per_instance.csv"), os.path.join(d_b, "waittime_top10_compatibility_per_instance.csv")
        if os.path.exists(fa) and os.path.exists(fb):
            dfa, dfb = pd.read_csv(fa), pd.read_csv(fb)
            for clbl in dfa['Compatibility'].dropna().unique():
                sa, sb = dfa[dfa['Compatibility'] == clbl].set_index('Instance'), dfb[dfb['Compatibility'] == clbl].set_index('Instance')
                _add_test('WaitingTime_Top10_Worst', clbl, 'Top10_Mean_Wait', sa['Instance_Mean'], sb['Instance_Mean'])

    # --- A. Comparisons between Policies (fixed acceptance rate) ---
    policy_records = []
    for year in YEARS:
        for regime in (regimes_24y if year == 24 else ["full"]):
            for acc in ACCEPTANCE_RATES:
                for p_a, p_b in policy_pairs:
                    if regime != "full" and ("static" in p_a or "static" in p_b):
                        continue
                    d_a = os.path.join(BASE_OUTPUT_DIR, f"{year}_year_simulation/{POLICY_CONFIGS[p_a]['folder']}/{acc}_acceptance")
                    d_b = os.path.join(BASE_OUTPUT_DIR, f"{year}_year_simulation/{POLICY_CONFIGS[p_b]['folder']}/{acc}_acceptance")
                    if regime != "full":
                        d_a, d_b = os.path.join(d_a, regime), os.path.join(d_b, regime)
                    _compare_dirs(
                        policy_records,
                        {'Year': year, 'Regime': regime, 'Acceptance': acc},
                        d_a, d_b, POLICY_CONFIGS[p_a]['name'], POLICY_CONFIGS[p_b]['name']
                    )

    if policy_records:
        df_pol = _apply_holm_correction(pd.DataFrame(policy_records), ['Year', 'Regime', 'Acceptance', 'Category', 'Subgroup', 'Metric'])
        out_file = os.path.join(stats_output_dir, "wilcoxon_paired_comparisons_policies.csv")
        df_pol.to_csv(out_file, index=False)
        print(f"\n-> Saved tests between policies: {out_file}")

    # --- B. Comparisons between Acceptance Rates (p=0% vs p>0% within each policy - RQ3) ---
    acc_records = []
    for year in YEARS:
        for regime in (regimes_24y if year == 24 else ["full"]):
            for p_key, p_cfg in POLICY_CONFIGS.items():
                if regime != "full" and "static" in p_key:
                    continue
                d_base = os.path.join(BASE_OUTPUT_DIR, f"{year}_year_simulation/{p_cfg['folder']}/0_acceptance")
                if regime != "full":
                    d_base = os.path.join(d_base, regime)
                for acc in [a for a in ACCEPTANCE_RATES if a > 0]:
                    d_acc = os.path.join(BASE_OUTPUT_DIR, f"{year}_year_simulation/{p_cfg['folder']}/{acc}_acceptance")
                    if regime != "full":
                        d_acc = os.path.join(d_acc, regime)
                    _compare_dirs(
                        acc_records,
                        {'Year': year, 'Regime': regime, 'Policy': p_cfg['name']},
                        d_acc, d_base, f"{acc}%", "0%"
                    )

    if acc_records:
        df_acc = _apply_holm_correction(pd.DataFrame(acc_records), ['Year', 'Regime', 'Policy', 'Category', 'Subgroup', 'Metric'])
        out_file_acc = os.path.join(stats_output_dir, "wilcoxon_paired_comparisons_acceptance_rq3.csv")
        df_acc.to_csv(out_file_acc, index=False)
        print(f"-> Saved tests between acceptance rates (RQ3): {out_file_acc}")

    # --- C. Comparisons between Phases (Last 20 Epochs vs First 20 Epochs within each policy) ---
    phase_records = []
    if 24 in YEARS:
        for acc in ACCEPTANCE_RATES:
            for p_key, p_cfg in POLICY_CONFIGS.items():
                if "static" in p_key:
                    continue
                base_dir = os.path.join(BASE_OUTPUT_DIR, f"24_year_simulation/{p_cfg['folder']}/{acc}_acceptance")
                d_last = os.path.join(base_dir, "last_20_epochs")
                d_first = os.path.join(base_dir, "first_20_epochs")
                _compare_dirs(
                    phase_records,
                    {'Year': 24, 'Acceptance': acc, 'Policy': p_cfg['name']},
                    d_last, d_first, "last_20_epochs", "first_20_epochs"
                )

    if phase_records:
        df_phase = _apply_holm_correction(pd.DataFrame(phase_records), ['Year', 'Acceptance', 'Category', 'Subgroup', 'Metric'])
        out_file_phase = os.path.join(stats_output_dir, "wilcoxon_paired_comparisons_phases.csv")
        df_phase.to_csv(out_file_phase, index=False)
        print(f"-> Saved tests between phases (Last 20 vs First 20): {out_file_phase}")

if __name__ == "__main__":

    # Same selection logic as run_kep.py
    selection = None

    # Argument Mode
    if len(sys.argv) > 1:
        parser = argparse.ArgumentParser(description="Analyze KEP Results")
        parser.add_argument(
            "solver",
            choices=list(POLICY_CONFIGS.keys()) + ["all", "stats"],
            help="Which solver to analyze (or 'all' / 'stats')"
        )
        parser.add_argument(
            "--input-dir",
            default=BASE_RESULTS_DIR,
            help="Base results directory (e.g., results, results_60, results_120)"
        )
        parser.add_argument(
            "--output-dir",
            default=BASE_OUTPUT_DIR,
            help="Base output directory (e.g., processed_results, processed_results_60)"
        )
        args = parser.parse_args()
        selection = args.solver
        BASE_RESULTS_DIR = args.input_dir
        BASE_OUTPUT_DIR = args.output_dir

    # Interactive Mode
    else:
        print("\n--- KEP Analysis Selector ---")
        options = list(POLICY_CONFIGS.keys()) + ["all", "stats"]

        for i, opt in enumerate(options, 1):
            if opt == "all":
                name = "Analyze All Solvers + Statistical Tests"
            elif opt == "stats":
                name = "Run Statistical Tests Only"
            else:
                name = POLICY_CONFIGS[opt]['name']
            print(f"{i}. {name} ({opt})")

        try:
            choice = int(input("\nSelect a number to analyze: "))
            if 1 <= choice <= len(options):
                selection = options[choice - 1]
            else:
                print("Invalid selection.")
                sys.exit(1)
        except ValueError:
            print("Please enter a number.")
            sys.exit(1)

    # Execution
    if selection == "all":
        for key in POLICY_CONFIGS.keys():
            run_analysis(key)
        run_statistical_comparisons()
    elif selection == "stats":
        run_statistical_comparisons()
    else:
        run_analysis(selection)
