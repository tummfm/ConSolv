"""
Combined Error Analysis Plots
This script merges multiple error analysis cells into a single comprehensive visualization.
Plots: 1) Errors by Functional Group
       2) Errors by Heavy Atom Count
       3) Errors by Solvent Category
       4) Errors by Solvent Functional Group
All plots include training sample count bars on twin axes.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from collections import defaultdict, OrderedDict
import sys
from rdkit import Chem
from matplotlib.colors import Normalize, LogNorm
from matplotlib import cm
import json

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from postprocess.utils import combined_freesolv_solvatum

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def classify_molecule(smiles):
    """
    Classifies a molecule into a functional group based on its SMILES string.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "Unclassified"

    # Define SMARTS patterns for functional groups (from simple to complex)
    functional_groups = {
        "Carboxylic acid ester": "[CX3](=O)[O][C]",
        "Aldehyde": "[CH1](=O)",
        "Ketone": "[CX3](=O)[C]",
        "Primary alcohol": "[CH2][OH]",
        "Primary amine": "[N;H2;!$(N-[CX3](=O))]",
        "Alkene": "C=C",
        "Phenol or hydroxyhetarene": "[c][OH]",
        "Aryl chloride": "[c][Cl]",
        "Alkyl chloride": "[C!R][Cl]",
        "Dialkyl ether": "[C]-[O]-[C]",
        "Aromatic": "a",
        "Alkane": "[CH4,CH3,CH2,CH]",
    }

    compiled_patterns = {group: Chem.MolFromSmarts(pattern) for group, pattern in functional_groups.items()}

    for group, pattern_mol in compiled_patterns.items():
        if mol.HasSubstructMatch(pattern_mol):
            return group

    return "Other"


def count_heavy_atoms(smiles):
    """
    Counts the number of heavy atoms in a molecule from its SMILES string.
    Returns None if the SMILES is invalid.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return mol.GetNumHeavyAtoms()


def get_heavy_atom_group(count, bin_size=4):
    """
    Categorizes a heavy atom count into a binned group string.
    For example, with bin_size=4, a count of 7 goes into group "4-7".
    """
    if count is None:
        return None
    # Special case for the first bin to match "0-3" from the prompt
    if count < bin_size:
        return f"0-{bin_size-1}"

    start = (count // bin_size) * bin_size
    end = start + bin_size - 1
    return f"{start}-{end}"


TRAINING_TASK_LIST = [
    2, 3, 95, 4, 5, 6, 63, 80, 97, 7, 86, 50, 8, 65, 9, 10, 11, 14, 15, 67,
    16, 17, 103, 52, 53, 19, 61, 69, 88, 23, 24, 25, 28, 29, 30, 31, 71, 72,
    107, 54, 33, 109, 34, 55, 56, 38, 41, 59, 74, 78, 42, 43, 44, 45, 58,
    57, 83, 93, 66, 18, 12, 40, 20, 46, 49, 39,
]


def load_smiles_mappings():
    """Load molecule and solvent SMILES mappings from the shared CSV file."""
    csv_path = Path("/ds/project/linying/Datasets/conditional_solvent/smiles.csv")
    smiles_df = pd.read_csv(csv_path, delimiter=';')
    mol_id_to_smiles = smiles_df.drop_duplicates(subset='mol_id').set_index('mol_id')['solute_smiles'].to_dict()
    task_to_smiles = smiles_df.drop_duplicates(subset='solvent_id').set_index('solvent_id')['solvent_smiles'].to_dict()
    return mol_id_to_smiles, task_to_smiles


def load_training_split():
    """Load the training split from the combined FreeSolv/Solvatum dataset."""
    dataset, _ = combined_freesolv_solvatum.download_combined(
        "/ds/project/linying/Datasets",
        fractional=False,
        split="stratified",
    )
    training_split = dataset["training"]
    task_mask = np.isin(np.asarray(training_split["task"]), np.asarray(TRAINING_TASK_LIST))
    return {key: np.asarray(value)[task_mask] for key, value in training_split.items()}


# ============================================================================
# DATA LOADING AND PROCESSING
# ============================================================================

def load_test_results(eval_dir):
    """Load test results from evaluation directory."""
    results_path = Path(eval_dir) / "test_results.json"
    if results_path.exists():
        with open(results_path, 'r') as f:
            return json.load(f)
    return {}

def load_test_results_from_dir(eval_dir):
    """Load test results from a single directory (predictions.json)."""
    results_path = Path(eval_dir) / "predictions.json"
    if results_path.exists():
        with open(results_path, 'r') as f:
            return json.load(f)
    return {}

def load_training_results(eval_dir):
    """Load training results from evaluation directory."""
    results_path = Path(eval_dir) / "training_results.json"
    if results_path.exists():
        with open(results_path, 'r') as f:
            return json.load(f)
    return {}

def load_training_results_from_dir(eval_dir):
    """Load training results from a single directory."""
    results_path = Path(eval_dir) / "training_results.json"
    if results_path.exists():
        with open(results_path, 'r') as f:
            return json.load(f)
    return {}

def load_mol_id_to_smiles(eval_dir):
    """Load molecule ID to SMILES mapping."""
    mapping_path = Path(eval_dir) / "mol_id_to_smiles.json"
    if mapping_path.exists():
        with open(mapping_path, 'r') as f:
            return json.load(f)
    return {}

def load_mol_id_to_smiles_combined(eval_dir_list):
    """Load molecule ID to SMILES mapping from first directory."""
    if eval_dir_list:
        mapping_path = Path(eval_dir_list[0]) / "mol_id_to_smiles.json"
        if mapping_path.exists():
            with open(mapping_path, 'r') as f:
                return json.load(f)
    return {}

def load_task_to_smiles(eval_dir):
    """Load task to SMILES mapping for solvent molecules."""
    mapping_path = Path(eval_dir) / "task_to_smiles.json"
    if mapping_path.exists():
        with open(mapping_path, 'r') as f:
            return json.load(f)
    return {}

def load_task_to_smiles_combined(eval_dir_list):
    """Load task to SMILES mapping from first directory."""
    if eval_dir_list:
        mapping_path = Path(eval_dir_list[0]) / "task_to_smiles.json"
        if mapping_path.exists():
            with open(mapping_path, 'r') as f:
                return json.load(f)
    return {}

# ============================================================================
# ERROR CALCULATION FUNCTIONS
# ============================================================================
def load_combined_results(eval_dir_list):
    """
    Load and combine results from multiple evaluation directories.
    Matches the notebook's approach of using .update() to merge dictionaries.
    
    Parameters
    -----------
    eval_dir_list : list
        List of evaluation directory paths
        
    Returns
    --------
    combined_test_results, combined_training_results : dict, dict
    """
    combined_test_results = {}
    combined_training_results = {}

    for eval_dir in eval_dir_list:
        print(f"  Loading from {Path(eval_dir).name}...")
        
        # Load test results (predictions.json)
        test_results = load_test_results_from_dir(eval_dir)
        if test_results:
            combined_test_results.update(test_results)
            print(f"    - Loaded {len(test_results)} test results")
        
        # Load training results
        training_results = load_training_results_from_dir(eval_dir)
        if training_results:
            combined_training_results.update(training_results)
            print(f"    - Loaded {len(training_results)} training results")

    return combined_test_results, combined_training_results


# ============================================================================
# ERROR CALCULATION FUNCTIONS
# ============================================================================
def calculate_errors_by_functional_group(test_results, mol_id_to_smiles, scale_U):
    """Calculate errors grouped by functional group."""
    errors_by_functional_group = defaultdict(list)

    for result in test_results.values():
        mol_id = result.get("mol_id")
        smiles = mol_id_to_smiles.get(mol_id)

        if smiles:
            group = classify_molecule(smiles)
            prediction = result.get("predicted", 0) / scale_U
            reference = result.get("reference", 0) / scale_U
            error = abs(prediction - reference)
            errors_by_functional_group[group].append(error)

    return errors_by_functional_group


def calculate_training_counts_by_functional_group(training_split, mol_id_to_smiles):
    """Calculate training sample counts by functional group."""
    training_counts = defaultdict(int)

    for mol_id in training_split["mol_id"]:
        smiles = mol_id_to_smiles.get(mol_id)

        if smiles:
            group = classify_molecule(smiles)
            training_counts[group] += 1

    return training_counts


def calculate_errors_by_heavy_atom_count(test_results, mol_id_to_smiles, scale_U):
    """Calculate errors grouped by heavy atom count."""
    errors_by_group = defaultdict(list)

    for result in test_results.values():
        mol_id = result.get("mol_id")
        smiles = mol_id_to_smiles.get(mol_id)

        if smiles:
            heavy_atom_count = count_heavy_atoms(smiles)
            group = get_heavy_atom_group(heavy_atom_count)

            if group is not None:
                prediction = result.get("predicted", 0) / scale_U
                reference = result.get("reference", 0) / scale_U
                error = abs(prediction - reference)
                errors_by_group[group].append(error)

    return errors_by_group


def calculate_training_counts_by_heavy_atom_group(training_split, mol_id_to_smiles):
    """Calculate training sample counts by heavy atom group."""
    training_counts = defaultdict(int)

    for mol_id in training_split["mol_id"]:
        smiles = mol_id_to_smiles.get(mol_id)

        if smiles:
            heavy_atom_count = count_heavy_atoms(smiles)
            group = get_heavy_atom_group(heavy_atom_count)
            if group is not None:
                training_counts[group] += 1

    return training_counts


def calculate_errors_by_solvent_category(test_results, scale_U):
    """Calculate errors grouped by solvent category."""
    water = [1]
    non_aqua_polar = [2, 4, 5, 14, 19, 20, 22, 26, 28, 29, 31, 33, 34, 36, 41, 42, 48, 49, 59, 60, 62, 63, 64, 68, 71, 84, 85, 87, 88, 89, 90, 100, 109, 110, 115, 116, 124, 137, 138, 139, 140, 141, 142]
    polar_aprotic = [3, 7, 12, 43, 44, 50, 51, 53, 54, 55, 56, 57, 58, 61, 65, 66, 67, 70, 72, 73, 74, 75, 76, 78, 79, 80, 81, 82, 86, 91, 92, 94, 95, 96, 97, 98, 99, 101, 103, 104, 105, 106, 107, 108, 111, 112, 113, 114, 117, 118, 119, 121, 122, 123, 125, 127, 128, 129, 130, 133, 134, 135, 136, 143, 144, 145, 146, 147]
    non_polar = [6, 8, 9, 10, 11, 13, 15, 16, 17, 18, 21, 23, 24, 25, 27, 30, 32, 35, 37, 38, 39, 40, 45, 46, 52, 69, 77, 83, 93, 102, 120, 126, 132]

    errors_by_category = {
        "Water": [],
        "Non-aqueous polar protic": [],
        "Polar aprotic": [],
        "Non-Polar": []
    }

    for result in test_results.values():
        prediction = result.get("predicted", 0) / scale_U
        reference = result.get("reference", 0) / scale_U
        task = result.get("task", -1)
        error = abs(prediction - reference)

        if task in water:
            errors_by_category["Water"].append(error)
        elif task in non_aqua_polar:
            errors_by_category["Non-aqueous polar protic"].append(error)
        elif task in polar_aprotic:
            errors_by_category["Polar aprotic"].append(error)
        elif task in non_polar:
            errors_by_category["Non-Polar"].append(error)

    return errors_by_category


def calculate_training_counts_by_solvent_category(training_split, scale_U):
    """Calculate training sample counts by solvent category."""
    water = [1]
    non_aqua_polar = [2, 4, 5, 14, 19, 20, 22, 26, 28, 29, 31, 33, 34, 36, 41, 42, 48, 49, 59, 60, 62, 63, 64, 68, 71, 84, 85, 87, 88, 89, 90, 100, 109, 110, 115, 116, 124, 137, 138, 139, 140, 141, 142]
    polar_aprotic = [3, 7, 12, 43, 44, 50, 51, 53, 54, 55, 56, 57, 58, 61, 65, 66, 67, 70, 72, 73, 74, 75, 76, 78, 79, 80, 81, 82, 86, 91, 92, 94, 95, 96, 97, 98, 99, 101, 103, 104, 105, 106, 107, 108, 111, 112, 113, 114, 117, 118, 119, 121, 122, 123, 125, 127, 128, 129, 130, 133, 134, 135, 136, 143, 144, 145, 146, 147]
    non_polar = [6, 8, 9, 10, 11, 13, 15, 16, 17, 18, 21, 23, 24, 25, 27, 30, 32, 35, 37, 38, 39, 40, 45, 46, 52, 69, 77, 83, 93, 102, 120, 126, 132]

    training_counts = {
        "Water": 0,
        "Non-aqueous polar protic": 0,
        "Polar aprotic": 0,
        "Non-Polar": 0
    }

    for task in training_split["task"]:

        if task in water:
            training_counts["Water"] += 1
        elif task in non_aqua_polar:
            training_counts["Non-aqueous polar protic"] += 1
        elif task in polar_aprotic:
            training_counts["Polar aprotic"] += 1
        elif task in non_polar:
            training_counts["Non-Polar"] += 1

    return training_counts


def calculate_errors_by_solvent_functional_group(test_results, task_to_smiles, scale_U):
    """Calculate errors grouped by solvent functional group."""
    errors_by_group = defaultdict(list)

    for result in test_results.values():
        task = result.get("task")
        smiles = task_to_smiles.get(str(task))

        if smiles:
            group = classify_molecule(smiles)
            prediction = result.get("predicted", 0) / scale_U
            reference = result.get("reference", 0) / scale_U
            error = abs(prediction - reference)
            errors_by_group[group].append(error)

    return errors_by_group


def calculate_training_counts_by_solvent_functional_group(training_split, task_to_smiles):
    """Calculate training sample counts by solvent functional group."""
    training_counts = defaultdict(int)

    for task in training_split["task"]:
        smiles = task_to_smiles.get(str(task))

        if smiles:
            group = classify_molecule(smiles)
            training_counts[group] += 1

    return training_counts


# ============================================================================
# PLOTTING FUNCTIONS
# ============================================================================

def sort_groups(group_names, error_data, sort_by_name=True):
    """Sort groups for plotting, placing 'Other' at the end."""
    combined_data = list(zip(group_names, error_data))
    valid_data = [item for item in combined_data if len(item[1]) > 0]

    other_group = None
    remaining_groups = []
    for name, data in valid_data:
        if name == 'Other':
            other_group = (name, data)
        else:
            remaining_groups.append((name, data))

    if sort_by_name:
        remaining_groups.sort(key=lambda x: x[0])

    if other_group:
        remaining_groups.append(other_group)

    valid_group_names = [item[0] for item in remaining_groups]
    valid_error_data = [item[1] for item in remaining_groups]

    return valid_group_names, valid_error_data


def plot_with_training_counts(ax, ax2, error_data, group_names, training_counts, title=""):
    """Plot boxplot with training counts on twin axis."""
    error_data = [np.asarray(data).ravel().tolist() for data in error_data]
    if not error_data or not group_names:
        return

    # Plot the boxplot on the primary axis
    bp = ax.boxplot(error_data, vert=True, patch_artist=True, tick_labels=group_names,
                    flierprops=dict(markeredgecolor='royalblue', marker='o'), zorder=2)

    for element in ['boxes', 'whiskers', 'fliers', 'means', 'medians', 'caps']:
        plt.setp(bp[element], color='royalblue', linewidth=1.5)

    for patch in bp['boxes']:
        patch.set_facecolor('cornflowerblue')
        patch.set_edgecolor('royalblue')

    # Plot the bar chart for sample counts on the second axis
    bar_positions = np.arange(1, len(group_names) + 1)
    counts = [training_counts.get(name, 0) for name in group_names]
    ax2.bar(bar_positions, counts, color='lightgrey', alpha=0.4, zorder=1, label='Sample Count')
    ax2.set_ylabel('Training Samples', color='grey', fontsize=10)
    ax2.tick_params(axis='y', labelcolor='grey', labelsize=9)

    if counts:
        ax2.set_ylim(0, max(counts) * 1.5)

    ax.set_ylabel('MAE [kcal/mol]', fontsize=10)
    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.tick_params(axis='x', labelsize=9)
    ax2.set_zorder(ax.get_zorder() - 1)
    ax.patch.set_visible(False)

    # Rotate x labels
    for label in ax.get_xticklabels():
        label.set_rotation(45)
        label.set_ha('right')


# ============================================================================
# MAIN ANALYSIS FUNCTION
# ============================================================================

def create_combined_error_analysis(eval_dir_list, output_dir="output", scale_U=4.184):
    """
    Create a 2x2 grid of error analysis plots from combined evaluation directories.
    Matches the postprocess_evaluate.ipynb notebook's approach.

    Parameters:
    -----------
    eval_dir_list : list or str
        List of evaluation directory paths, or single directory path
    output_dir : str
        Output directory for saving figures
    scale_U : float
        Energy scale factor (default: 4.184 for kcal/mol)
    """
    # Normalize input to list
    if isinstance(eval_dir_list, str):
        eval_dir_list = [eval_dir_list]

    # Create output directory
    Path(output_dir).mkdir(exist_ok=True)

    # Load and combine results from all directories
    print("Loading and combining results from all directories...")
    test_results, _ = load_combined_results(eval_dir_list)

    # Load mappings from first directory
    mol_id_to_smiles = load_mol_id_to_smiles_combined(eval_dir_list)
    task_to_smiles = load_task_to_smiles_combined(eval_dir_list)
    training_split = load_training_split()

    if not test_results:
        print("Error: Could not load test results from any directory.")
        return

    print(f"Total combined: {len(test_results)} test results, {len(training_split['task'])} training samples")

    # Calculate all error groups
    print("Calculating errors and training counts...")

    # 1. Functional Group
    errors_fg = calculate_errors_by_functional_group(test_results, mol_id_to_smiles, scale_U)
    training_counts_fg = calculate_training_counts_by_functional_group(training_split, mol_id_to_smiles)
    fg_names, fg_errors = sort_groups(list(errors_fg.keys()), list(errors_fg.values()))

    # 2. Heavy Atom Count
    errors_hac = calculate_errors_by_heavy_atom_count(test_results, mol_id_to_smiles, scale_U)
    training_counts_hac = calculate_training_counts_by_heavy_atom_group(training_split, mol_id_to_smiles)
    # Sort by starting number
    sorted_hac = sorted(errors_hac.items(), key=lambda item: int(item[0].split('-')[0]))
    hac_names = [item[0] for item in sorted_hac]
    hac_errors = [item[1] for item in sorted_hac]

    # 3. Solvent Category
    errors_sc = calculate_errors_by_solvent_category(test_results, scale_U)
    training_counts_sc = calculate_training_counts_by_solvent_category(training_split, scale_U)
    sc_names = list(errors_sc.keys())
    sc_errors = list(errors_sc.values())
    # Filter out empty categories
    valid_sc = [(name, data) for name, data in zip(sc_names, sc_errors) if len(data) > 0]
    sc_names = [item[0] for item in valid_sc]
    sc_errors = [item[1] for item in valid_sc]

    # 4. Solvent Functional Group
    errors_sfg = calculate_errors_by_solvent_functional_group(test_results, task_to_smiles, scale_U)
    training_counts_sfg = calculate_training_counts_by_solvent_functional_group(training_split, task_to_smiles)
    sfg_names, sfg_errors = sort_groups(list(errors_sfg.keys()), list(errors_sfg.values()))

    # Create figure with 2x2 subplots
    print("Creating figure...")
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Error Analysis by Different Molecular Properties', fontsize=14, fontweight='bold', y=0.995)

    # Plot 1: Functional Group
    ax1 = axes[0, 0]
    ax1_twin = ax1.twinx()
    training_counts_fg_dict = {name: training_counts_fg.get(name, 0) for name in fg_names}
    plot_with_training_counts(ax1, ax1_twin, fg_errors, fg_names, training_counts_fg_dict,
                              title="Errors by Functional Group")

    # Plot 2: Heavy Atom Count
    ax2 = axes[0, 1]
    ax2_twin = ax2.twinx()
    training_counts_hac_dict = {name: training_counts_hac.get(name, 0) for name in hac_names}
    plot_with_training_counts(ax2, ax2_twin, hac_errors, hac_names, training_counts_hac_dict,
                              title="Errors by Heavy Atom Count")

    # Plot 3: Solvent Category
    ax3 = axes[1, 0]
    ax3_twin = ax3.twinx()
    training_counts_sc_dict = {name: training_counts_sc.get(name, 0) for name in sc_names}
    plot_with_training_counts(ax3, ax3_twin, sc_errors, sc_names, training_counts_sc_dict,
                              title="Errors by Solvent Category")

    # Plot 4: Solvent Functional Group
    ax4 = axes[1, 1]
    ax4_twin = ax4.twinx()
    training_counts_sfg_dict = {name: training_counts_sfg.get(name, 0) for name in sfg_names}
    plot_with_training_counts(ax4, ax4_twin, sfg_errors, sfg_names, training_counts_sfg_dict,
                              title="Errors by Solvent Functional Group")

    plt.tight_layout()

    # Save figure - combined from all directories
    output_path = Path(output_dir) / "combined_error_analysis_all_dirs.pdf"
    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    print(f"\nFigure saved to {output_path}")

    plt.show()

    # Print summary statistics
    print("\n" + "="*70)
    print("SUMMARY STATISTICS (Combined from all directories)")
    print("="*70)
    print(f"\nFunctional Groups: {len(fg_names)} groups")
    print(f"Heavy Atom Count Groups: {len(hac_names)} groups")
    print(f"Solvent Categories: {len(sc_names)} categories")
    print(f"Solvent Functional Groups: {len(sfg_names)} groups")


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    # Configuration
    base_output_dir = "/ds/project/linying/basic/myjaxmd/examples/spice/output"
    eval_dir_names = [
        "SPICE_RESOLV_Evaluation_MACE_CONSOL_2026_3_6_15_28_0b976e05-1b8b-4aab-bd86-a090d6c7c293",
        "SPICE_RESOLV_Evaluation_MACE_CONSOL_2026_3_6_15_28_0c1b166f-9637-43d3-9b4c-c424b59f86b7",
        "SPICE_RESOLV_Evaluation_MACE_CONSOL_2026_3_6_15_28_0e06f20d-5b0a-4a43-afbf-0e53e75c4bdc",
        "SPICE_RESOLV_Evaluation_MACE_CONSOL_2026_3_6_15_28_4f946329-c8f8-46d8-ab8a-b05d36da2959",
        "SPICE_RESOLV_Evaluation_MACE_CONSOL_2026_3_6_15_28_028b3125-7d80-4a36-b72b-a84450986f33",
        "SPICE_RESOLV_Evaluation_MACE_CONSOL_2026_3_6_15_28_151bc629-fd0d-46c9-a906-081214b3a3fb",
        "SPICE_RESOLV_Evaluation_MACE_CONSOL_2026_3_6_15_28_c0b49293-d713-48df-884b-20dfdfe6dbe5",
    ]
    scale_U = 4.184  # Energy scale factor (kcal/mol conversion)
    output_dir = "output"

    # Build full paths to all directories
    eval_dir_list = []
    for eval_dir_name in eval_dir_names:
        eval_dir_path = Path(base_output_dir) / eval_dir_name
        if eval_dir_path.exists():
            eval_dir_list.append(str(eval_dir_path))
        else:
            print(f"Warning: Directory not found: {eval_dir_path}")

    if eval_dir_list:
        print("="*70)
        print(f"Creating combined error analysis from {len(eval_dir_list)} directories...")
        print("="*70)
        try:
            create_combined_error_analysis(eval_dir_list, output_dir, scale_U)
            print("\n" + "="*70)
            print("Success! Combined analysis complete.")
            print("="*70)
        except Exception as e:
            print(f"\nError during analysis: {e}")
            import traceback
            traceback.print_exc()
    else:
        print("Error: No valid evaluation directories found!")
