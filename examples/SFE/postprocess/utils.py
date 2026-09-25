import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
import re
import tomli
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["JAX_PLATFORMS"] = "cpu"

from jax import tree_util
import jax.numpy as jnp

from chemutils.datasets import conditional_solvent, combined_freesolv_solvatum, explicit_testset

import examples.spice.train.train_utils as train_utils

scale_U = 4.184

def rmse(predictions, references):
    rmse = np.sqrt(np.mean((predictions - references) ** 2))
    return rmse

def mae(predictions, references):
    mae = np.mean(np.abs(predictions - references))
    return mae

def r2_score(predictions, references):
    """Coefficient of determination (R²) between predictions and references.

    R² = 1 - SS_res / SS_tot, where SS_res = sum((ref - pred)^2) and
    SS_tot = sum((ref - mean(ref))^2).  Returns NaN when SS_tot == 0 (all
    reference values are identical) rather than raising a ZeroDivisionError.

    Args:
        predictions: Array-like of predicted values.
        references:  Array-like of reference (ground-truth) values.

    Returns:
        float: R² value (can be negative for very poor predictions).
    """
    predictions = np.asarray(predictions)
    references  = np.asarray(references)
    ss_res = np.sum((references - predictions) ** 2)
    ss_tot = np.sum((references - np.mean(references)) ** 2)
    if ss_tot == 0:
        return float("nan")
    return float(1.0 - ss_res / ss_tot)

def pearson_correlation(predictions, references):
    """Pearson correlation coefficient between predictions and references.

    Returns NaN when the standard deviation of either array is zero.

    Args:
        predictions: Array-like of predicted values.
        references:  Array-like of reference (ground-truth) values.

    Returns:
        float: Pearson r in [-1, 1].
    """
    predictions = np.asarray(predictions, dtype=float)
    references  = np.asarray(references,  dtype=float)
    if np.std(predictions) == 0 or np.std(references) == 0:
        return float("nan")
    return float(np.corrcoef(predictions, references)[0, 1])

def plot_save(references, predictions, path_list, tasks=None, RMSE=None, MAE=None):
    """
    Plot predictions vs references with different colors for different tasks
    
    Args:
        references: Array of reference values
        predictions: Array of predicted values
        path: Path to save the plots
        tasks: Array of task IDs for each point (if None, use single color)
    """
    range_min = min(min(references), min(predictions)) - 2
    range_max = max(max(references), max(predictions)) + 2
    # Create figure with a grid specification
    fig = plt.figure(figsize=(6, 6))
    # gs = fig.add_gridspec(3, 3, height_ratios=[1, 4, 4], width_ratios=[4, 4, 1])
    
    # Create the scatter plot in the main area
    ax_scatter = fig.add_subplot()
    
    if tasks is not None:
        # Get unique tasks and create color map
        unique_tasks = np.unique(tasks)
        colors = plt.cm.rainbow(np.linspace(0, 1, len(unique_tasks)))
        task_color_dict = dict(zip(unique_tasks, colors))
        
        # Plot each task with different color
        for task in unique_tasks:
            mask = tasks == task
            ax_scatter.scatter(references[mask], predictions[mask], 
                             label=f'Task {task}',
                             color=task_color_dict[task],
                             s=2,
                             alpha=0.5)
        # ax_scatter.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    else:
        ax_scatter.scatter(references, predictions, c="#5aade9f7", edgecolors="#2382c6", alpha=0.5, s=4)
    
    ax_scatter.plot([range_min, range_max], [range_min, range_max], "-", c="k", zorder=0)
    ax_scatter.fill_between([range_min, range_max], [range_min+1, range_max+1], [range_min-1, range_max-1], color='lightgray', alpha=0.5, zorder=0)
    # ax_scatter.plot([range_min, range_max], [range_min+1, range_max+1], "-", c="k", zorder=0)
    # ax_scatter.plot([range_min, range_max], [range_min-1, range_max-1], "-", c="k", zorder=0)
    ax_scatter.set_xlabel(r"$\Delta G_{exp}$ [kcal/mol]")
    ax_scatter.set_ylabel(r"$\Delta G_{pred}$ [kcal/mol]")
    ax_scatter.axis("scaled")
    ax_scatter.set_xlim(range_min, range_max)
    ax_scatter.set_ylim(range_min, range_max)
    ax_scatter.set_xticks([-15, -10, -5, 0])
    ax_scatter.set_yticks([-15, -10, -5, 0])

    # Add RMSE and MAE text
    # if RMSE is not None and MAE is not None:
    #     text = f'RMSE: {RMSE:.3f}\nMAE: {MAE:.3f}'
    #     ax_scatter.text(0.05, 0.95, text,
    #                    transform=ax_scatter.transAxes,
    #                    verticalalignment='top',
    #                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # Create the x-axis distribution
    # ax_histx = fig.add_subplot(gs[0, :-1])
    # density_x = gaussian_kde(references)
    # x_vals = np.linspace(range_min, range_max, 1000)
    # density_vals_x = density_x(x_vals)
    # ax_histx.plot(x_vals, density_vals_x, '-', c="#1f77b4", linewidth=2)
    # ax_histx.fill_between(x_vals, density_vals_x, alpha=0.3, color="#51a2dc")
    # ax_histx.spines['top'].set_visible(False)
    # ax_histx.spines['right'].set_visible(False)
    # ax_histx.spines['left'].set_visible(False)
    # ax_histx.set_xticks([])
    # ax_histx.set_yticks([])
    
    # Create the y-axis distribution
    # ax_histy = fig.add_subplot(gs[1:, -1])
    # density_y = gaussian_kde(predictions)
    # y_vals = np.linspace(range_min, range_max, 1000)
    # density_vals_y = density_y(y_vals)
    # ax_histy.plot(density_vals_y, y_vals, '-', c="#1f77b4", linewidth=2)
    # ax_histy.fill_betweenx(y_vals, density_vals_y, alpha=0.3, color="#51a2dc")
    # ax_histy.spines['top'].set_visible(False)
    # ax_histy.spines['right'].set_visible(False)
    # ax_histy.spines['bottom'].set_visible(False)
    # ax_histy.set_xticks([])
    # ax_histy.set_yticks([])

    # Adjust layout and save
    plt.tight_layout()
    plt.savefig(path_list[0], dpi=600, bbox_inches='tight')
    # plt.close()

    # Create separate error distribution plot for each task
    fig_dist, ax = plt.subplots(figsize=(6, 6))
    difference = references - predictions
    density = gaussian_kde(difference)
    x_vals = np.linspace(min(difference), max(difference), 1000)
    ax.plot(x_vals, density(x_vals), c="#1f77b4", linewidth=2)
    ax.set_xlabel(r"$\Delta G_{exp} - \Delta G_{pred}$ [kcal/mol]")
    ax.set_ylabel("Probability")
    plt.savefig(path_list[1], dpi=600, bbox_inches='tight')
    # plt.close()
    plt.show()

def choose_task(training_results, task_list=None):
    if task_list is None:
        return training_results
    else:
        filtered_results = {id: training_results[id] for id in training_results if training_results[id]["task"] in task_list}
        return filtered_results

def filter_by_mol_solvent(results, mol_ids=None, solvent_ids=None, mode="exclude"):
    """
    Filter results by specific mol_id and/or solvent_id (task) values.

    Args:
        results:     Dict of result entries, each containing at least "mol_id" and "task".
        mol_ids:     List of mol_id strings to filter on, or None to skip this filter.
        solvent_ids: List of solvent_id / task integers to filter on, or None to skip.
        mode:        "exclude" – remove entries that match any of the given ids (default).
                     "include" – keep only entries that match all non-None filters.

    Returns:
        Filtered results dict (same structure as input).

    Examples:
        # Remove problematic molecules
        clean = filter_by_mol_solvent(test_results, mol_ids=["mol_0721", "mol_0334"])

        # Keep only water (task 0) results for a specific molecule
        subset = filter_by_mol_solvent(test_results, mol_ids=["mol_0650"], solvent_ids=[0], mode="include")
    """
    if mol_ids is not None:
        mol_id_set = set(mol_ids)
    if solvent_ids is not None:
        solvent_id_set = set(solvent_ids)

    filtered = {}
    for entry_id, result in results.items():
        mol_match    = (mol_ids     is not None) and (result.get("mol_id") in mol_id_set)
        task_match   = (solvent_ids is not None) and (result.get("task")   in solvent_id_set)

        if mode == "exclude":
            # Drop if the entry matches *any* of the provided filters
            if mol_match or task_match:
                continue
            # If both filters are None the entry is always kept
            filtered[entry_id] = result

        elif mode == "include":
            # Keep only if the entry satisfies *all* non-None filters
            mol_ok  = (mol_ids     is None) or mol_match
            task_ok = (solvent_ids is None) or task_match
            if mol_ok and task_ok:
                filtered[entry_id] = result

        else:
            raise ValueError(f"Unknown mode '{mode}'. Use 'exclude' or 'include'.")

    return filtered
    
def error_each_task(training_results):
    """
    Calculate MAE and RMSE for each task in the training results.
    
    Args:
        training_results: Dictionary containing training results with task information
        
    Returns:
        Dictionary with task IDs as keys and error metrics as values
    """
    task_errors = {}
    
    # Group results by task
    task_groups = {}
    for result in training_results.values():
        task_id = result['task']
        if task_id not in task_groups:
            task_groups[task_id] = []
        task_groups[task_id].append(result)
    
    # Calculate errors for each task
    for task_id, results in task_groups.items():
        predictions = np.array([r['predicted'] for r in results]) / scale_U
        references = np.array([r['reference'] for r in results]) / scale_U
        
        task_rmse = rmse(predictions, references)
        task_mae = mae(predictions, references)
        
        task_errors[task_id] = {
            'rmse': task_rmse,
            'mae': task_mae,
            'count': len(results)
        }
    
    return task_errors

def get_solvent_names():
    """Read solvent names from index file"""
    solvent_names = {}
    # go46gey/Datasets
    with open("/ds/project/linying/Datasets/solvatum/solvent_index.json", "r") as f:
        try:
            name_to_id = json.load(f)
            # Convert to id: name format
            solvent_names = {v-1: k for k, v in name_to_id.items()}
        except json.JSONDecodeError as e:
            print(f"Error parsing solvent index file: {e}")
            return {}
    return solvent_names

def plot_top_bottom_errors(task_errors, metric, num):
    """Plot top and bottom 10 tasks by error metric"""
    # Get solvent names
    solvent_names = get_solvent_names()
    
    # Convert to list of tuples for sorting
    error_list = [(task_id, metrics[metric], metrics['count']) 
                  for task_id, metrics in task_errors.items()]
    
    # Sort by error value
    error_list.sort(key=lambda x: x[1])
    
    # Get bottom and top 10
    bottom_10 = error_list[:num]
    top_10 = error_list[-num:][::-1]  # Reverse to show highest first
    
    # Create subplots with more height for labels
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6, 6))
    
    # Plot bottom 10
    task_ids, errors, counts = zip(*bottom_10)
    bars = ax1.bar(range(num), errors)
    ax1.set_xticks(range(num))
    
    # Create labels with solvent names
    labels = [f'Task {tid}\n{solvent_names.get(tid, "Unknown")}\n(n={cnt})' 
             for tid, cnt in zip(task_ids, counts)]
    ax1.set_xticklabels(labels, rotation=45, ha='right')
    # ax1.set_title(f'10 Tasks with Lowest {metric.upper()}')
    ax1.set_ylabel(metric.upper())
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}',
                ha='center', va='bottom')
    
    # Plot top 10
    task_ids, errors, counts = zip(*top_10)
    bars = ax2.bar(range(num), errors)
    ax2.set_xticks(range(num))
    
    # Create labels with solvent names
    labels = [f'Task {tid}\n{solvent_names.get(tid, "Unknown")}\n(n={cnt})' 
             for tid, cnt in zip(task_ids, counts)]
    ax2.set_xticklabels(labels, rotation=45, ha='right')
    # ax2.set_title(f'10 Tasks with Highest {metric.upper()}')
    ax2.set_ylabel(metric.upper())

    ax1.set_ylim(0, max(errors) * 1.3)  # Set y-limits for better visibility
    ax2.set_ylim(0, max(errors) * 1.3)  #
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}',
                ha='center', va='bottom')
    
    plt.tight_layout()
    # plt.savefig(save_path / f"top_bottom_10_{metric}.png", dpi=600)
    # plt.close()
    # plt.show()
    
def find_most_overlapping_tasks(training_results):
    """Find the pair of tasks with the most overlapping molecules"""
    
    task_to_molids = {}
    for result in training_results.values():
        task_id = result['task']
        mol_id = result['mol_id']
        
        if task_id not in task_to_molids:
            task_to_molids[task_id] = set()
        task_to_molids[task_id].add(mol_id)
    
    task_pairs = []
    for task1 in task_to_molids:
        for task2 in task_to_molids:
            if task1 < task2:  
                overlap = len(task_to_molids[task1].intersection(task_to_molids[task2]))
                if overlap > 0:
                    task_pairs.append({
                        'task1': task1,
                        'task2': task2,
                        'overlap': overlap,
                        'task1_total': len(task_to_molids[task1]),
                        'task2_total': len(task_to_molids[task2])
                    })
    
    task_pairs.sort(key=lambda x: x['overlap'], reverse=True)
    
    return task_pairs

import itertools

def find_most_overlapping_tasks_mul(training_results):
    """Find the group of 4 tasks with the most overlapping molecules"""
    
    task_to_molids = {}
    for result in training_results.values():
        task_id = result['task']
        mol_id = result['mol_id']
        
        if task_id not in task_to_molids:
            task_to_molids[task_id] = set()
        task_to_molids[task_id].add(mol_id)
    
    task_groups = []
    task_ids = list(task_to_molids.keys())

    # Return early if there are not enough tasks to form a group of 4
    if len(task_ids) < 4:
        return []

    for group in itertools.combinations(task_ids, 4):
        # Get the molecule sets for the current group of tasks
        sets_to_intersect = [task_to_molids[task_id] for task_id in group]
        
        # Calculate the intersection of all four sets
        overlap = len(sets_to_intersect[0].intersection(*sets_to_intersect[1:]))
        
        if overlap > 0:
            task_groups.append({
                'tasks': group,
                'overlap': overlap,
                'task_totals': {task_id: len(task_to_molids[task_id]) for task_id in group}
            })
    
    task_groups.sort(key=lambda x: x['overlap'], reverse=True)
    
    return task_groups
