#!/usr/bin/env python3
"""Plot COSMO-RS SFE error distributions by heavy atom count bins."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from rdkit import Chem, RDLogger


DEFAULT_INPUT_PATH = Path(__file__).with_name("xlsx_selected_solvents_cosmo_exp_matched.csv")
DEFAULT_OUTPUT_PATH = Path(__file__).with_name("cosmo_sfe_error_box_by_solute_heavy_atoms.pdf")
DEFAULT_PLOT_DATA_PATH = Path(__file__).with_name("cosmo_sfe_error_by_heavy_atoms_plot_data.csv")


def heavy_atom_count(smiles: str) -> int | None:
    if pd.isna(smiles):
        return None

    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None:
        return None

    return int(mol.GetNumHeavyAtoms())


def add_heavy_atom_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["solute_heavy_atoms"] = df["smiles_solute"].map(heavy_atom_count)
    df["solvent_heavy_atoms"] = df["smiles_solvent"].map(heavy_atom_count)
    df["pair_heavy_atoms"] = df["solute_heavy_atoms"] + df["solvent_heavy_atoms"]
    return df


def choose_heavy_atom_column(mode: str) -> str:
    if mode == "solute":
        return "solute_heavy_atoms"
    if mode == "solvent":
        return "solvent_heavy_atoms"
    if mode == "pair":
        return "pair_heavy_atoms"
    raise ValueError(f"Unknown heavy atom mode: {mode}")


def choose_error_column(mode: str) -> str:
    if mode == "absolute":
        return "absolute_error_kcal_mol"
    if mode == "signed":
        return "error_cosmo_minus_experiment_kcal_mol"
    raise ValueError(f"Unknown error mode: {mode}")


def add_heavy_atom_bins(df: pd.DataFrame, heavy_col: str, bin_step: int) -> pd.DataFrame:
    df = df.copy()
    bin_start = (df[heavy_col] // bin_step) * bin_step
    bin_end = bin_start + bin_step - 1
    df["heavy_atom_bin_start"] = bin_start.astype(int)
    df["heavy_atom_bin_end"] = bin_end.astype(int)
    df["heavy_atom_bin_label"] = (
        df["heavy_atom_bin_start"].astype(str) + "-" + df["heavy_atom_bin_end"].astype(str)
    )
    return df


def plot_error_boxplot(df: pd.DataFrame, args: argparse.Namespace) -> int:
    heavy_col = choose_heavy_atom_column(args.heavy_atom_mode)
    error_col = choose_error_column(args.error_mode)

    plot_df = df.dropna(subset=[heavy_col, error_col]).copy()
    plot_df[heavy_col] = plot_df[heavy_col].astype(int)
    if args.max_heavy_atoms is not None:
        plot_df = plot_df[plot_df[heavy_col] <= args.max_heavy_atoms].copy()
    plot_df = add_heavy_atom_bins(plot_df, heavy_col, args.bin_step)
    plot_df = plot_df.sort_values(
        ["heavy_atom_bin_start", heavy_col, error_col, "smiles_solvent", "smiles_solute"]
    ).reset_index(drop=True)
    plot_df["datapoint_index"] = range(1, len(plot_df) + 1)

    args.plot_data_path.parent.mkdir(parents=True, exist_ok=True)
    plot_df.to_csv(args.plot_data_path, index=False)

    grouped = list(plot_df.groupby("heavy_atom_bin_label", sort=False))
    box_data = [group[error_col].to_numpy() for _, group in grouped]
    labels = [label for label, _ in grouped]
    counts = [len(group) for _, group in grouped]

    fig_width = max(9.0, min(24.0, len(labels) * 0.55))
    fig, ax = plt.subplots(figsize=(fig_width, 6.5))

    bp = ax.boxplot(
        box_data,
        tick_labels=labels,
        patch_artist=True,
        showfliers=True,
        medianprops={"color": "#1c1c1c", "linewidth": 1.5},
        boxprops={"edgecolor": "#2e2e2e", "linewidth": 1.0},
        whiskerprops={"color": "#2e2e2e", "linewidth": 1.0},
        capprops={"color": "#2e2e2e", "linewidth": 1.0},
        flierprops={
            "marker": "o",
            "markerfacecolor": "#8f8f8f",
            "markeredgecolor": "#5f5f5f",
            "markersize": 3,
            "alpha": 0.75,
        },
    )
    for patch in bp["boxes"]:
        patch.set_facecolor("#86a9d8")
        patch.set_alpha(0.8)

    if args.error_mode == "signed":
        ax.axhline(0.0, color="black", linewidth=0.8)

    tick_labels = [f"{label}\n(n={count})" for label, count in zip(labels, counts)]
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(tick_labels, rotation=90 if len(labels) > 18 else 0)
    ax.set_xlabel(f"{args.heavy_atom_mode.capitalize()} heavy atom count bin")
    ylabel = "Absolute SFE error |COSMO-RS - experiment| [kcal/mol]"
    if args.error_mode == "signed":
        ylabel = "SFE error COSMO-RS - experiment [kcal/mol]"
    ax.set_ylabel(ylabel)
    ax.set_title(
        f"COSMO-RS SFE error by {args.heavy_atom_mode} heavy atom count "
        f"(bin step={args.bin_step})"
    )
    ax.grid(axis="y", color="#d0d0d0", linewidth=0.6, alpha=0.75)
    ax.set_axisbelow(True)

    summary = (
        f"n={len(plot_df)}  "
        f"MAE={plot_df['absolute_error_kcal_mol'].mean():.3f} kcal/mol  "
        f"RMSE={(plot_df['error_cosmo_minus_experiment_kcal_mol'].pow(2).mean() ** 0.5):.3f} kcal/mol"
    )
    ax.text(
        0.995,
        0.98,
        summary,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=10,
        bbox={"facecolor": "white", "edgecolor": "#bbbbbb", "alpha": 0.9, "pad": 4},
    )

    fig.tight_layout()
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output_path, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    return len(plot_df)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot COSMO-RS solvation free energy error box plots by heavy atom count bins."
    )
    parser.add_argument("--input-path", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--plot-data-path", type=Path, default=DEFAULT_PLOT_DATA_PATH)
    parser.add_argument(
        "--heavy-atom-mode",
        choices=["solute", "solvent", "pair"],
        default="solute",
        help="Which molecule heavy atom count to use for the x-axis.",
    )
    parser.add_argument(
        "--error-mode",
        choices=["absolute", "signed"],
        default="absolute",
        help="Plot absolute error magnitude or signed COSMO-RS minus experiment error.",
    )
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--bin-step", type=int, default=2)
    parser.add_argument(
        "--max-heavy-atoms",
        type=int,
        default=None,
        help="Optional maximum heavy atom count to include for the selected heavy atom mode.",
    )
    return parser.parse_args()


def main() -> None:
    RDLogger.DisableLog("rdApp.*")
    args = parse_args()
    df = pd.read_csv(args.input_path)
    required_cols = {
        "smiles_solute",
        "smiles_solvent",
        "absolute_error_kcal_mol",
        "error_cosmo_minus_experiment_kcal_mol",
    }
    missing = sorted(required_cols - set(df.columns))
    if missing:
        raise ValueError(f"{args.input_path} is missing required columns: {missing}")

    if args.bin_step < 1:
        raise ValueError("--bin-step must be >= 1")
    if args.max_heavy_atoms is not None and args.max_heavy_atoms < 0:
        raise ValueError("--max-heavy-atoms must be >= 0")

    df = add_heavy_atom_columns(df)
    rows_plotted = plot_error_boxplot(df, args)
    print(f"rows_plotted: {rows_plotted}")
    print(f"output_path: {args.output_path}")
    print(f"plot_data_path: {args.plot_data_path}")


if __name__ == "__main__":
    main()
