import argparse
import csv
import json
import math
from pathlib import Path



KJ_PER_KCAL = 4.184
DEFAULT_PREFIX = "evaluation_cosmo_exp_upto19"
DEFAULT_SOLVENT_INFO_PATH = Path("/ds/project/linying/Datasets/solvatum/lookup_dielectric_constant.csv")
DEFAULT_TRIPLE_OVERLAP_PATH = Path(
    "examples/spice/postprocess/benchmark/"
    "xlsx_cosmors_solvatum_test_inchikey_triple_overlap.csv"
)
DEFAULT_IODINE_SOLUTE_SMILES = ("II", "I[I]", "[I][I]")
PLOT_FONT_SIZE = 14
CONSOLV_COLOR = "#5C96D5"
COSMO_RS_COLOR = "#59A14F"
CONSOLV_DENSITY_COLOR = "#689FDA"
COSMO_RS_DENSITY_COLOR = "#6A994E"
HEAVY_ATOM_REFERENCE_COLOR = CONSOLV_COLOR
PARITY_FIGSIZE = (6, 6)
ANALYSIS_FIGSIZE = (18, 11)

# Exact SMILES strings treated as gas solutes at room temperature. This includes
# the gases requested explicitly plus common small gases that may appear in this
# benchmark output. The CLI option can override this list for a different rule.
DEFAULT_GAS_SOLUTE_SMILES = (
    # Hydrogen/deuterium
    "[HH]", "[H][H]", "[2H][2H]", "[2H][H]",
    # User-requested gases
    "N=O", "[N]=O", "[N]=[O]", "O=N",  # nitrogen monoxide
    "C#O", "[C-]#[O+]", "[C]#[O]",  # carbon monoxide
    "O=O", "[O][O]", "[O]=[O]",  # oxygen
    "FC(F)(F)F", "C(F)(F)(F)F",  # carbon tetrafluoride
    "N#N", "[N]#N",  # nitrogen
    # Other common room-temperature gases
    "C", "CC", "CCC", "CCCC", "CC(C)C",  # methane to butanes
    "C=C", "CC=C", "C=CC", "CCC=C", "C=CC=C", "C#C", "CC#C",
    "N", "S", "O=S=O", "O=C=O", "N#[N+][O-]", "O=[O]O",
    "F", "Cl", "Br", "I", "FF", "ClCl",
    "C=O", "CC=O",
    "CCl", "CCCl", "C(F)F", "CC(F)F", "FC(F)(Cl)Cl",
    "[He]", "[Ne]", "[Ar]", "[Kr]", "[Xe]",
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Collect RESOLV COSMO/experimental up-to-19-heavy-atom predictions "
            "and calculate MAE/RMSE in kcal/mol."
        )
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("examples/spice/output/SPICE_RESOLV_Run_add_tstest_MACE_CONSOL_2026_7_28_11_26_f98d4b3f-c3f8-49c1-a0d1-d92c4a9c13d1/evaluations/"),
        help="Directory containing evaluation output folders.",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default=DEFAULT_PREFIX,
        help="Evaluation output folder prefix to scan.",
    )
    parser.add_argument(
        "--expected-size",
        type=int,
        default=491,
        help="Expected number of datapoints in the full test set.",
    )
    parser.add_argument(
        "--csv-out",
        type=Path,
        default=Path("examples/spice/postprocess/cosmo_exp_upto19_prediction_errors.csv"),
        help="Per-datapoint CSV output path.",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=Path("examples/spice/postprocess/cosmo_exp_upto19_prediction_error_summary.json"),
        help="Summary JSON output path.",
    )
    parser.add_argument(
        "--pairplot-out",
        type=Path,
        default=Path("examples/spice/postprocess/output/cosmo_exp_upto19_consolv_cosmors_dielectric_parity.png"),
        help="Two-panel ConSolv/COSMO-RS parity plot output path.",
    )
    parser.add_argument(
        "--mae-heavy-atoms-out",
        type=Path,
        default=Path("examples/spice/postprocess/output/cosmo_exp_upto19_mae_by_heavy_atoms.png"),
        help="MAE-vs-heavy-atom-count figure output path.",
    )
    parser.add_argument(
        "--heavy-atom-analysis-out",
        type=Path,
        default=Path(
            "examples/spice/postprocess/output/"
            "cosmo_exp_upto19_heavy_atoms_reference_relative_error.png"
        ),
        help=(
            "Three-panel figure output path for solute heavy atom count vs "
            "experimental reference, prediction relative error percentage, "
            "and absolute errors."
        ),
    )
    parser.add_argument(
        "--triple-overlap-path",
        type=Path,
        default=DEFAULT_TRIPLE_OVERLAP_PATH,
        help=(
            "CSV containing the XLSX/COSMO-RS/Solv@TUM-test triple-overlap rows "
            "to add for the comparison analysis."
        ),
    )
    parser.add_argument(
        "--comparison-output-dir",
        type=Path,
        default=Path("examples/spice/postprocess/output/filtered_dataset_comparison"),
        help="Directory for comparison CSVs, metrics JSON, and plots.",
    )
    parser.add_argument(
        "--solvent-info-path",
        type=Path,
        default=DEFAULT_SOLVENT_INFO_PATH,
        help="Semicolon-separated solvent info CSV containing solvent name and dielectric constant.",
    )
    parser.add_argument(
        "--gas-solute-smiles",
        nargs="*",
        default=list(DEFAULT_GAS_SOLUTE_SMILES),
        help=(
            "Solute SMILES to treat as gas molecules for the additional "
            "gas-excluded metrics. Supplying this option replaces the default list."
        ),
    )
    parser.add_argument(
        "--iodine-solute-smiles",
        nargs="*",
        default=list(DEFAULT_IODINE_SOLUTE_SMILES),
        help="Solute SMILES to treat as iodine molecules and exclude from requested plots/metrics.",
    )
    return parser.parse_args()


def normalize_solvent_name(name):
    return str(name).strip().upper()


def parse_optional_float(value):
    if value in (None, "", "None"):
        return None
    return float(value)


def count_heavy_atoms(smiles):
    try:
        from rdkit import Chem
    except ImportError as exc:
        raise RuntimeError(
            "RDKit is required to count heavy atoms for triple-overlap rows. "
            "Run this script in an environment with RDKit installed, e.g. supramol."
        ) from exc

    if smiles in (None, ""):
        return None
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    return mol.GetNumHeavyAtoms()


def load_solvent_dielectric_constants(path):
    dielectric_by_name = {}
    with open(path, newline="") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            name = row.get("name")
            if not name:
                continue
            value = row.get("Dielectric Constant")
            try:
                dielectric = float(value) if value not in (None, "", "None") else None
            except ValueError:
                dielectric = None
            dielectric_by_name[normalize_solvent_name(name)] = dielectric
    return dielectric_by_name


def load_prediction_rows(output_root, prefix, gas_solute_smiles, iodine_solute_smiles, dielectric_by_name):
    prediction_files = sorted(output_root.glob(f"{prefix}*/predictions.json"))
    rows = []
    gas_solute_smiles = set(gas_solute_smiles)
    iodine_solute_smiles = set(iodine_solute_smiles)

    for prediction_file in prediction_files:
        with open(prediction_file, "r") as f:
            predictions = json.load(f)

        run_dir = prediction_file.parent.name
        for datapoint_id, entry in predictions.items():
            predicted_kj_mol = float(entry["predicted"])
            reference_kj_mol = float(entry["reference"])
            predicted_kcal_mol = predicted_kj_mol / KJ_PER_KCAL
            reference_kcal_mol = reference_kj_mol / KJ_PER_KCAL
            prediction_error_kcal_mol = predicted_kcal_mol - reference_kcal_mol
            prediction_relative_error_percent = (
                None
                if reference_kcal_mol == 0
                else 100 * abs(prediction_error_kcal_mol) / abs(reference_kcal_mol)
            )

            cosmo_rs_free_energy = entry.get("cosmo_rs_free_energy")
            if cosmo_rs_free_energy is None:
                cosmo_rs_free_energy_kcal_mol = None
                cosmo_rs_error_kcal_mol = None
                cosmo_rs_abs_error_kcal_mol = None
                cosmo_rs_squared_error_kcal2_mol2 = None
                cosmo_rs_relative_error_percent = None
            else:
                cosmo_rs_free_energy_kcal_mol = float(cosmo_rs_free_energy)
                cosmo_rs_error_kcal_mol = (
                    cosmo_rs_free_energy_kcal_mol - reference_kcal_mol
                )
                cosmo_rs_abs_error_kcal_mol = abs(cosmo_rs_error_kcal_mol)
                cosmo_rs_squared_error_kcal2_mol2 = cosmo_rs_error_kcal_mol ** 2
                cosmo_rs_relative_error_percent = (
                    None
                    if reference_kcal_mol == 0
                    else 100 * abs(cosmo_rs_error_kcal_mol) / abs(reference_kcal_mol)
                )

            solute_smiles = entry.get("solute_smiles")
            task = entry.get("task")
            task_int = int(task) if task is not None else None
            solvent_name = entry.get("solvent_name")
            is_gas_solute = solute_smiles in gas_solute_smiles
            is_iodine_solute = solute_smiles in iodine_solute_smiles
            rows.append({
                "source_dataset": "original",
                "run_dir": run_dir,
                "datapoint_id": int(datapoint_id),
                "predicted_kj_mol": predicted_kj_mol,
                "reference_kj_mol": reference_kj_mol,
                "predicted_kcal_mol": predicted_kcal_mol,
                "reference_kcal_mol": reference_kcal_mol,
                "prediction_error_kcal_mol": prediction_error_kcal_mol,
                "prediction_absolute_error_kcal_mol": abs(prediction_error_kcal_mol),
                "prediction_squared_error_kcal2_mol2": prediction_error_kcal_mol ** 2,
                "prediction_relative_error_percent": prediction_relative_error_percent,
                "cosmo_rs_free_energy_kcal_mol": cosmo_rs_free_energy_kcal_mol,
                "cosmo_rs_error_kcal_mol": cosmo_rs_error_kcal_mol,
                "cosmo_rs_absolute_error_kcal_mol": cosmo_rs_abs_error_kcal_mol,
                "cosmo_rs_squared_error_kcal2_mol2": cosmo_rs_squared_error_kcal2_mol2,
                "cosmo_rs_relative_error_percent": cosmo_rs_relative_error_percent,
                "source_cosmo_rs_error_kcal_mol": entry.get("cosmo_rs_error"),
                "mol_id": entry.get("mol_id"),
                "solute_smiles": solute_smiles,
                "solvent_smiles": entry.get("solvent_smiles"),
                "solvent_name": solvent_name,
                "solute_heavy_atoms": entry.get("solute_heavy_atoms"),
                "task": task_int,
                "solvent_dielectric_constant": dielectric_by_name.get(
                    normalize_solvent_name(solvent_name)
                ),
                "is_gas_solute": is_gas_solute,
                "is_iodine_solute": is_iodine_solute,
                "is_excluded_gas_or_iodine": is_gas_solute or is_iodine_solute,
            })

    rows.sort(key=lambda row: row["datapoint_id"])
    return prediction_files, rows


def normalized_prediction_row(
    *,
    source_dataset,
    run_dir,
    datapoint_id,
    predicted_kcal_mol,
    reference_kcal_mol,
    cosmo_rs_free_energy_kcal_mol,
    mol_id,
    solute_smiles,
    solvent_smiles,
    solvent_name,
    solute_heavy_atoms,
    task,
    solvent_dielectric_constant,
    gas_solute_smiles,
    iodine_solute_smiles,
):
    prediction_error_kcal_mol = predicted_kcal_mol - reference_kcal_mol
    prediction_relative_error_percent = (
        None
        if reference_kcal_mol == 0
        else 100 * abs(prediction_error_kcal_mol) / abs(reference_kcal_mol)
    )

    if cosmo_rs_free_energy_kcal_mol is None:
        cosmo_rs_error_kcal_mol = None
        cosmo_rs_abs_error_kcal_mol = None
        cosmo_rs_squared_error_kcal2_mol2 = None
        cosmo_rs_relative_error_percent = None
    else:
        cosmo_rs_error_kcal_mol = cosmo_rs_free_energy_kcal_mol - reference_kcal_mol
        cosmo_rs_abs_error_kcal_mol = abs(cosmo_rs_error_kcal_mol)
        cosmo_rs_squared_error_kcal2_mol2 = cosmo_rs_error_kcal_mol ** 2
        cosmo_rs_relative_error_percent = (
            None
            if reference_kcal_mol == 0
            else 100 * abs(cosmo_rs_error_kcal_mol) / abs(reference_kcal_mol)
        )

    is_gas_solute = solute_smiles in gas_solute_smiles
    is_iodine_solute = solute_smiles in iodine_solute_smiles
    return {
        "source_dataset": source_dataset,
        "run_dir": run_dir,
        "datapoint_id": datapoint_id,
        "predicted_kj_mol": predicted_kcal_mol * KJ_PER_KCAL,
        "reference_kj_mol": reference_kcal_mol * KJ_PER_KCAL,
        "predicted_kcal_mol": predicted_kcal_mol,
        "reference_kcal_mol": reference_kcal_mol,
        "prediction_error_kcal_mol": prediction_error_kcal_mol,
        "prediction_absolute_error_kcal_mol": abs(prediction_error_kcal_mol),
        "prediction_squared_error_kcal2_mol2": prediction_error_kcal_mol ** 2,
        "prediction_relative_error_percent": prediction_relative_error_percent,
        "cosmo_rs_free_energy_kcal_mol": cosmo_rs_free_energy_kcal_mol,
        "cosmo_rs_error_kcal_mol": cosmo_rs_error_kcal_mol,
        "cosmo_rs_absolute_error_kcal_mol": cosmo_rs_abs_error_kcal_mol,
        "cosmo_rs_squared_error_kcal2_mol2": cosmo_rs_squared_error_kcal2_mol2,
        "cosmo_rs_relative_error_percent": cosmo_rs_relative_error_percent,
        "source_cosmo_rs_error_kcal_mol": cosmo_rs_error_kcal_mol,
        "mol_id": mol_id,
        "solute_smiles": solute_smiles,
        "solvent_smiles": solvent_smiles,
        "solvent_name": solvent_name,
        "solute_heavy_atoms": solute_heavy_atoms,
        "task": task,
        "solvent_dielectric_constant": solvent_dielectric_constant,
        "is_gas_solute": is_gas_solute,
        "is_iodine_solute": is_iodine_solute,
        "is_excluded_gas_or_iodine": is_gas_solute or is_iodine_solute,
    }


def load_triple_overlap_rows(path, gas_solute_smiles, iodine_solute_smiles):
    if not path.exists():
        print(f"Skip triple-overlap comparison: {path} does not exist.")
        return []

    gas_solute_smiles = set(gas_solute_smiles)
    iodine_solute_smiles = set(iodine_solute_smiles)
    rows = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            solute_smiles = raw.get("solute_smiles")
            rows.append(normalized_prediction_row(
                source_dataset="triple_overlap",
                run_dir="xlsx_cosmors_solvatum_test_inchikey_triple_overlap",
                datapoint_id=f"triple_{raw.get('test_result_key')}",
                predicted_kcal_mol=float(raw["consolv_kcal_mol"]),
                reference_kcal_mol=float(raw["xlsx_reference_kcal_mol"]),
                cosmo_rs_free_energy_kcal_mol=parse_optional_float(raw.get("cosmo_rs_kcal_mol")),
                mol_id=raw.get("mol_id"),
                solute_smiles=solute_smiles,
                solvent_smiles=raw.get("solvent_smiles"),
                solvent_name=None,
                solute_heavy_atoms=count_heavy_atoms(solute_smiles),
                task=int(raw["task"]) if raw.get("task") not in (None, "") else None,
                solvent_dielectric_constant=None,
                gas_solute_smiles=gas_solute_smiles,
                iodine_solute_smiles=iodine_solute_smiles,
            ))

    return rows


def calculate_metrics(rows, abs_error_key, squared_error_key):
    valid_rows = [row for row in rows if row[abs_error_key] is not None]
    if not valid_rows:
        return {
            "n": 0,
            "mae_kcal_mol": None,
            "rmse_kcal_mol": None,
        }

    mae = sum(row[abs_error_key] for row in valid_rows) / len(valid_rows)
    rmse = math.sqrt(sum(row[squared_error_key] for row in valid_rows) / len(valid_rows))
    return {
        "n": len(valid_rows),
        "mae_kcal_mol": mae,
        "rmse_kcal_mol": rmse,
    }


def prediction_metrics(rows):
    return calculate_metrics(
        rows,
        "prediction_absolute_error_kcal_mol",
        "prediction_squared_error_kcal2_mol2",
    )


def cosmo_rs_metrics(rows):
    metrics = calculate_metrics(
        rows,
        "cosmo_rs_absolute_error_kcal_mol",
        "cosmo_rs_squared_error_kcal2_mol2",
    )
    metrics["n_missing_cosmo_rs"] = sum(
        row["cosmo_rs_absolute_error_kcal_mol"] is None for row in rows
    )
    return metrics


def prediction_metrics_below_heavy_atoms(rows, threshold=11):
    valid_rows = [
        row for row in rows
        if row["solute_heavy_atoms"] not in (None, "")
        and int(row["solute_heavy_atoms"]) < threshold
    ]
    metrics = prediction_metrics(valid_rows)
    metrics["heavy_atom_threshold"] = threshold
    metrics["comparison"] = f"solute_heavy_atoms < {threshold}"
    return metrics


def average_relative_error_metrics(rows):
    prediction_values = [
        row["prediction_relative_error_percent"] for row in rows
        if row["prediction_relative_error_percent"] is not None
    ]
    cosmo_rs_values = [
        row["cosmo_rs_relative_error_percent"] for row in rows
        if row["cosmo_rs_relative_error_percent"] is not None
    ]
    return {
        "prediction_n": len(prediction_values),
        "prediction_mean_absolute_relative_error_percent": (
            sum(prediction_values) / len(prediction_values) if prediction_values else None
        ),
        "cosmo_rs_n": len(cosmo_rs_values),
        "cosmo_rs_mean_absolute_relative_error_percent": (
            sum(cosmo_rs_values) / len(cosmo_rs_values) if cosmo_rs_values else None
        ),
    }


def rows_below_heavy_atoms(rows, threshold=11):
    return [
        row for row in rows
        if row["solute_heavy_atoms"] not in (None, "")
        and int(row["solute_heavy_atoms"]) < threshold
    ]


def duplicate_ids(rows):
    counts = {}
    for row in rows:
        counts[row["datapoint_id"]] = counts.get(row["datapoint_id"], 0) + 1
    return sorted(datapoint_id for datapoint_id, count in counts.items() if count > 1)


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "source_dataset",
        "run_dir",
        "datapoint_id",
        "predicted_kj_mol",
        "reference_kj_mol",
        "predicted_kcal_mol",
        "reference_kcal_mol",
        "prediction_error_kcal_mol",
        "prediction_absolute_error_kcal_mol",
        "prediction_squared_error_kcal2_mol2",
        "prediction_relative_error_percent",
        "cosmo_rs_free_energy_kcal_mol",
        "cosmo_rs_error_kcal_mol",
        "cosmo_rs_absolute_error_kcal_mol",
        "cosmo_rs_squared_error_kcal2_mol2",
        "cosmo_rs_relative_error_percent",
        "source_cosmo_rs_error_kcal_mol",
        "mol_id",
        "solute_smiles",
        "solvent_smiles",
        "solvent_name",
        "solute_heavy_atoms",
        "task",
        "solvent_dielectric_constant",
        "is_gas_solute",
        "is_iodine_solute",
        "is_excluded_gas_or_iodine",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)



def write_pairplot(path, rows):
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "matplotlib is required to write the pairplot. Run this script in an "
            "environment with matplotlib installed, e.g. the supramol conda env."
        ) from exc
    configure_plot_style(plt)

    plot_rows = [
        row for row in rows
        if (not row["is_excluded_gas_or_iodine"])
        and row["cosmo_rs_free_energy_kcal_mol"] is not None
    ]
    if not plot_rows:
        print("Skip parity plot: no non-gas/non-iodine rows with COSMO-RS values.")
        return

    fig, ax = plt.subplots(figsize=PARITY_FIGSIZE)
    draw_parity_plot(ax, plot_rows)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=600, bbox_inches="tight")
    plt.close(fig)


def write_mae_by_heavy_atoms_plot(path, rows):
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "matplotlib is required to write the heavy-atom error box plot. Run this script "
            "in an environment with matplotlib installed, e.g. the supramol conda env."
        ) from exc
    configure_plot_style(plt)

    plot_rows = [row for row in rows if not row["is_excluded_gas_or_iodine"]]
    grouped = grouped_method_values(
        plot_rows,
        "prediction_absolute_error_kcal_mol",
        "cosmo_rs_absolute_error_kcal_mol",
    )
    if not grouped:
        print("Skip heavy-atom error box plot: no rows after filtering.")
        return

    fig, ax = plt.subplots(figsize=(9, 6))
    draw_method_boxplot(ax, grouped, "MAE [kcal/mol]")
    fig.tight_layout()

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=600, bbox_inches="tight")
    plt.close(fig)


def write_heavy_atom_reference_relative_error_plot(path, rows):
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "matplotlib is required to write the heavy-atom reference/relative-error plot. "
            "Run this script in an environment with matplotlib installed, e.g. the "
            "supramol conda env."
        ) from exc
    configure_plot_style(plt)

    plot_rows = [
        row for row in rows
        if row["solute_heavy_atoms"] not in (None, "")
        and row["prediction_relative_error_percent"] is not None
    ]
    if not plot_rows:
        print("Skip heavy-atom reference/relative-error plot: no plottable rows.")
        return

    heavy_atom_counts = common_heavy_atom_counts(plot_rows)
    fig, axes = plt.subplots(2, 2, figsize=(12, 11))
    axes[0, 0].scatter(
        [int(row["solute_heavy_atoms"]) for row in plot_rows],
        [row["reference_kcal_mol"] for row in plot_rows],
        s=28,
        alpha=0.70,
        edgecolors="none",
        color=HEAVY_ATOM_REFERENCE_COLOR,
    )
    axes[0, 0].set_xlabel("Number of heavy atoms")
    axes[0, 0].set_ylabel(r"$\Delta G_{exp}$ [kcal/mol]")
    apply_heavy_atom_xticks([axes[0, 0]], heavy_atom_counts)
    set_free_energy_yticks(
        axes[0, 0],
        [row["reference_kcal_mol"] for row in plot_rows],
    )

    mae_grouped = grouped_method_values(
        plot_rows,
        "prediction_absolute_error_kcal_mol",
        "cosmo_rs_absolute_error_kcal_mol",
    )
    aare_grouped = grouped_method_values(
        plot_rows,
        "prediction_relative_error_percent",
        "cosmo_rs_relative_error_percent",
    )
    draw_method_boxplot(axes[0, 1], mae_grouped, "MAE [kcal/mol]", heavy_atom_counts)
    draw_method_boxplot(axes[1, 0], aare_grouped, "AARE", heavy_atom_counts, log_scale=True)
    draw_error_distribution_plot(axes[1, 1], plot_rows)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=600, bbox_inches="tight")
    plt.close(fig)


def write_summary(path, summary):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(summary, f, indent=2)


def metrics_block(rows):
    return {
        "prediction": prediction_metrics(rows),
        "cosmo_rs": cosmo_rs_metrics(rows),
    }


def format_optional_metric(value):
    return "n/a" if value is None else f"{value:.6f}"


def configure_plot_style(plt):
    plt.rcParams["font.size"] = PLOT_FONT_SIZE


def set_free_energy_yticks(ax, values):
    if not values:
        return
    tick_min = 5 * math.floor(min(values) / 5)
    tick_max = 5 * math.ceil(max(values) / 5)
    ax.set_yticks(list(range(tick_min, tick_max + 5, 5)))


def common_heavy_atom_counts(rows):
    return sorted({
        int(row["solute_heavy_atoms"])
        for row in rows
        if row.get("solute_heavy_atoms") not in (None, "")
    })


def apply_heavy_atom_xticks(axes, heavy_atom_counts):
    if not heavy_atom_counts:
        return
    tick_start = 2 * math.floor(min(heavy_atom_counts) / 2)
    tick_end = 2 * math.ceil(max(heavy_atom_counts) / 2)
    ticks = list(range(tick_start, tick_end + 2, 2))
    for ax in axes:
        ax.set_xticks(ticks)
        ax.set_xlim(min(heavy_atom_counts) - 0.7, max(heavy_atom_counts) + 0.7)


def parity_limits(rows):
    x_values = [row["reference_kcal_mol"] for row in rows]
    y_values = [
        row["predicted_kcal_mol"]
        for row in rows
        if row.get("predicted_kcal_mol") is not None
    ]
    y_values.extend(
        row["cosmo_rs_free_energy_kcal_mol"]
        for row in rows
        if row.get("cosmo_rs_free_energy_kcal_mol") is not None
    )
    plot_min = math.floor(min(x_values + y_values))
    plot_max = math.ceil(max(x_values + y_values))
    pad = max(1.0, 0.05 * (plot_max - plot_min))
    return plot_min - pad, plot_max + pad


def draw_parity_plot(ax, rows, xlabel=r"$\Delta G_{exp}$ [kcal/mol]"):
    parity_rows = [
        row for row in rows
        if row.get("reference_kcal_mol") is not None
        and (
            row.get("predicted_kcal_mol") is not None
            or row.get("cosmo_rs_free_energy_kcal_mol") is not None
        )
    ]
    if not parity_rows:
        return False

    plot_min, plot_max = parity_limits(parity_rows)
    consolv_rows = [
        row for row in parity_rows if row.get("predicted_kcal_mol") is not None
    ]
    cosmo_rows = [
        row for row in parity_rows if row.get("cosmo_rs_free_energy_kcal_mol") is not None
    ]
    if consolv_rows:
        ax.scatter(
            [row["reference_kcal_mol"] for row in consolv_rows],
            [row["predicted_kcal_mol"] for row in consolv_rows],
            label="ConSolv",
            marker="^",
            s=10,
            color=CONSOLV_COLOR,
            zorder=3,
        )
    if cosmo_rows:
        ax.scatter(
            [row["reference_kcal_mol"] for row in cosmo_rows],
            [row["cosmo_rs_free_energy_kcal_mol"] for row in cosmo_rows],
            label="COSMO-RS",
            s=10,
            color=COSMO_RS_COLOR,
        )

    axis_min = 5 * math.floor(plot_min / 5)
    axis_max = 5 * math.ceil(plot_max / 5)
    ticks = list(range(axis_min, axis_max + 5, 5))
    band_min = axis_min - 1
    band_max = axis_max + 1
    ax.plot([axis_min, axis_max], [axis_min, axis_max], "k", lw=2)
    ax.fill_between(
        [band_min, band_max],
        [band_min + 1, band_max + 1],
        [band_min - 1, band_max - 1],
        color="lightgray",
        alpha=0.5,
        zorder=0,
    )
    ax.set_xlim(axis_min, axis_max)
    ax.set_ylim(axis_min, axis_max)
    ax.set_aspect("equal", adjustable="box")
    ax.set_box_aspect(1)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.legend()
    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"$\Delta G_{pred}$ [kcal/mol]")
    return True


def grouped_method_values(rows, consolv_key, cosmo_key):
    grouped = {}
    for row in rows:
        heavy_atoms = row.get("solute_heavy_atoms")
        if heavy_atoms in (None, ""):
            continue
        heavy_atoms = int(heavy_atoms)
        grouped.setdefault(heavy_atoms, {"consolv": [], "cosmo_rs": []})
        if row.get(consolv_key) is not None:
            grouped[heavy_atoms]["consolv"].append(row[consolv_key])
        if row.get(cosmo_key) is not None:
            grouped[heavy_atoms]["cosmo_rs"].append(row[cosmo_key])
    return grouped


def draw_method_boxplot(ax, grouped, ylabel, heavy_atom_counts=None, log_scale=False):
    from matplotlib.patches import Patch

    heavy_atom_counts = sorted(grouped) if heavy_atom_counts is None else heavy_atom_counts
    if not heavy_atom_counts:
        return False

    if log_scale:
        consolv_data = [
            [value for value in grouped.get(count, {}).get("consolv", []) if value > 0]
            for count in heavy_atom_counts
        ]
        cosmo_data = [
            [value for value in grouped.get(count, {}).get("cosmo_rs", []) if value > 0]
            for count in heavy_atom_counts
        ]
    else:
        consolv_data = [
            grouped.get(count, {}).get("consolv", []) for count in heavy_atom_counts
        ]
        cosmo_data = [
            grouped.get(count, {}).get("cosmo_rs", []) for count in heavy_atom_counts
        ]
    positions_consolv = [count - 0.18 for count in heavy_atom_counts]
    positions_cosmo = [count + 0.18 for count in heavy_atom_counts]

    consolv_box = ax.boxplot(
        consolv_data,
        positions=positions_consolv,
        widths=0.30,
        patch_artist=True,
        manage_ticks=False,
        flierprops={
            "marker": "o",
            "markersize": 3,
            "markerfacecolor": CONSOLV_COLOR,
            "markeredgecolor": CONSOLV_COLOR,
            "alpha": 0.7,
        },
    )
    cosmo_box = ax.boxplot(
        cosmo_data,
        positions=positions_cosmo,
        widths=0.30,
        patch_artist=True,
        manage_ticks=False,
        flierprops={
            "marker": "o",
            "markersize": 3,
            "markerfacecolor": COSMO_RS_COLOR,
            "markeredgecolor": COSMO_RS_COLOR,
            "alpha": 0.7,
        },
    )

    for box in consolv_box["boxes"]:
        box.set(facecolor=CONSOLV_COLOR, alpha=0.70, edgecolor=CONSOLV_COLOR)
    for box in cosmo_box["boxes"]:
        box.set(facecolor=COSMO_RS_COLOR, alpha=0.70, edgecolor=COSMO_RS_COLOR)
    for element in ("whiskers", "caps", "medians"):
        for artist in consolv_box[element]:
            artist.set(color=CONSOLV_COLOR, linewidth=1.1)
        for artist in cosmo_box[element]:
            artist.set(color=COSMO_RS_COLOR, linewidth=1.1)

    ax.set_xlabel("Number of heavy atoms")
    ax.set_ylabel(ylabel)
    apply_heavy_atom_xticks([ax], heavy_atom_counts)
    if log_scale:
        ax.set_yscale("log")
    ax.legend(
        handles=[
            Patch(facecolor=CONSOLV_COLOR, alpha=0.70, label="ConSolv"),
            Patch(facecolor=COSMO_RS_COLOR, alpha=0.70, label="COSMO-RS"),
        ],
        frameon=False,
    )
    return True


def draw_error_distribution_plot(ax, rows):
    try:
        import numpy as np
        from scipy.stats import gaussian_kde
    except ImportError as exc:
        raise RuntimeError(
            "numpy and scipy are required to write the prediction-error distribution plot. "
            "Run this script in an environment with scipy installed, e.g. the supramol conda env."
        ) from exc

    consolv_difference = np.array([
        row["reference_kcal_mol"] - row["predicted_kcal_mol"]
        for row in rows
        if row.get("reference_kcal_mol") is not None
        and row.get("predicted_kcal_mol") is not None
    ])
    cosmo_difference = np.array([
        row["reference_kcal_mol"] - row["cosmo_rs_free_energy_kcal_mol"]
        for row in rows
        if row.get("reference_kcal_mol") is not None
        and row.get("cosmo_rs_free_energy_kcal_mol") is not None
    ])
    if len(consolv_difference) == 0 and len(cosmo_difference) == 0:
        return False

    all_values = []
    if len(consolv_difference):
        all_values.extend(consolv_difference.tolist())
    if len(cosmo_difference):
        all_values.extend(cosmo_difference.tolist())
    x_vals = np.linspace(min(all_values), max(all_values), 1000)

    if len(consolv_difference):
        if len(np.unique(consolv_difference)) > 1:
            density = gaussian_kde(consolv_difference)
            ax.plot(x_vals, density(x_vals), c=CONSOLV_DENSITY_COLOR, label="ConSolv", linewidth=2)
        else:
            ax.axvline(consolv_difference[0], c=CONSOLV_DENSITY_COLOR, label="ConSolv", linewidth=2)
    if len(cosmo_difference):
        if len(np.unique(cosmo_difference)) > 1:
            density_cosmo = gaussian_kde(cosmo_difference)
            ax.plot(x_vals, density_cosmo(x_vals), c=COSMO_RS_DENSITY_COLOR, label="COSMO-RS", linewidth=2)
        else:
            ax.axvline(cosmo_difference[0], c=COSMO_RS_DENSITY_COLOR, label="COSMO-RS", linewidth=2)

    ax.set_xlabel(r"$\Delta G_{exp}-\Delta G_{pred}$ [kcal/mol]")
    ax.set_ylabel("Probability")
    ax.set_box_aspect(1)
    ax.legend()
    return True


def r2_score_values(predictions, references):
    if not predictions:
        return None
    ref_mean = sum(references) / len(references)
    ss_res = sum((ref - pred) ** 2 for pred, ref in zip(predictions, references))
    ss_tot = sum((ref - ref_mean) ** 2 for ref in references)
    if ss_tot == 0:
        return None
    return 1.0 - ss_res / ss_tot


def method_comparison_metrics(rows, value_key, label):
    valid_rows = [
        row for row in rows
        if row.get(value_key) is not None
        and row.get("reference_kcal_mol") is not None
        and row.get("reference_kcal_mol") != 0
    ]
    if not valid_rows:
        return {
            "label": label,
            "n": 0,
            "mae_kcal_mol": None,
            "rmse_kcal_mol": None,
            "r2": None,
            "aare_percent": None,
        }

    predictions = [row[value_key] for row in valid_rows]
    references = [row["reference_kcal_mol"] for row in valid_rows]
    errors = [pred - ref for pred, ref in zip(predictions, references)]
    abs_errors = [abs(error) for error in errors]
    rel_errors = [
        100 * abs(error) / abs(reference)
        for error, reference in zip(errors, references)
    ]
    return {
        "label": label,
        "n": len(valid_rows),
        "mae_kcal_mol": sum(abs_errors) / len(abs_errors),
        "rmse_kcal_mol": math.sqrt(sum(error ** 2 for error in errors) / len(errors)),
        "r2": r2_score_values(predictions, references),
        "aare_percent": sum(rel_errors) / len(rel_errors),
    }


def comparison_metrics_block(rows):
    return {
        "n_rows": len(rows),
        "consolv": method_comparison_metrics(rows, "predicted_kcal_mol", "ConSolv"),
        "cosmo_rs": method_comparison_metrics(rows, "cosmo_rs_free_energy_kcal_mol", "COSMO-RS"),
    }


def filter_excluding_gas_or_iodine(rows):
    return [row for row in rows if not row["is_excluded_gas_or_iodine"]]


def filter_max_heavy_atoms(rows, max_heavy_atoms=11):
    filtered = []
    for row in rows:
        heavy_atoms = row.get("solute_heavy_atoms")
        if heavy_atoms in (None, ""):
            continue
        if int(heavy_atoms) <= max_heavy_atoms:
            filtered.append(row)
    return filtered


def write_comparison_rows(path, rows):
    write_rows(path, rows)


def write_comparison_analysis_plot(path, rows, title):
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "matplotlib is required to write comparison analysis plots. Run this script "
            "in an environment with matplotlib installed, e.g. the supramol conda env."
        ) from exc
    configure_plot_style(plt)

    plot_rows = [
        row for row in rows
        if row.get("solute_heavy_atoms") not in (None, "")
        and row.get("reference_kcal_mol") is not None
    ]
    parity_rows = [
        row for row in rows
        if row.get("reference_kcal_mol") is not None
        and (
            row.get("predicted_kcal_mol") is not None
            or row.get("cosmo_rs_free_energy_kcal_mol") is not None
        )
    ]
    if not plot_rows or not parity_rows:
        print(f"Skip comparison plot {path}: no plottable rows.")
        return

    heavy_atom_counts = common_heavy_atom_counts(plot_rows)
    fig, axes = plt.subplots(2, 3, figsize=ANALYSIS_FIGSIZE)

    axes[0, 0].scatter(
        [int(row["solute_heavy_atoms"]) for row in plot_rows],
        [row["reference_kcal_mol"] for row in plot_rows],
        s=28,
        alpha=0.70,
        edgecolors="none",
        color=HEAVY_ATOM_REFERENCE_COLOR,
    )
    axes[0, 0].set_xlabel("Number of heavy atoms")
    axes[0, 0].set_ylabel(r"$\Delta G_{exp}$ [kcal/mol]")
    apply_heavy_atom_xticks([axes[0, 0]], heavy_atom_counts)
    set_free_energy_yticks(
        axes[0, 0],
        [row["reference_kcal_mol"] for row in plot_rows],
    )

    mae_grouped = grouped_method_values(
        plot_rows,
        "prediction_absolute_error_kcal_mol",
        "cosmo_rs_absolute_error_kcal_mol",
    )
    aare_grouped = grouped_method_values(
        plot_rows,
        "prediction_relative_error_percent",
        "cosmo_rs_relative_error_percent",
    )
    draw_method_boxplot(axes[0, 1], mae_grouped, "MAE [kcal/mol]", heavy_atom_counts)
    draw_method_boxplot(axes[0, 2], aare_grouped, "AARE", heavy_atom_counts, log_scale=True)
    draw_parity_plot(axes[1, 0], parity_rows)
    draw_error_distribution_plot(axes[1, 1], parity_rows)
    fig.delaxes(axes[1, 2])

    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=600, bbox_inches="tight")
    plt.close(fig)


def build_comparison_datasets(original_rows, triple_rows, max_heavy_atoms=11):
    base_sets = {
        "original_plus_triple": list(original_rows) + list(triple_rows),
        "original_only": list(original_rows),
    }
    datasets = {}
    for base_name, base_rows in base_sets.items():
        no_gas_iodine = filter_excluding_gas_or_iodine(base_rows)
        datasets[f"{base_name}__exclude_gas_iodine"] = no_gas_iodine
        datasets[f"{base_name}__exclude_gas_iodine_max{max_heavy_atoms}heavy"] = (
            filter_max_heavy_atoms(no_gas_iodine, max_heavy_atoms=max_heavy_atoms)
        )
    return datasets


def write_filtered_dataset_comparison_outputs(output_dir, datasets):
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name, dataset_rows in datasets.items():
        summary[name] = comparison_metrics_block(dataset_rows)
        write_comparison_rows(output_dir / f"{name}.csv", dataset_rows)
        write_comparison_analysis_plot(
            output_dir / f"{name}_analysis.png",
            dataset_rows,
            name.replace("__", " / ").replace("_", " "),
        )

    summary_path = output_dir / "filtered_dataset_comparison_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    return summary_path, summary


def main():
    args = parse_args()
    dielectric_by_name = load_solvent_dielectric_constants(args.solvent_info_path)
    prediction_files, rows = load_prediction_rows(
        args.output_root,
        args.prefix,
        gas_solute_smiles=args.gas_solute_smiles,
        iodine_solute_smiles=args.iodine_solute_smiles,
        dielectric_by_name=dielectric_by_name,
    )

    ids = sorted({row["datapoint_id"] for row in rows})
    ids_set = set(ids)
    duplicates = duplicate_ids(rows)
    missing_expected_ids = [
        datapoint_id
        for datapoint_id in range(args.expected_size)
        if datapoint_id not in ids_set
    ]

    non_gas_rows = [row for row in rows if not row["is_gas_solute"]]
    gas_rows = [row for row in rows if row["is_gas_solute"]]
    non_gas_non_iodine_rows = [row for row in rows if not row["is_excluded_gas_or_iodine"]]
    excluded_gas_or_iodine_rows = [row for row in rows if row["is_excluded_gas_or_iodine"]]

    aggregate = prediction_metrics(rows)
    aggregate_excluding_gas = prediction_metrics(non_gas_rows)
    aggregate_gas_only = prediction_metrics(gas_rows)
    cosmo_rs_aggregate = cosmo_rs_metrics(rows)
    cosmo_rs_aggregate_excluding_gas = cosmo_rs_metrics(non_gas_rows)
    cosmo_rs_aggregate_gas_only = cosmo_rs_metrics(gas_rows)
    aggregate_excluding_gas_or_iodine = prediction_metrics(non_gas_non_iodine_rows)
    cosmo_rs_aggregate_excluding_gas_or_iodine = cosmo_rs_metrics(non_gas_non_iodine_rows)
    below_11_heavy_atoms = prediction_metrics_below_heavy_atoms(rows, threshold=11)
    below_11_heavy_atoms_excluding_gas_or_iodine = prediction_metrics_below_heavy_atoms(
        non_gas_non_iodine_rows,
        threshold=11,
    )
    non_gas_non_iodine_below_11_rows = rows_below_heavy_atoms(
        non_gas_non_iodine_rows,
        threshold=11,
    )
    cosmo_rs_below_11_heavy_atoms_excluding_gas_or_iodine = cosmo_rs_metrics(
        non_gas_non_iodine_below_11_rows
    )
    cosmo_rs_below_11_heavy_atoms_excluding_gas_or_iodine["heavy_atom_threshold"] = 11
    cosmo_rs_below_11_heavy_atoms_excluding_gas_or_iodine["comparison"] = (
        "solute_heavy_atoms < 11"
    )
    relative_error_excluding_gas_or_iodine = average_relative_error_metrics(
        non_gas_non_iodine_rows
    )
    relative_error_below_11_excluding_gas_or_iodine = average_relative_error_metrics(
        non_gas_non_iodine_below_11_rows
    )
    triple_overlap_rows = load_triple_overlap_rows(
        args.triple_overlap_path,
        gas_solute_smiles=args.gas_solute_smiles,
        iodine_solute_smiles=args.iodine_solute_smiles,
    )
    comparison_datasets = build_comparison_datasets(
        rows,
        triple_overlap_rows,
        max_heavy_atoms=11,
    )
    comparison_summary_path, comparison_summary = write_filtered_dataset_comparison_outputs(
        args.comparison_output_dir,
        comparison_datasets,
    )

    per_run = {}
    for prediction_file in prediction_files:
        run_dir = prediction_file.parent.name
        run_rows = [row for row in rows if row["run_dir"] == run_dir]
        per_run[run_dir] = {
            "all": metrics_block(run_rows),
            "excluding_gas_solutes": metrics_block(
                [row for row in run_rows if not row["is_gas_solute"]]
            ),
            "gas_solutes_only": metrics_block(
                [row for row in run_rows if row["is_gas_solute"]]
            ),
        }

    n_rows_with_dielectric = sum(row["solvent_dielectric_constant"] is not None for row in rows)
    n_filtered_rows_with_dielectric = sum(
        row["solvent_dielectric_constant"] is not None
        for row in non_gas_non_iodine_rows
    )

    summary = {
        "unit": "kcal/mol",
        "conversion": (
            "prediction/reference read as kJ/mol and divided by 4.184; "
            "cosmo_rs_free_energy read directly as kcal/mol"
        ),
        "output_root": str(args.output_root),
        "prefix": args.prefix,
        "prediction_files": [str(path) for path in prediction_files],
        "n_prediction_files": len(prediction_files),
        "expected_size": args.expected_size,
        "n_rows": len(rows),
        "n_unique_datapoint_ids": len(ids),
        "min_datapoint_id": min(ids) if ids else None,
        "max_datapoint_id": max(ids) if ids else None,
        "duplicate_datapoint_ids": duplicates,
        "missing_expected_ids": missing_expected_ids,
        "gas_solute_smiles": args.gas_solute_smiles,
        "gas_solute_smiles_present": sorted({
            row["solute_smiles"] for row in gas_rows if row["solute_smiles"] is not None
        }),
        "n_gas_solute_rows": len(gas_rows),
        "iodine_solute_smiles": args.iodine_solute_smiles,
        "iodine_solute_smiles_present": sorted({
            row["solute_smiles"] for row in rows
            if row["is_iodine_solute"] and row["solute_smiles"] is not None
        }),
        "n_excluded_gas_or_iodine_rows": len(excluded_gas_or_iodine_rows),
        "n_non_gas_non_iodine_rows": len(non_gas_non_iodine_rows),
        "n_rows_with_dielectric": n_rows_with_dielectric,
        "n_non_gas_non_iodine_rows_with_dielectric": n_filtered_rows_with_dielectric,
        "aggregate": aggregate,
        "aggregate_excluding_gas_solutes": aggregate_excluding_gas,
        "aggregate_gas_solutes_only": aggregate_gas_only,
        "cosmo_rs_aggregate": cosmo_rs_aggregate,
        "cosmo_rs_aggregate_excluding_gas_solutes": cosmo_rs_aggregate_excluding_gas,
        "cosmo_rs_aggregate_gas_solutes_only": cosmo_rs_aggregate_gas_only,
        "aggregate_excluding_gas_or_iodine": aggregate_excluding_gas_or_iodine,
        "cosmo_rs_aggregate_excluding_gas_or_iodine": cosmo_rs_aggregate_excluding_gas_or_iodine,
        "below_11_heavy_atoms": below_11_heavy_atoms,
        "below_11_heavy_atoms_excluding_gas_or_iodine": (
            below_11_heavy_atoms_excluding_gas_or_iodine
        ),
        "cosmo_rs_below_11_heavy_atoms_excluding_gas_or_iodine": (
            cosmo_rs_below_11_heavy_atoms_excluding_gas_or_iodine
        ),
        "relative_error_excluding_gas_or_iodine": relative_error_excluding_gas_or_iodine,
        "relative_error_below_11_excluding_gas_or_iodine": (
            relative_error_below_11_excluding_gas_or_iodine
        ),
        "triple_overlap_path": str(args.triple_overlap_path),
        "n_triple_overlap_rows": len(triple_overlap_rows),
        "comparison_output_dir": str(args.comparison_output_dir),
        "comparison_summary_path": str(comparison_summary_path),
        "comparison_datasets": comparison_summary,
        "metrics": {
            "all": metrics_block(rows),
            "excluding_gas_solutes": metrics_block(non_gas_rows),
            "gas_solutes_only": metrics_block(gas_rows),
            "excluding_gas_or_iodine": metrics_block(non_gas_non_iodine_rows),
        },
        "per_run": per_run,
    }

    write_rows(args.csv_out, rows)
    write_summary(args.summary_out, summary)
    write_pairplot(args.pairplot_out, rows)
    write_mae_by_heavy_atoms_plot(args.mae_heavy_atoms_out, rows)
    write_heavy_atom_reference_relative_error_plot(
        args.heavy_atom_analysis_out,
        non_gas_non_iodine_rows,
    )

    print(f"Prediction files: {len(prediction_files)}")
    print(f"Rows: {len(rows)}")
    print(f"Unique datapoint IDs: {len(ids)}")
    print(f"Gas-solute rows excluded: {len(gas_rows)}")
    print(f"Gas solutes present: {summary['gas_solute_smiles_present']}")
    print(f"Iodine solutes present: {summary['iodine_solute_smiles_present']}")
    print(f"Rows excluding gas or iodine: {len(non_gas_non_iodine_rows)}")
    print(f"Rows with dielectric constants: {n_rows_with_dielectric}")
    print(f"Filtered rows with dielectric constants: {n_filtered_rows_with_dielectric}")
    print(f"Prediction MAE: {aggregate['mae_kcal_mol']:.6f} kcal/mol")
    print(f"Prediction RMSE: {aggregate['rmse_kcal_mol']:.6f} kcal/mol")
    print(
        "Prediction MAE excluding gas solutes: "
        f"{aggregate_excluding_gas['mae_kcal_mol']:.6f} kcal/mol"
    )
    print(
        "Prediction RMSE excluding gas solutes: "
        f"{aggregate_excluding_gas['rmse_kcal_mol']:.6f} kcal/mol"
    )
    print(f"COSMO-RS MAE: {cosmo_rs_aggregate['mae_kcal_mol']:.6f} kcal/mol")
    print(f"COSMO-RS RMSE: {cosmo_rs_aggregate['rmse_kcal_mol']:.6f} kcal/mol")
    print(
        "COSMO-RS MAE excluding gas solutes: "
        f"{cosmo_rs_aggregate_excluding_gas['mae_kcal_mol']:.6f} kcal/mol"
    )
    print(
        "COSMO-RS RMSE excluding gas solutes: "
        f"{cosmo_rs_aggregate_excluding_gas['rmse_kcal_mol']:.6f} kcal/mol"
    )
    print(
        "ConSolv MAE excluding gas or iodine: "
        f"{aggregate_excluding_gas_or_iodine['mae_kcal_mol']:.6f} kcal/mol"
    )
    print(
        "ConSolv RMSE excluding gas or iodine: "
        f"{aggregate_excluding_gas_or_iodine['rmse_kcal_mol']:.6f} kcal/mol"
    )
    print(
        "COSMO-RS MAE excluding gas or iodine: "
        f"{cosmo_rs_aggregate_excluding_gas_or_iodine['mae_kcal_mol']:.6f} kcal/mol"
    )
    print(
        "COSMO-RS RMSE excluding gas or iodine: "
        f"{cosmo_rs_aggregate_excluding_gas_or_iodine['rmse_kcal_mol']:.6f} kcal/mol"
    )
    print(
        "ConSolv MAE for <11 heavy atoms: "
        f"{format_optional_metric(below_11_heavy_atoms['mae_kcal_mol'])} kcal/mol "
        f"(n={below_11_heavy_atoms['n']})"
    )
    print(
        "ConSolv RMSE for <11 heavy atoms: "
        f"{format_optional_metric(below_11_heavy_atoms['rmse_kcal_mol'])} kcal/mol"
    )
    print(
        "ConSolv MAE for <11 heavy atoms excluding gas or iodine: "
        f"{format_optional_metric(below_11_heavy_atoms_excluding_gas_or_iodine['mae_kcal_mol'])} kcal/mol "
        f"(n={below_11_heavy_atoms_excluding_gas_or_iodine['n']})"
    )
    print(
        "ConSolv RMSE for <11 heavy atoms excluding gas or iodine: "
        f"{format_optional_metric(below_11_heavy_atoms_excluding_gas_or_iodine['rmse_kcal_mol'])} kcal/mol"
    )
    print(
        "COSMO-RS MAE for <11 heavy atoms excluding gas or iodine: "
        f"{format_optional_metric(cosmo_rs_below_11_heavy_atoms_excluding_gas_or_iodine['mae_kcal_mol'])} kcal/mol "
        f"(n={cosmo_rs_below_11_heavy_atoms_excluding_gas_or_iodine['n']})"
    )
    print(
        "COSMO-RS RMSE for <11 heavy atoms excluding gas or iodine: "
        f"{format_optional_metric(cosmo_rs_below_11_heavy_atoms_excluding_gas_or_iodine['rmse_kcal_mol'])} kcal/mol"
    )
    print(
        "ConSolv average absolute relative error excluding gas or iodine: "
        f"{format_optional_metric(relative_error_excluding_gas_or_iodine['prediction_mean_absolute_relative_error_percent'])}% "
        f"(n={relative_error_excluding_gas_or_iodine['prediction_n']})"
    )
    print(
        "COSMO-RS average absolute relative error excluding gas or iodine: "
        f"{format_optional_metric(relative_error_excluding_gas_or_iodine['cosmo_rs_mean_absolute_relative_error_percent'])}% "
        f"(n={relative_error_excluding_gas_or_iodine['cosmo_rs_n']})"
    )
    print(
        "ConSolv average absolute relative error for <11 heavy atoms excluding gas or iodine: "
        f"{format_optional_metric(relative_error_below_11_excluding_gas_or_iodine['prediction_mean_absolute_relative_error_percent'])}% "
        f"(n={relative_error_below_11_excluding_gas_or_iodine['prediction_n']})"
    )
    print(
        "COSMO-RS average absolute relative error for <11 heavy atoms excluding gas or iodine: "
        f"{format_optional_metric(relative_error_below_11_excluding_gas_or_iodine['cosmo_rs_mean_absolute_relative_error_percent'])}% "
        f"(n={relative_error_below_11_excluding_gas_or_iodine['cosmo_rs_n']})"
    )
    print(f"Triple-overlap rows loaded: {len(triple_overlap_rows)}")
    print(f"Wrote filtered dataset comparison summary: {comparison_summary_path}")
    for name, metrics in comparison_summary.items():
        consolv = metrics["consolv"]
        cosmo_rs = metrics["cosmo_rs"]
        print(
            f"{name}: rows={metrics['n_rows']}; "
            f"ConSolv MAE/RMSE/R2/AARE="
            f"{format_optional_metric(consolv['mae_kcal_mol'])}/"
            f"{format_optional_metric(consolv['rmse_kcal_mol'])}/"
            f"{format_optional_metric(consolv['r2'])}/"
            f"{format_optional_metric(consolv['aare_percent'])}%; "
            f"COSMO-RS MAE/RMSE/R2/AARE="
            f"{format_optional_metric(cosmo_rs['mae_kcal_mol'])}/"
            f"{format_optional_metric(cosmo_rs['rmse_kcal_mol'])}/"
            f"{format_optional_metric(cosmo_rs['r2'])}/"
            f"{format_optional_metric(cosmo_rs['aare_percent'])}%"
        )
    if duplicates:
        print(f"Duplicate datapoint IDs: {duplicates}")
    if missing_expected_ids:
        print(f"Missing expected IDs: {missing_expected_ids}")
    print(f"Wrote CSV: {args.csv_out}")
    print(f"Wrote summary: {args.summary_out}")
    print(f"Wrote pairplot: {args.pairplot_out}")
    print(f"Wrote heavy-atom MAE plot: {args.mae_heavy_atoms_out}")
    print(f"Wrote heavy-atom reference/relative-error plot: {args.heavy_atom_analysis_out}")


if __name__ == "__main__":
    main()
