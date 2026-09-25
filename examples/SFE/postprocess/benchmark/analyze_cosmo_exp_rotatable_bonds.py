#!/usr/bin/env python3
"""Analyze heavy atoms and rotatable bonds in the COSMO/experiment test set."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors


KJ_PER_KCAL = 4.184
THRESHOLD_KCAL_MOL = -10.0
THRESHOLD_KJ_MOL = THRESHOLD_KCAL_MOL * KJ_PER_KCAL


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("/ds/project/linying/Datasets/cosmo_exp_solvatum_upto19"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def summarize(group: pd.DataFrame) -> dict[str, int | float]:
    defined = group["rotatable_bond_fraction"].notna()
    total_heavy = int(group["n_heavy"].sum())
    total_rotatable = int(group["n_rotatable"].sum())
    return {
        "n_datapoints": int(len(group)),
        "n_unique_solutes": int(group["mol_id"].nunique()),
        "n_defined_fractions": int(defined.sum()),
        "n_undefined_fractions": int((~defined).sum()),
        "mean_n_heavy": float(group["n_heavy"].mean()),
        "mean_n_rotatable": float(group["n_rotatable"].mean()),
        "mean_rotatable_bond_fraction": float(
            group.loc[defined, "rotatable_bond_fraction"].mean()
        ),
        "pooled_rotatable_bond_fraction": total_rotatable / total_heavy,
        "total_n_heavy": total_heavy,
        "total_n_rotatable": total_rotatable,
    }


def main() -> None:
    args = parse_args()
    database_path = args.data_dir / "database.npz"
    smiles_path = args.data_dir / "smiles.csv"
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    with np.load(database_path) as database:
        ids = np.asarray(database["id"], dtype=int)
        # database.npz stores the raw source kcal/mol values. The dataset
        # loader used by the evaluator multiplies dF by scale_U=4.184.
        free_energy_raw_kcal = np.asarray(database["dF"], dtype=float)
        free_energy_kj = free_energy_raw_kcal * KJ_PER_KCAL

    metadata = pd.read_csv(smiles_path, sep=";").sort_values("id")
    if len(metadata) != len(ids) or not np.array_equal(metadata["id"], ids):
        raise ValueError("database.npz IDs and smiles.csv rows are not aligned")

    metadata_kj = metadata["solvation_free_energy"].to_numpy(float) * KJ_PER_KCAL
    if not np.allclose(free_energy_kj, metadata_kj, rtol=0.0, atol=1e-10):
        raise ValueError(
            "Loader-scaled dF does not equal metadata kcal/mol converted to kJ/mol"
        )

    rows = []
    for row, d_f_kj in zip(metadata.itertuples(index=False), free_energy_kj):
        mol = Chem.MolFromSmiles(row.solute_smiles)
        if mol is None:
            raise ValueError(f"RDKit failed to parse ID {row.id}: {row.solute_smiles}")
        n_heavy = int(mol.GetNumHeavyAtoms())
        n_rotatable = int(rdMolDescriptors.CalcNumRotatableBonds(mol, strict=True))
        fraction = n_rotatable / n_heavy if n_heavy else np.nan
        if d_f_kj < THRESHOLD_KJ_MOL:
            subset = "dF_lt_-10_kcal_mol"
        elif d_f_kj > THRESHOLD_KJ_MOL:
            subset = "dF_gt_-10_kcal_mol"
        else:
            subset = "dF_eq_-10_kcal_mol"
        rows.append(
            {
                "id": int(row.id),
                "mol_id": row.mol_id,
                "solute_smiles": row.solute_smiles,
                "solvent_id": int(row.solvent_id),
                "solvent_name": row.solvent_name,
                "free_energy_kj_mol": float(d_f_kj),
                "free_energy_kcal_mol": float(d_f_kj / KJ_PER_KCAL),
                "subset": subset,
                "n_heavy": n_heavy,
                "n_rotatable": n_rotatable,
                "rotatable_bond_fraction": fraction,
            }
        )

    result = pd.DataFrame(rows)
    result.to_csv(output_dir / "per_datapoint_rotatable_bonds.csv", index=False)

    result[result["subset"] == "dF_lt_-10_kcal_mol"].to_csv(
        output_dir / "individual_dF_lt_-10_kcal_mol.csv", index=False
    )
    result[result["subset"] == "dF_gt_-10_kcal_mol"].to_csv(
        output_dir / "individual_dF_gt_-10_kcal_mol.csv", index=False
    )

    group_order = [
        "dF_lt_-10_kcal_mol",
        "dF_gt_-10_kcal_mol",
        "dF_eq_-10_kcal_mol",
    ]
    summaries = {
        group_name: summarize(result[result["subset"] == group_name])
        for group_name in group_order
        if (result["subset"] == group_name).any()
    }
    summary = {
        "dataset": "cosmo_exp_solvatum_upto19 testing split",
        "database_path": str(database_path.resolve()),
        "smiles_path": str(smiles_path.resolve()),
        "n_total_datapoints": int(len(result)),
        "threshold_kcal_mol": THRESHOLD_KCAL_MOL,
        "threshold_kj_mol": THRESHOLD_KJ_MOL,
        "comparison": "strict (< and >); equality is reported separately if present",
        "rdkit_version": rdBase.rdkitVersion,
        "rotatable_bond_definition": "rdMolDescriptors.CalcNumRotatableBonds(strict=True)",
        "heavy_atom_definition": "Mol.GetNumHeavyAtoms()",
        "groups": summaries,
    }
    with (output_dir / "summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2)

    summary_rows = [
        {"subset": name, **values} for name, values in summaries.items()
    ]
    pd.DataFrame(summary_rows).to_csv(output_dir / "subset_summary.csv", index=False)

    lt = summaries["dF_lt_-10_kcal_mol"]
    gt = summaries["dF_gt_-10_kcal_mol"]
    report = f"""# COSMO/experimental rotatable-bond analysis

The evaluator loads **{len(result)} datapoints** after preprocessing and scales
the cached free energies from kcal/mol to kJ/mol. The strict split threshold is
{THRESHOLD_KJ_MOL:.2f} kJ/mol ({THRESHOLD_KCAL_MOL:.1f} kcal/mol).

| Subset | Datapoints | Unique solutes | Mean N_heavy | Mean N_rota | Mean N_rota/N_heavy | Pooled N_rota/N_heavy |
|---|---:|---:|---:|---:|---:|---:|
| dF < -10 kcal/mol | {lt['n_datapoints']} | {lt['n_unique_solutes']} | {lt['mean_n_heavy']:.6f} | {lt['mean_n_rotatable']:.6f} | {lt['mean_rotatable_bond_fraction']:.6f} | {lt['pooled_rotatable_bond_fraction']:.6f} |
| dF > -10 kcal/mol | {gt['n_datapoints']} | {gt['n_unique_solutes']} | {gt['mean_n_heavy']:.6f} | {gt['mean_n_rotatable']:.6f} | {gt['mean_rotatable_bond_fraction']:.6f} | {gt['pooled_rotatable_bond_fraction']:.6f} |

No datapoint is exactly -10 kcal/mol. The arithmetic mean of the individual
fractions excludes one undefined ratio in the greater-than subset: ID 0 is
`[H][H]`, with zero heavy atoms. The pooled ratio is
`sum(N_rota) / sum(N_heavy)` and remains defined.

Counts use RDKit {rdBase.rdkitVersion}, `Mol.GetNumHeavyAtoms()`, and
`CalcNumRotatableBonds(strict=True)`.
"""
    (output_dir / "analysis_report.md").write_text(report)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
