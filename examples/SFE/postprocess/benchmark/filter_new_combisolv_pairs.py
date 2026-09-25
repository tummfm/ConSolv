#!/usr/bin/env python3
"""Filter CombiSolv datapairs that are not present in Solv@TUM.

The comparison is done on uniform molecule identifiers generated from SMILES,
so equivalent SMILES strings can still match the same solute/solvent pair.
"""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import pandas as pd
from rdkit import Chem, RDLogger

try:
    from rdkit.Chem import inchi
except ImportError:  # pragma: no cover - depends on the RDKit build.
    inchi = None


DEFAULT_COMBISOLV_PATH = Path(
    "/ds/project/linying/Datasets/benchmark/1-s2.0-S1385894721008925-mmc1.txt"
)
DEFAULT_SOLVATUM_PATH = Path("/ds/project/linying/Datasets/conditional_solvent/smiles.csv")
DEFAULT_OUTPUT_PATH = Path(__file__).with_name("combisolv_pairs_not_in_solvatum.csv")
DEFAULT_SUMMARY_PATH = Path(__file__).with_name("combisolv_pairs_not_in_solvatum_summary.json")


COMBISOLV_SOLUTE_COL = "mol solute"
COMBISOLV_SOLVENT_COL = "mol solvent"
SOLVATUM_SOLUTE_COL = "solute_smiles"
SOLVATUM_SOLVENT_COL = "solvent_smiles"


@lru_cache(maxsize=None)
def molecule_identifier(smiles: str, method: str, include_stereo: bool) -> str | None:
    """Return a stable molecule identifier for a SMILES string."""
    if pd.isna(smiles):
        return None

    smiles = str(smiles).strip()
    if not smiles:
        return None

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    if method == "inchikey":
        if inchi is None:
            raise RuntimeError(
                "RDKit was built without InChI support. Use --identifier canonical_smiles."
            )
        return inchi.MolToInchiKey(mol)

    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=include_stereo)


def require_columns(df: pd.DataFrame, columns: Iterable[str], path: Path) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")


def add_pair_identifiers(
    df: pd.DataFrame,
    solute_col: str,
    solvent_col: str,
    method: str,
    include_stereo: bool,
    prefix: str,
) -> pd.DataFrame:
    df = df.copy()
    df[f"{prefix}_solute_id"] = df[solute_col].map(
        lambda smiles: molecule_identifier(smiles, method, include_stereo)
    )
    df[f"{prefix}_solvent_id"] = df[solvent_col].map(
        lambda smiles: molecule_identifier(smiles, method, include_stereo)
    )
    df[f"{prefix}_pair_id"] = list(zip(df[f"{prefix}_solute_id"], df[f"{prefix}_solvent_id"]))
    return df


def filter_new_pairs(args: argparse.Namespace) -> dict[str, int | str]:
    RDLogger.DisableLog("rdApp.*")

    combisolv = pd.read_csv(args.combisolv_path, nrows=args.nrows)
    solvatum = pd.read_csv(args.solvatum_path, sep=args.solvatum_sep)

    require_columns(
        combisolv,
        [COMBISOLV_SOLUTE_COL, COMBISOLV_SOLVENT_COL],
        args.combisolv_path,
    )
    require_columns(
        solvatum,
        [SOLVATUM_SOLUTE_COL, SOLVATUM_SOLVENT_COL],
        args.solvatum_path,
    )

    combisolv = add_pair_identifiers(
        combisolv,
        COMBISOLV_SOLUTE_COL,
        COMBISOLV_SOLVENT_COL,
        args.identifier,
        not args.ignore_stereo,
        "combisolv",
    )
    solvatum = add_pair_identifiers(
        solvatum,
        SOLVATUM_SOLUTE_COL,
        SOLVATUM_SOLVENT_COL,
        args.identifier,
        not args.ignore_stereo,
        "solvatum",
    )

    invalid_combisolv = combisolv[
        combisolv["combisolv_solute_id"].isna() | combisolv["combisolv_solvent_id"].isna()
    ]
    invalid_solvatum = solvatum[
        solvatum["solvatum_solute_id"].isna() | solvatum["solvatum_solvent_id"].isna()
    ]

    solvatum_pair_ids = set(
        solvatum.loc[
            solvatum["solvatum_solute_id"].notna() & solvatum["solvatum_solvent_id"].notna(),
            "solvatum_pair_id",
        ]
    )

    comparable_combisolv = combisolv[
        combisolv["combisolv_solute_id"].notna() & combisolv["combisolv_solvent_id"].notna()
    ]
    new_pairs = comparable_combisolv[
        ~comparable_combisolv["combisolv_pair_id"].isin(solvatum_pair_ids)
    ].copy()

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    new_pairs.to_csv(args.output_path, index=False)

    summary: dict[str, int | str] = {
        "identifier": args.identifier,
        "include_stereo": str(not args.ignore_stereo),
        "combisolv_path": str(args.combisolv_path),
        "solvatum_path": str(args.solvatum_path),
        "output_path": str(args.output_path),
        "combisolv_rows": int(len(combisolv)),
        "solvatum_rows": int(len(solvatum)),
        "solvatum_unique_pairs": int(len(solvatum_pair_ids)),
        "new_combisolv_rows": int(len(new_pairs)),
        "new_combisolv_unique_pairs": int(new_pairs["combisolv_pair_id"].nunique()),
        "invalid_combisolv_rows": int(len(invalid_combisolv)),
        "invalid_solvatum_rows": int(len(invalid_solvatum)),
    }

    if args.summary_path:
        args.summary_path.parent.mkdir(parents=True, exist_ok=True)
        args.summary_path.write_text(json.dumps(summary, indent=2) + "\n")

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Write CombiSolv solute/solvent datapairs that are not present in Solv@TUM "
            "after normalizing both molecules from SMILES."
        )
    )
    parser.add_argument("--combisolv-path", type=Path, default=DEFAULT_COMBISOLV_PATH)
    parser.add_argument("--solvatum-path", type=Path, default=DEFAULT_SOLVATUM_PATH)
    parser.add_argument("--solvatum-sep", default=";")
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--summary-path", type=Path, default=DEFAULT_SUMMARY_PATH)
    parser.add_argument(
        "--identifier",
        choices=["inchikey", "canonical_smiles"],
        default="inchikey",
        help="Uniform molecule identifier used for comparison.",
    )
    parser.add_argument(
        "--ignore-stereo",
        action="store_true",
        help="Only used with --identifier canonical_smiles.",
    )
    parser.add_argument(
        "--nrows",
        type=int,
        default=None,
        help="Optional number of CombiSolv rows to read for quick tests.",
    )
    return parser.parse_args()


def main() -> None:
    summary = filter_new_pairs(parse_args())
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
