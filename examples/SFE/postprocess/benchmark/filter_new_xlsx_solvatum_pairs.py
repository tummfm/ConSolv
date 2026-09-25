#!/usr/bin/env python3
"""Filter spreadsheet datapairs that are not present in Solv@TUM.

The benchmark spreadsheet may use different headers from the CombiSolv text
file, so this script autodetects solute/solvent SMILES columns by default.
"""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
from rdkit import Chem, RDLogger

try:
    from rdkit.Chem import inchi
except ImportError:  # pragma: no cover - depends on the RDKit build.
    inchi = None


DEFAULT_XLSX_PATH = Path("/ds/project/linying/Datasets/benchmark/1-s2.0-S1385894721008925-mmc2.xlsx")
DEFAULT_SOLVATUM_PATH = Path("/ds/project/linying/Datasets/conditional_solvent/smiles.csv")
DEFAULT_OUTPUT_PATH = Path(__file__).with_name("xlsx_pairs_not_in_solvatum.csv")
DEFAULT_SUMMARY_PATH = Path(__file__).with_name("xlsx_pairs_not_in_solvatum_summary.json")
DEFAULT_SELECTED_OUTPUT_PATH = Path(__file__).with_name(
    "xlsx_pairs_not_in_solvatum_selected_solvents.csv"
)

DEFAULT_SELECTED_SOLVENT_IDS = (
    2, 3, 95, 4, 5, 6, 63, 80, 97, 7, 86, 50, 8, 65, 9, 10, 11, 14, 15, 67,
    16, 17, 103, 52, 53, 19, 61, 69, 88, 23, 24, 25, 28, 29, 30, 31, 71, 72,
    107, 54, 33, 109, 34, 55, 56, 38, 41, 59, 74, 78, 42, 43, 44, 45, 58, 57,
    83, 93, 66, 18, 12, 40, 20, 46, 49, 39,
)

SOLVATUM_SOLUTE_COL = "solute_smiles"
SOLVATUM_SOLVENT_COL = "solvent_smiles"
SOLVATUM_SOLVENT_ID_COL = "solvent_id"
SOLVATUM_SOLVENT_NAME_COL = "solvent_name"

SOLUTE_CANDIDATES = (
    "smiles_solute",
    "solute_smiles",
    "mol solute",
    "solute",
    "solute_smile",
)
SOLVENT_CANDIDATES = (
    "smiles_solvent",
    "solvent_smiles",
    "mol solvent",
    "solvent",
    "solvent_smile",
)


@lru_cache(maxsize=None)
def molecule_identifier(smiles: str, method: str, include_stereo: bool) -> str | None:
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


def detect_column(df: pd.DataFrame, candidates: Iterable[str], explicit: str | None, label: str) -> str:
    if explicit:
        if explicit not in df.columns:
            raise ValueError(f"Requested {label} column {explicit!r} is not in the spreadsheet.")
        return explicit

    normalized_to_column = {str(column).strip().lower(): column for column in df.columns}
    for candidate in candidates:
        column = normalized_to_column.get(candidate.lower())
        if column is not None:
            return str(column)

    raise ValueError(
        f"Could not detect the {label} SMILES column. Available columns: {list(df.columns)}"
    )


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


def parse_solvent_ids(raw_ids: str | None) -> list[int]:
    if raw_ids is None:
        return list(DEFAULT_SELECTED_SOLVENT_IDS)

    solvent_ids = []
    for raw_id in raw_ids.split(","):
        raw_id = raw_id.strip()
        if raw_id:
            solvent_ids.append(int(raw_id))
    return solvent_ids


def selected_solvent_lookup(
    solvatum: pd.DataFrame,
    solvent_ids: list[int],
    method: str,
    include_stereo: bool,
    solvatum_path: Path,
) -> dict[str, dict[str, str]]:
    require_columns(
        solvatum,
        [SOLVATUM_SOLVENT_ID_COL, SOLVATUM_SOLVENT_COL, SOLVATUM_SOLVENT_NAME_COL],
        solvatum_path,
    )

    selected = solvatum[solvatum[SOLVATUM_SOLVENT_ID_COL].isin(solvent_ids)].copy()
    selected["selected_solvent_identifier"] = selected[SOLVATUM_SOLVENT_COL].map(
        lambda smiles: molecule_identifier(smiles, method, include_stereo)
    )
    selected = selected[selected["selected_solvent_identifier"].notna()]

    lookup: dict[str, dict[str, str]] = {}
    for identifier, group in selected.groupby("selected_solvent_identifier", dropna=True):
        lookup[str(identifier)] = {
            "selected_solvent_ids": ",".join(
                str(int(solvent_id)) for solvent_id in sorted(group[SOLVATUM_SOLVENT_ID_COL].unique())
            ),
            "selected_solvent_names": "; ".join(
                str(name) for name in sorted(group[SOLVATUM_SOLVENT_NAME_COL].dropna().astype(str).unique())
            ),
        }
    return lookup


def filter_new_pairs(args: argparse.Namespace) -> dict[str, Any]:
    RDLogger.DisableLog("rdApp.*")

    spreadsheet = pd.read_excel(args.xlsx_path, sheet_name=args.sheet_name)
    solvatum = pd.read_csv(args.solvatum_path, sep=args.solvatum_sep)

    xlsx_solute_col = detect_column(
        spreadsheet, SOLUTE_CANDIDATES, args.xlsx_solute_col, "spreadsheet solute"
    )
    xlsx_solvent_col = detect_column(
        spreadsheet, SOLVENT_CANDIDATES, args.xlsx_solvent_col, "spreadsheet solvent"
    )
    require_columns(
        solvatum,
        [SOLVATUM_SOLUTE_COL, SOLVATUM_SOLVENT_COL, SOLVATUM_SOLVENT_ID_COL, SOLVATUM_SOLVENT_NAME_COL],
        args.solvatum_path,
    )

    spreadsheet = add_pair_identifiers(
        spreadsheet,
        xlsx_solute_col,
        xlsx_solvent_col,
        args.identifier,
        not args.ignore_stereo,
        "xlsx",
    )
    solvatum = add_pair_identifiers(
        solvatum,
        SOLVATUM_SOLUTE_COL,
        SOLVATUM_SOLVENT_COL,
        args.identifier,
        not args.ignore_stereo,
        "solvatum",
    )

    invalid_xlsx = spreadsheet[spreadsheet["xlsx_solute_id"].isna() | spreadsheet["xlsx_solvent_id"].isna()]
    invalid_solvatum = solvatum[
        solvatum["solvatum_solute_id"].isna() | solvatum["solvatum_solvent_id"].isna()
    ]

    solvatum_pair_ids = set(
        solvatum.loc[
            solvatum["solvatum_solute_id"].notna() & solvatum["solvatum_solvent_id"].notna(),
            "solvatum_pair_id",
        ]
    )
    comparable_xlsx = spreadsheet[
        spreadsheet["xlsx_solute_id"].notna() & spreadsheet["xlsx_solvent_id"].notna()
    ]
    new_pairs = comparable_xlsx[~comparable_xlsx["xlsx_pair_id"].isin(solvatum_pair_ids)].copy()

    selected_solvent_ids = parse_solvent_ids(args.selected_solvent_ids)
    solvent_lookup = selected_solvent_lookup(
        solvatum,
        selected_solvent_ids,
        args.identifier,
        not args.ignore_stereo,
        args.solvatum_path,
    )
    selected_solvent_info = new_pairs["xlsx_solvent_id"].map(solvent_lookup)
    selected_new_pairs = new_pairs[selected_solvent_info.notna()].copy()
    if not selected_new_pairs.empty:
        selected_info_df = pd.DataFrame(
            selected_solvent_info.dropna().tolist(),
            index=selected_new_pairs.index,
        )
        selected_new_pairs = selected_new_pairs.join(selected_info_df)

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    new_pairs.to_csv(args.output_path, index=False)

    if args.selected_output_path:
        args.selected_output_path.parent.mkdir(parents=True, exist_ok=True)
        selected_new_pairs.to_csv(args.selected_output_path, index=False)

    summary: dict[str, Any] = {
        "identifier": args.identifier,
        "include_stereo": not args.ignore_stereo,
        "xlsx_path": str(args.xlsx_path),
        "xlsx_sheet": args.sheet_name,
        "xlsx_solute_col": xlsx_solute_col,
        "xlsx_solvent_col": xlsx_solvent_col,
        "solvatum_path": str(args.solvatum_path),
        "output_path": str(args.output_path),
        "xlsx_rows": int(len(spreadsheet)),
        "solvatum_rows": int(len(solvatum)),
        "solvatum_unique_pairs": int(len(solvatum_pair_ids)),
        "new_xlsx_rows": int(len(new_pairs)),
        "new_xlsx_unique_pairs": int(new_pairs["xlsx_pair_id"].nunique()),
        "selected_solvent_ids": selected_solvent_ids,
        "selected_solvent_lookup_size": int(len(solvent_lookup)),
        "selected_solvent_filtered_rows": int(len(selected_new_pairs)),
        "selected_solvent_filtered_unique_pairs": int(selected_new_pairs["xlsx_pair_id"].nunique()),
        "selected_output_path": str(args.selected_output_path) if args.selected_output_path else None,
        "invalid_xlsx_rows": int(len(invalid_xlsx)),
        "invalid_solvatum_rows": int(len(invalid_solvatum)),
    }

    if args.summary_path:
        args.summary_path.parent.mkdir(parents=True, exist_ok=True)
        args.summary_path.write_text(json.dumps(summary, indent=2) + "\n")

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Write benchmark spreadsheet solute/solvent datapairs that are not present "
            "in Solv@TUM after normalizing both molecules from SMILES."
        )
    )
    parser.add_argument("--xlsx-path", type=Path, default=DEFAULT_XLSX_PATH)
    parser.add_argument("--sheet-name", default="data")
    parser.add_argument("--xlsx-solute-col", default=None)
    parser.add_argument("--xlsx-solvent-col", default=None)
    parser.add_argument("--solvatum-path", type=Path, default=DEFAULT_SOLVATUM_PATH)
    parser.add_argument("--solvatum-sep", default=";")
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--summary-path", type=Path, default=DEFAULT_SUMMARY_PATH)
    parser.add_argument("--selected-output-path", type=Path, default=DEFAULT_SELECTED_OUTPUT_PATH)
    parser.add_argument(
        "--selected-solvent-ids",
        default=",".join(str(solvent_id) for solvent_id in DEFAULT_SELECTED_SOLVENT_IDS),
        help="Comma-separated Solv@TUM solvent IDs to count among the filtered spreadsheet rows.",
    )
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
    return parser.parse_args()


def main() -> None:
    summary = filter_new_pairs(parse_args())
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
