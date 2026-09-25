import os
os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")
os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "float32")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["JAX_PLATFORMS"] = "cpu"

import numpy as onp
from pathlib import Path
from jax import tree_util, lax, random
import jax.numpy as jnp
from chemutils.datasets import combined_freesolv_solvatum
import pickle
import pandas as pd
from functools import reduce
import jax
from jax_md import space

dataset, info = combined_freesolv_solvatum.download_combined(
    "/ds/project/linying/Datasets",
    fractional=False,
    split=None,
)
dataset = dataset["training"]

box = jnp.eye(3) * 50.0

# _displacement_fn, shift_fn = space.periodic_general(box, fractional_coordinates=False)
_, shift_fn = space.periodic(onp.diag(box))
dataset["R"] = jax.vmap(shift_fn, in_axes=(0, None))(dataset["R"], 0.5 * jnp.diag(box))
dataset["R"] = onp.array(dataset["R"])  # Convert to numpy array for compatibility

# traj folders name pattern
output_root = Path(__file__).resolve().parent / "output"
ref_dirs = [
    output_root / "SPICE_ReSolv_permol_MACE_2026_7_26_20_28_*",
]
out_dir = output_root / "SPICE_ReSolv_permol_MACE_2026_7_26_20_28_combined"
smiles = pd.read_csv("/ds/project/linying/Datasets/conditional_solvent/smiles.csv", sep=";")

def _has_glob(path):
    return any(char in str(path) for char in "*?[")


def _pkl_sort_key(path):
    stem = path.stem
    suffix = stem.rsplit("_", 1)[-1]
    return (int(suffix) if suffix.isdigit() else float("inf"), str(path.parent), path.name)


def _concat_trees(trees):
    if not trees:
        raise ValueError("No trajectory states were loaded.")
    return reduce(
        lambda x, y: tree_util.tree_map(lambda a, b: jnp.concatenate([a, b]), x, y),
        trees,
    )


def _resolve_ref_dirs(ref_dirs):
    if isinstance(ref_dirs, (str, Path)):
        ref_dirs = [ref_dirs]

    resolved = []
    for ref_dir in ref_dirs:
        resolved.extend(_resolve_ref_dir(ref_dir))

    if not resolved:
        patterns = ", ".join(str(path) for path in ref_dirs)
        raise FileNotFoundError(f"No trajectory folders match: {patterns}")

    return sorted(set(resolved))


def _resolve_ref_dir(ref_dir):
    ref_dir = Path(ref_dir)
    if _has_glob(ref_dir):
        ref_dirs = sorted(path for path in ref_dir.parent.glob(ref_dir.name) if path.is_dir())
    else:
        ref_dirs = [ref_dir]

    if not ref_dirs:
        raise FileNotFoundError(f"No trajectory folders match {ref_dir}")
    return ref_dirs


def _load_trajectory_parts(ref_dirs):
    successful_parts = []
    failed_parts = []
    loaded_files = []

    ref_dirs = _resolve_ref_dirs(ref_dirs)
    for current_dir in ref_dirs:
        data_files = sorted(current_dir.glob("initial_trajstates_[0-9]*.pkl"), key=_pkl_sort_key)
        if not data_files:
            data_files = [current_dir / "initial_trajstates_permol.pkl"]

        for data_file in data_files:
            if not data_file.exists():
                continue
            successful_part, failed_part = onp.load(data_file, allow_pickle=True)
            successful_parts.append(successful_part)
            failed_parts.append(failed_part)
            loaded_files.append(data_file)

    if not loaded_files:
        searched = ", ".join(str(path) for path in ref_dirs)
        raise FileNotFoundError(f"No initial_trajstates pkl files found under: {searched}")

    print("loaded trajectory files:")
    for data_file in loaded_files:
        print(f"  {data_file}")

    return _concat_trees(successful_parts), _concat_trees(failed_parts)


def trajectory_broadcasting(ref_dirs, out_dir=None):
    resolved_ref_dirs = _resolve_ref_dirs(ref_dirs)
    sucessful, failed = _load_trajectory_parts(resolved_ref_dirs)
    out_dir = Path(out_dir) if out_dir is not None else resolved_ref_dirs[0]
    out_dir.mkdir(parents=True, exist_ok=True)

    training_ids = dataset["id"]
    print(f"The total training number is : {len(training_ids)}")
    # from molecular to index in dataset
    mol_id_dict = smiles.iloc[training_ids].groupby("mol_id")["id"].apply(list).to_dict()
    # from index in dataset to molecular
    id_mol_dict = smiles.iloc[training_ids]["mol_id"].to_dict()
    # numbers of datapoints for each molecular
    lengths = {key: len(value) for key, value in mol_id_dict.items()}
    # filtered dataset stored in sucessful, current dataset_s is generated from freesolv, so the "id" in the dataset are the index
    # in freesolv dataset
    _, dataset_s, _ = sucessful
    # molecular index in dataset_s
    mol_list = [id_mol_dict.get(x, None) for x in onp.array(dataset_s["id"])]
    # datapoint index for each molecular
    index = [mol_id_dict.get(x,None) for x in mol_list]

    all_sucessful = []
    for i, id_list in enumerate(index):
        gas_mol = ["mol_0650", "mol_0667", "mol_0651", "mol_0334", "mol_0653", "mol_0680"]

        num = len(id_list)
        selc_sucessful = tree_util.tree_map(lambda x : x[i], sucessful)

        selc_sucessful = tree_util.tree_map(lambda x : jnp.tile(x[None,...], (num,) + (1,) * x.ndim), selc_sucessful)

        dataset_mol = tree_util.tree_map(lambda x : x[[i for i, idx in enumerate(dataset["id"]) if idx in id_list]], dataset)

        if dataset_mol["mol_id"][0] in gas_mol:
            print(f"skip training points on {dataset_mol['mol_id'][0]} because it is a gas molecule, the datapoint number is {num}")
            continue

        # don't need to change because there is no 148 task for the updated dataset
        if any(dataset_mol["task"] == 148):
            mask = dataset_mol["task"] == 148 
            dataset_mol["solv_species"][mask] = onp.where(dataset_mol["solv_species"][mask] != 0, 1, 0)
        
        trajectory, _, quanties = selc_sucessful

        dataset_mol.pop("mol_id")

        selc_sucessful = (trajectory, dataset_mol, quanties)

        all_sucessful.append(selc_sucessful)

    sucessful = reduce(lambda x, y: tree_util.tree_map(lambda a, b: jnp.concatenate([a, b]), x, y), all_sucessful)

    number = onp.sum([lengths.get(x, None) for x in mol_list])
    print(f"The number of successful trajectories after filter out the failed molecular : {number}")

    data = [
            (ts, ds, qt)
            for ts, ds, qt in [sucessful, failed]
        ]

    with open(out_dir / "initial_trajstates_og.pkl", "wb") as f:
        pickle.dump(data, f)

if __name__=="__main__":
    trajectory_broadcasting(ref_dirs, out_dir)
