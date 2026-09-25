import json
import os
import functools
import pickle
import sys
import csv

import argparse
import time
import warnings

from pathlib import Path

SFE_ROOT = Path(__file__).resolve().parents[1]
SFE_OUTPUT_ROOT = SFE_ROOT / "output"
REPOSITORY_ROOT = SFE_ROOT.parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

# device = "-1"
# os.chdir(SFE_ROOT)
# print("current dir:", os.getcwd())
# os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
# os.environ["JAX_PLATFORMS"] = "cpu"

import jax_sgmc.util
import tomli
import tomli_w
from fsspec.registry import default
from jax.experimental.custom_partitioning import custom_partitioning

if "--device" in sys.argv:
    os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[sys.argv.index("--device") + 1]

os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.95"

os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
os.environ["JAX_DEFAULT_MATMUL_PRECISION"] = "float32"

import jax
# jax.config.update("jax_debug_nans", True)

import numpy as onp

import jax
from jax import tree_util, lax, random
from chemtrain.deploy import exporter, graphs as export_graphs

import jax.numpy as jnp

from jax.sharding import PartitionSpec as P

from jax_md_mod import io, custom_quantity, custom_space, custom_energy, custom_partition
from jax_md import simulate, partition, space, util, energy, quantity as snapshot_quantity
from jax.experimental import mesh_utils

from jax_md_mod.model import layers, neural_networks, prior

import mdtraj

import optax

from collections import OrderedDict


import matplotlib.pyplot as plt

import haiku as hk
import chex
import copy
import contextlib

from chemtrain.data import preprocessing, graphs
from chemtrain.ensemble import sampling, reweighting
from chemtrain import quantity, trainers, util as chem_util
from chemtrain.trainers import ForceMatching, extensions
from chemtrain.quantity import observables

import e3nn_jax

import examples.SFE.train.train_utils as train_utils


def _resolve_existing_dir(path_like, roots, description):
    path = Path(path_like).expanduser()
    candidates = [path]
    if not path.is_absolute():
        candidates.extend(Path(root).expanduser() / path for root in roots)

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()

    checked = "\n  ".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(
        f"Could not find {description} '{path_like}'. Checked:\n  {checked}"
    )


def _create_evaluation_out_dir(run_dir, config):
    dataset_config = config["dataset"]
    name = (
        "evaluation_ff_"
        f"{dataset_config['start']:05d}_{dataset_config['end']:05d}"
    )
    out_dir = run_dir / "evaluations" / name
    out_dir.mkdir(exist_ok=False, parents=True)
    return out_dir


def _load_explicit_testset(data_root):
    """Load the cached explicit test set without workstation-only dependencies."""
    data_dir = Path(data_root).expanduser() / "explicit_testset"
    database_path = data_dir / "database.npz"
    smiles_path = data_dir / "smiles.csv"
    if not database_path.is_file() or not smiles_path.is_file():
        raise FileNotFoundError(
            "The explicit test set requires both "
            f"{database_path} and {smiles_path}."
        )

    dataset = dict(onp.load(database_path))
    box = 10 * (
        dataset["R"].max(axis=(1, 2)) - dataset["R"].min(axis=(1, 2))
    )
    dataset["box"] = (
        box[:, onp.newaxis, onp.newaxis]
        * onp.tile(onp.eye(3), (box.size, 1, 1))
    )

    info = {}
    with open(smiles_path, newline="") as handle:
        for row in csv.DictReader(handle, delimiter=";"):
            info[int(row["id"])] = {
                "key": row["solute_smiles"],
                "solv_id": row["solvent_id"],
                "TI": row["TI"],
            }
    return {"testing": dataset}, info



def get_default_config():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="-1")
    parser.add_argument(
        "--dir",
        type=str,
        default="solvent",
    )
    parser.add_argument("--data-dir", type=str, default="/ds/project/linying/Datasets")
    parser.add_argument("--output-root", type=str, default=str(SFE_OUTPUT_ROOT))
    parser.add_argument(
        "--seed",
        type=int,
        default=11,
        help="PRNG seed for model initialization and trajectory simulation.",
    )
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=228)
    args = parser.parse_args()

    print(f"Run on device {args.device}")
    print(f"Evaluation seed: {args.seed}")
    return OrderedDict(
        seed=args.seed,
        results=args.dir,
        data_dir=args.data_dir,
        output_root=args.output_root,
        simulator_settings=OrderedDict(
            gamma=50.,
            kT=quantity.kb * 298.15,
            dt=0.001, # We have (unfortunately) hydrogen atoms in the dataset
            total_time=250.0, # 250., # 25., # 250.,
            t_equilib=25.0, # 50., # 5., # 50.,
            print_every=0.5,
        ),
        dataset=OrderedDict(
            start=args.start,
            end=args.end,
            # choose_task=[2, 3, 95, 4, 5, 6, 63, 80, 97, 7, 86, 50, 8, 65, 9, 10, 11, 14, 15, 67, 16, 17, 103, 52, 53, 19, 
            #             61, 69, 88, 23, 24, 25, 28, 29, 30, 31, 71, 72, 107, 54, 33, 109, 34, 55, 56, 38, 41, 59, 74, 78, 
            #             42, 43, 44, 45, 58, 57, 83, 93, 66, 18, 12, 40, 20, 46, 49, 39],
            # choose_task=[98, 104, 112, 37],
            # max_samples=1,
        )
    )

def main():
    raw_config = get_default_config()
    key = random.PRNGKey(raw_config["seed"])

    # Load the model
    run_dir = _resolve_existing_dir(
        raw_config["results"],
        roots=[
            Path(raw_config["output_root"]),
        ],
        description="trained run directory",
    )
    with open(run_dir / "config.toml", "rb") as f:
        config = tomli.load(f)
    pretrain_dir = _resolve_existing_dir(
        config["pretrained"],
        roots=[
            run_dir.parent,
        ],
        description="pretrained run directory",
    )

    config.update(raw_config)

    if "choose_task" in config["dataset"]:
        choose_task = config["dataset"]["choose_task"]
    else:
        choose_task = None

    dataset, info = _load_explicit_testset(config["data_dir"])

    config["dataset"].pop("max_samples", None)
    dataset = dataset["testing"]
    if "choose_task" in config["dataset"]:
        indices = train_utils.task_filter(dataset, choose_task=choose_task)
        dataset = tree_util.tree_map(lambda x: x[jnp.array(indices)], dataset)
    if "max_samples" in config["dataset"]:
        dataset = tree_util.tree_map(lambda x: x[:config["dataset"]["max_samples"]], dataset)


    if "start" in config["dataset"] and "end" in config["dataset"]:
        if config["dataset"]["end"] > dataset["id"].size:
            config["dataset"]["end"] = dataset["id"].size
        dataset = tree_util.tree_map(lambda x: x[config["dataset"]["start"]:config["dataset"]["end"]], dataset)
        print(f"Subsetting dataset to size: {dataset['id'].size}")

    out_dir = _create_evaluation_out_dir(run_dir, config)
    print(f"Saving evaluation to: {out_dir}")

    print(f"Dataset size: {dataset['id'].size}")
    box = jnp.eye(3) * 50.0
    displacement_fn, shift_fn = space.periodic(jnp.diag(box))

    nbrs_init, (
    max_neighbors, max_edges, avg_num_neighbors) = graphs.allocate_neighborlist(
        dataset, displacement_fn, box, 0.5, mask_key="mask",
        format=partition.Sparse, fractional_coordinates=False,
        capacity_multiplier=2.0
    )

    # Since we deal with atomic numbers, we only provide positive species.
    energy_fn_template, _ = train_utils.define_model(
        config, {"training": dataset}, nbrs_init, max_edges, per_particle=False,
        avg_num_neighbors=avg_num_neighbors, positive_species=True,
        displacement_fn=displacement_fn
    )
    
    with open(pretrain_dir / "best_params_1.pkl", "rb") as f:
        vacuum_params = tree_util.tree_map(
            jnp.asarray, pickle.load(f)
        )

    vacuum_params = {
            key.replace('mace', 'mace_consol') if 'mace' in key else key: value
            for key, value in vacuum_params.items()
        }
    vacuum_params = {
            key.replace('linear_node_embedding_layer', 'linear_node_embedding_block') if 'linear_node_embedding_layer' in key else key: value
            for key, value in vacuum_params.items()
            }
    
    with open(run_dir / "full_init_params.pkl", "rb") as f:
        full_vacuum_params = tree_util.tree_map(
            jnp.asarray, pickle.load(f)
        )
    full_vacuum_params = train_utils.simple_recursive_merge(full_vacuum_params, vacuum_params)

    with open(run_dir / "final_params.pkl", "rb") as f:
        resolv_params = tree_util.tree_map(
            jnp.asarray, pickle.load(f)
        )
    
    # We learn the difference to the initial params
    resolv_params = tree_util.tree_map(
        jnp.add, resolv_params, full_vacuum_params
    )
    
    full_vacuum_params = tree_util.tree_map(lambda x: jnp.zeros_like(x), full_vacuum_params)
    vacuum_params = train_utils.simple_recursive_merge(full_vacuum_params, vacuum_params)
    
    simulator_template, timings = train_utils.init_simulator(
        config, shift_fn
    )

    gen_traj_fn = sampling.trajectory_generator_init(
        simulator_template, energy_fn_template, timings, vmap_batch=1,
        quantities={'energy': custom_quantity.energy_wrapper(energy_fn_template)}
    )

    init_simulator, _ = simulator_template(energy_fn_template(vacuum_params))

    mass_repartitioning = True
    mass_multiplier = 2.0

    @jax.vmap
    def evaluate_fn(split, sample):
        # Performa mass repartitioning to hydrogen atoms
        senders, receivers = sample["bonds"]

        init_mass = jnp.asarray(sample["mass"])
        init_species = jnp.asarray(sample["species"])
        init_solv_species = jnp.asarray(sample["solv_species"])

        # Edge must be valid, sender must be a heavy atom, receiver must be a light atom
        heavy_sender = (init_species[senders] > 1) & (senders < init_mass.size)
        light_receiver = (init_species[receivers] == 1) & (receivers < init_mass.size)
        send_mass = jnp.float_(heavy_sender & light_receiver)

        if mass_repartitioning:
            # Mass repartitioning (1 u from heavy to light atom)
            init_mass -= mass_multiplier * jax.ops.segment_sum(send_mass, senders, init_mass.size)
            init_mass += mass_multiplier * jax.ops.segment_sum(send_mass, receivers, init_mass.size)

        nbrs = nbrs_init.update(sample["R"], mask=sample["mask"])
        reference_state = sampling.SimulatorState(
            sim_state=init_simulator(
                split, sample["R"],
                neighbor=nbrs, mass=init_mass,
                species=init_species, mask=sample["mask"],),
            nbrs=nbrs,
        )

        @jax_sgmc.util.list_vmap
        def _inner(params):
            # Generate a reference trajectory for testing purposes
            ref_traj = gen_traj_fn(params, reference_state, species=init_species, mask=sample["mask"], id=sample["id"], solv_species=init_solv_species)
            return ref_traj

        bar_fn = reweighting.init_bar(
            energy_fn_template, kT=config["simulator_settings"]["kT"],
            energy_batch_size=1, iter_bisection=1000)

        vacuum_traj, resolv_traj = _inner(vacuum_params, resolv_params)

        free_energy_diff, _ = bar_fn(vacuum_traj, resolv_traj)

        return vacuum_traj, resolv_traj, free_energy_diff

    print(f"----------Start simulation----------")
    start = time.time()
    print(f"Dataset size: {dataset['id'].size}")
    vaccum, resolv, free_energy_diff = jax.jit(evaluate_fn)(random.split(key, dataset["id"].size), dataset)

    # Save computed free energy differences with mobley key
    results = {int(id): {
        "predicted": float(pred),
        "reference": float(ref),
        "mol_id": info[id]["key"],
        "task": int(task),
    } for id, pred, ref, task in zip(dataset["id"], free_energy_diff, dataset["dF"], dataset["task"])}

    with open(out_dir / "predictions.json", "w") as f:
        json.dump(results, f)

    # Save trajstates
    data = [
        (ts.trajectory, ts.aux, ts.dynamic_kwargs)
        for ts in [vaccum, resolv]
    ]
    with open(out_dir / "trajstates.pkl", "wb") as f:
        pickle.dump(data, f)

    end = time.time()
    print(f"----------Simulation finished after {(end - start) / 60.} minutes----------")

    print(f"Results saved: {results}")

    # Save the setup including model properties and selected subset of the
    # resolv database
    with open(out_dir / "resolv_evaluation.toml", "wb") as f:
        tomli_w.dump(config, f)


if __name__ == "__main__":
    main()
