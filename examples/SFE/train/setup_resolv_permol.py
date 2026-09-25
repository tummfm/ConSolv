import os
import functools
import pickle
import sys

import argparse
import time
import warnings

from pathlib import Path

SFE_ROOT = Path(__file__).resolve().parents[1]
SFE_OUTPUT_ROOT = SFE_ROOT / "output"
REPOSITORY_ROOT = SFE_ROOT.parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

import tomli
import tomli_w
from fsspec.registry import default
from jax.experimental.custom_partitioning import custom_partitioning


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="-1")
    parser.add_argument("--batch_start", type=int, default=0, help="Start batch index")
    parser.add_argument("--batch_end", type=int, default=0, help="End batch index")
    parser.add_argument("--batch_size", type=int, default=450)
    parser.add_argument("--sample_start", type=int, default=0, help="Start molecule index")
    parser.add_argument("--sample_end", type=int, default=-1, help="End molecule index, exclusive")
    parser.add_argument("--dir", default="vacuum")
    parser.add_argument("--data_root", default=os.environ.get("DATA_ROOT", "/ds/project/linying/Datasets"))
    return parser.parse_args()


ARGS = parse_args()

if ARGS.device != "-1":
    os.environ["CUDA_VISIBLE_DEVICES"] = ARGS.device


os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.95"

import jax
# jax.config.update("jax_debug_nans", True)

import numpy as onp
import pandas as pd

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
from chemtrain.ensemble import sampling
from chemtrain import quantity, trainers, util as chem_util
from chemtrain.trainers import ForceMatching, extensions
from chemtrain.quantity import observables

import e3nn_jax

from chemutils.datasets import combined_freesolv_solvatum

import examples.SFE.train.train_utils as train_utils



def get_default_config():
    print(f"Run on device {ARGS.device}")
    print(
        f"Run batch indices {ARGS.batch_start}..{ARGS.batch_end} "
        f"with batch_size={ARGS.batch_size}"
    )
    print(f"Run sample indices {ARGS.sample_start}..{ARGS.sample_end}")
    return OrderedDict(
        seed=11,
        pretrained=ARGS.dir, # Load the model from the folder
        simulator_settings=OrderedDict(
            gamma=50.,
            kT=quantity.kb * 298.15,
            dt=0.001, # We have (unfortunately) hydrogen atoms in the dataset
            total_time=250.0, # 250., # 25., # 250.,
            t_equilib=25.0, # 50. *, # 5., # 50.,
            print_every=0.5, # 5.
        ),
        dataset=OrderedDict(
            # choose_task=[12, 25],
            # max_samples=100,
            batch_size=ARGS.batch_size,
            batch_start=ARGS.batch_start,
            batch_end=ARGS.batch_end
        )
    )

def batch_dataset(dataset, batch_size):
    num_samples = dataset["R"].shape[0]
    for i in range(0, num_samples, batch_size):
        yield tree_util.tree_map(lambda x: x[i:i + batch_size], dataset)

def single_molecule_dataset(dataset):
    smiles = pd.read_csv(Path(ARGS.data_root) / "conditional_solvent" / "smiles.csv", sep=";")
    training_ids = dataset["id"]
    mol_id_dict = smiles.iloc[training_ids].groupby("mol_id")["id"].apply(list).to_dict()
    sampled_ids = {mol_id: ids[0] for mol_id, ids in mol_id_dict.items()}

    dataset = tree_util.tree_map(lambda x: x[[i for i, idx in enumerate(dataset["id"]) if idx in list(sampled_ids.values())]], dataset)
    print(f"Dataset size after sampling: {len(dataset['id'])}")
    return dataset

def _get_partition_molecule_dataset(dataset):
    smiles = pd.read_csv(Path(ARGS.data_root) / "conditional_solvent" / "smiles.csv", sep=";")
    training_ids = dataset["id"]
    mol_id_dict = smiles.iloc[training_ids].groupby("mol_id")["id"].apply(list).to_dict()
    mol_id = ['mol_0009', 'mol_0015', 'mol_0017', 'mol_0041', 'mol_0049', 'mol_0057', 'mol_0059', 'mol_0061', 'mol_0068', 'mol_0069', 'mol_0087', 'mol_0088', 'mol_0099', 'mol_0110', 'mol_0124', 'mol_0140', 'mol_0155', 'mol_0159', 'mol_0177', 'mol_0214', 'mol_0215', 'mol_0245', 'mol_0254', 'mol_0260', 'mol_0263', 'mol_0266', 'mol_0272', 'mol_0291', 'mol_0297', 'mol_0302', 'mol_0316', 'mol_0324', 'mol_0341', 'mol_0359', 'mol_0360', 'mol_0378', 'mol_0381', 'mol_0383', 'mol_0386', 'mol_0395', 'mol_0402', 'mol_0413', 'mol_0420', 'mol_0434', 'mol_0439', 'mol_0452', 'mol_0468', 'mol_0473', 'mol_0474', 'mol_0481', 'mol_0485', 'mol_0490', 'mol_0494', 'mol_0497', 'mol_0511', 'mol_0514', 'mol_0531', 'mol_0540', 'mol_0545', 'mol_0546', 'mol_0556', 'mol_0597', 'mol_0602', 'mol_0609', 'mol_0635', 'mol_0641', 'mol_0643', 'mol_0644', 'mol_0645', 'mol_0646', 'mol_0647', 'mol_0648', 'mol_0649', 'mol_0678', 'mol_0679', 'mol_0683', 'mol_0690', 'mol_0696', 'mol_0701', 'mol_0708', 'mol_0722', 'mol_0730', 'mol_0732', 'mol_0751', 'mol_0752', 'mol_0757', 'mol_0781', 'mol_0785', 'mol_0789', 'mol_0794', 'mol_0808', 'mol_0825', 'mol_0831', 'mol_0842', 'mol_0859', 'mol_0863', 'mol_0866', 'mol_0867', 'mol_0870', 'mol_0874', 'mol_0875', 'mol_0876', 'mol_0880', 'mol_0883', 'mol_0884', 'mol_0888', 'mol_0893', 'mol_0894', 'mol_0909', 'mol_0911', 'mol_0913', 'mol_0928', 'mol_0932', 'mol_0933', 'mol_0938', 'mol_0946', 'mol_0949']
    mol_id_dict = {key: mol_id_dict[key] for key in mol_id if key in mol_id_dict}

    sampled_ids = {mol_id: ids[0] for mol_id, ids in mol_id_dict.items()}

    dataset = tree_util.tree_map(lambda x: x[[i for i, idx in enumerate(dataset["id"]) if idx in list(sampled_ids.values())]], dataset)
    print(f"Dataset size after sampling: {len(dataset['id'])}")
    return dataset

def main():
    config = get_default_config()
    key = random.PRNGKey(config["seed"])

    # Load the model
    pretrain_dir = SFE_OUTPUT_ROOT / config["pretrained"]
    with open(pretrain_dir / "config.toml", "rb") as f:
        config["model"] = tomli.load(f)["model"]

    out_dir = train_utils.create_out_dir(config, tag="ReSolv_permol")

    if "choose_task" in config["dataset"]:
        choose_task = config["dataset"]["choose_task"]
    else:
        choose_task = None

    dataset, info = combined_freesolv_solvatum.download_combined(
        ARGS.data_root,
        fractional=False,
        split=None,
        choose_task = choose_task
    )
    dataset = dataset["training"]

    dataset = single_molecule_dataset(dataset)
    # dataset = _get_partition_molecule_dataset(dataset)
    if ARGS.sample_start != 0 or ARGS.sample_end != -1:
        sample_end = None if ARGS.sample_end == -1 else ARGS.sample_end
        dataset = tree_util.tree_map(lambda x: x[ARGS.sample_start:sample_end], dataset)
        print(f"Dataset size after sample slicing: {len(dataset['id'])}")

    if "max_samples" in config["dataset"]:
        dataset = tree_util.tree_map(lambda x: x[:config["dataset"]["max_samples"]], dataset)

    dataset.pop("solv_species")
    dataset.pop("mol_id")

    # TODO: Maybe remove the box argument and use a sufficiently large box for all samples

    # Select the largest box and ignore the box in the following
    # box = dataset.pop("box")
    # box = jnp.eye(3) * jnp.max(box)
    box = jnp.eye(3) * 50.0

    # _displacement_fn, shift_fn = space.periodic_general(box, fractional_coordinates=False)
    _displacement_fn, shift_fn = space.periodic(onp.diag(box))
    dataset["R"] = jax.vmap(shift_fn, in_axes=(0, None))(dataset["R"], 0.5 * jnp.diag(box))

    def displacement_fn(Ra, Rb, **kwargs):
        print(f"[Displacement] Called with keyword arguments {list(kwargs.keys())}")
        return _displacement_fn(Ra, Rb, **kwargs)


    nbrs_init, (max_neighbors, max_edges, avg_num_neighbors) = graphs.allocate_neighborlist(
        dataset, displacement_fn, box, 0.5, mask_key="mask",
        format=partition.Sparse, fractional_coordinates=False, capacity_multiplier=2.0
    )
    print(f"Average number of neighbors: {avg_num_neighbors}, max neighbors: {max_neighbors}, max edges: {max_edges}")
    # Since we deal with atomic numbers, we only provide positive species.
    energy_fn_template, _ = train_utils.define_model(
        config, {"training": dataset}, nbrs_init, max_edges, per_particle=False,
        avg_num_neighbors=avg_num_neighbors, positive_species=True,
        displacement_fn=displacement_fn
    )


    with open(pretrain_dir / "best_params_1.pkl", "rb") as f:
        init_params = tree_util.tree_map(
            jnp.asarray, pickle.load(f)
        )

    @jax.jit
    @jax.vmap
    def predict_energy_force(sample):
        nbrs = nbrs_init.update(sample["R"], mask=sample["mask"])
        energy_and_force_fn = jax.value_and_grad(energy_fn_template(init_params))
        return energy_and_force_fn(sample["R"], nbrs, mask=sample["mask"], species=sample["species"])

    # Initialize simulator for the resolv method
    key, split = random.split(key)
    _simulator_template, timings = train_utils.init_simulator(config, shift_fn)

    def simulator_template(*args, **kwargs):
        init_fn, _apply_fn = _simulator_template(*args, **kwargs)

        def apply_fn(state, *args, **kwargs):
            # jax.debug.print("State of sample {} has mass {}", kwargs["id"], state.mass)
            return _apply_fn(state, *args, **kwargs)

        return init_fn, apply_fn

    print(f"----------Start simulation----------")
    start = time.time()

    if "batch_size" in config["dataset"]:
        batch_size = config["dataset"]["batch_size"]
        batch_start = config["dataset"]["batch_start"]
        batch_end = config["dataset"]["batch_end"]
        for i, batch in enumerate(batch_dataset(dataset, batch_size)):
            if i < batch_start or i > batch_end:
                continue

            init_energy, init_force = predict_energy_force(tree_util.tree_map(lambda x: x, batch))
            print(f"Initial forces on dataset: {init_force}")
            print(f"Initial energies on dataset: {init_energy}")

            print(f"----------Start simulation for batch {i}----------")
            sucessful, failed = train_utils.init_reference_state(
                key, simulator_template, timings, nbrs_init, batch, energy_fn_template, init_params,
                mass_repartitioning=True
            )

            data = [
                ((ts.trajectory, ts.aux, ts.dynamic_kwargs), ds, qt)
                for ts, ds, qt in [sucessful, failed]
            ]

            with open(out_dir / f"initial_trajstates_{i}.pkl", "wb") as f:
                pickle.dump(data, f)
            print(f"----------Simulation for batch {i} finished----------")
    else:
        init_energy, init_force = predict_energy_force(dataset)
        print(f"Initial forces on dataset: {init_force}")
        print(f"Initial energies on dataset: {init_energy}")

        sucessful, failed = train_utils.init_reference_state(
                key, simulator_template, timings, nbrs_init, dataset, energy_fn_template, init_params,
                mass_repartitioning=True
            )

        # Save id and key of non-broken molecules
        data = [
            ((ts.trajectory, ts.aux, ts.dynamic_kwargs), ds, qt)
            for ts, ds, qt in [sucessful, failed]
        ]
        with open(out_dir / f"initial_trajstates_permol.pkl", "wb") as f:
            pickle.dump(data, f)

    end = time.time()

    # change the solvent back to the original solvent
    # sucessful = train_utils.change_solv_species(dataset, solv_species_cache, sucessful)
    # Save id and key of non-broken molecules
    selected = {str(sel): str(info[sel]["key"]) for sel in dataset["id"]}
    print(f"----------Simulation finished after {(end - start) / 60.} minutes----------")

    # Save the setup including model properties and selected subset of the
    # resolv database
    config["dataset"]["selected"] = selected
    with open(out_dir / "resolv_setup.toml", "wb") as f:
        tomli_w.dump(config, f)


if __name__ == "__main__":
    main()
