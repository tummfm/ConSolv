import os
import functools
import sys

import argparse

from pathlib import Path

DEFAULT_DATASET_DIR = Path("/ds/project/linying/Datasets")
SFE_ROOT = Path(__file__).resolve().parents[1]
SFE_OUTPUT_ROOT = SFE_ROOT / "output"
REPOSITORY_ROOT = SFE_ROOT.parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "devices",
        nargs="+",
        help=(
            "GPU device IDs. Multiple GPUs can be given either as a "
            "comma-separated value (for example, 0,1,2,3) or as separate "
            "arguments (for example, 0 1 2 3)."
        ),
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help=f"Dataset root directory (default: {DEFAULT_DATASET_DIR}).",
    )
    parser.add_argument("--second_stage_training", action="store_true", default=False)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=250)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()

    devices = [
        device.strip()
        for value in args.devices
        for device in value.split(",")
        if device.strip()
    ]
    if not devices:
        parser.error("at least one GPU device ID is required")

    args.devices = devices
    return args


# CUDA visibility must be configured before importing JAX.
ARGS = parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(ARGS.devices)
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.95"

os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
os.environ["JAX_DEFAULT_MATMUL_PRECISION"] = "float32"

import tomli_w

import jax
from jax.experimental.custom_partitioning import custom_partitioning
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
from chemtrain.ensemble import sampling
from chemtrain import quantity, trainers, util as chem_util
from chemtrain.trainers import ForceMatching, extensions
from chemtrain.quantity import property_prediction
from chemtrain.learn import max_likelihood

import e3nn_jax

from chemutils.datasets import spice, spice_mace_off

import examples.SFE.train.train_utils as train_utils



def get_default_config(args):
    return OrderedDict(
        seed=args.seed,
        output_root=str(SFE_OUTPUT_ROOT),
        model=OrderedDict(
            r_cutoff=0.5, # 0.6 (mace-off24M)
            edge_multiplier=1.15,

            type="MACE",
            model_kwargs=OrderedDict(
                hidden_irreps="64x0e + 32x1o",
                embed_dim=64, # 128 (mace-off24M)
                max_ell=2, # 3 (mace-off24M)
                num_interactions=2, # 2 (mace-off24M)
                correlation=3, # 3 (mace-off24M)
            ),

            # type="Allegro",
            # model_kwargs=OrderedDict(
            #     # hidden_irreps="32x0e + 16x1e + 16x1o + 8x2e + 8x2o + 4x3e + 4x3o",
            #     hidden_irreps="32x0e + 16x1e + 16x1o + 8x2e + 8x2o + 4x3e + 4x3o",
            #     embed_dim=128,
            #     max_ell=3,
            #     num_layers=2,
            # ),
        ),
        optimizer=OrderedDict(
            init_lr=1e-2, # 1e-2 (mace-off24M)
            lr_decay=1.0, # to 2.5e-4 (mace-off24M)
            epochs=args.epochs,
            batch=args.batch,
            cache=50,
            power=2,
            weight_decay=1e-4,
            type="ADAM", # adam with amsgrad
            optimizer_kwargs=dict(
                b1=0.9,
                b2=0.99,
                eps=1e-8
            )
        ),
        dataset=OrderedDict(
            root=str(args.dataset_dir.expanduser()),
            source="spice_mace_off",  # "spice" or "spice_mace_off"
            subsets=[
                "SPICE PubChem Set",  # Regex matching the subset names
                "Amino Acid Ligand",
                "SPICE Dipeptides",
                "DES370K"
            ],
            # max_samples=10000 # Use all samples if commented out
        ),
        gammas=OrderedDict(
            U=4e-4, # 4e-4 (mace-off24M), 1 for second stage
            F=1e-2, 
        ),
        second_stage_training=args.second_stage_training,
    )

def main():

    config = get_default_config(ARGS)
    dataset_dir = Path(config["dataset"]["root"])
    mace_off_download_root = (
        dataset_dir.parent
        if dataset_dir.name == "SPICE_mace_off_all"
        else dataset_dir
    )
    num_devices = jax.local_device_count()
    requested_batch = config["optimizer"]["batch"]
    batch_per_device = requested_batch // num_devices
    if batch_per_device < 1:
        raise ValueError(
            f"Batch size {requested_batch} must be at least the "
            f"number of JAX devices ({num_devices})."
        )

    effective_batch = batch_per_device * num_devices
    config["optimizer"]["batch"] = effective_batch
    print(f"Requested CUDA devices: {','.join(ARGS.devices)}")
    print(f"JAX devices: {jax.devices()}")
    print(f"Dataset directory: {config['dataset']['root']}")
    if mace_off_download_root != dataset_dir:
        print(f"MACE-OFF downloader root: {mace_off_download_root}")
    if effective_batch != requested_batch:
        print(
            f"Batch size {requested_batch} is not divisible by "
            f"{num_devices} devices; using effective batch size "
            f"{effective_batch} ({batch_per_device} per device)."
        )

    out_dir = train_utils.create_out_dir(config, tag="neutral", log_mlflow=False)
    # print(f'Creating model: {out_dir}')

    try:
        if config["dataset"]["source"] == "spice_mace_off":
            dataset, info = spice_mace_off.download_spice(
                root=mace_off_download_root,
                scale_U=96.485, 
                scale_R=0.1, 
                max_samples=config["dataset"].get("max_samples"),
                fractional=False)
            dataset = spice_mace_off.process_dataset(dataset)
        else:
            dataset, info = spice.download_spice(
                config["dataset"]["root"],
                subsets=config["dataset"].get("subsets"),
                max_samples=config["dataset"].get("max_samples"),
                fractional=False
            )
            dataset = spice.process_dataset(dataset)
    except:
        dataset, info = spice.download_spice(
            config["dataset"]["root"],
            subsets=config["dataset"].get("subsets"),
            max_samples=config["dataset"].get("max_samples"),
            fractional=False
        )
        dataset = spice.process_dataset(dataset)

    # Update the loaded subset information
    config["dataset"]["subsets"] = list(info["subsets"].values())
    print(f"Dataset information: {info}")

    # for split in dataset.keys():
    #     # Test the sign of the forces
    #     dataset[split]["F"] *= -1.0

    # We dont need a box since we are using nonperiodic space
    for key in dataset.keys():
        dataset[key].pop("box", None)

    displacement_fn, _ = custom_space.nonperiodic_general(fractional_coordinates=False)
    nbrs_init, (max_neighbors, max_edges, avg_num_neighbors) = graphs.allocate_neighborlist(
        dataset["training"], displacement_fn, 0.0, config["model"]["r_cutoff"], mask_key="mask",
        format=partition.Sparse,
    )

    print(f"Neighbors: {nbrs_init}")
    print(f"Max neighbors: {max_neighbors}, max edges: {max_edges}, avg neighbors: {avg_num_neighbors}")

    # Since we deal with atomic numbers, we only provide positive species.
    energy_fn_template, init_params = train_utils.define_model(
        config, dataset, nbrs_init, max_edges, per_particle=False,
        avg_num_neighbors=avg_num_neighbors, positive_species=True,
        displacement_fn=displacement_fn
    )

    optimizer = train_utils.init_optimizer(config, dataset)

    trainer_fm = trainers.ForceMatching(
        init_params, optimizer, energy_fn_template, nbrs_init,
        batch_per_device=batch_per_device,
        batch_cache=config["optimizer"]["cache"],
        gammas=config["gammas"],
        weights_keys={
            "U": "U_weight",
            "F": "F_weight",
        },
        error_fns=max_likelihood.mse_loss,
        log_file = out_dir / "training.log"
    )

    # extensions.log_batch_progress(trainer_fm, frequency=100)

    trainer_fm.set_dataset(
        dataset['training'], stage='training')
    trainer_fm.set_dataset(
        dataset['validation'], stage='validation', include_all=True)
    trainer_fm.set_dataset(
        dataset['testing'], stage='testing', include_all=True)

    # Train and save the results to a new folder
    trainer_fm.train(config["optimizer"]["epochs"])

    train_utils.save_training_results(config, out_dir, trainer_fm)

    train_utils.plot_convergence(trainer_fm, out_dir)

    # validation
    print("Validation set:")

    predictions_val = trainer_fm.predict(
        dataset["validation"], trainer_fm.best_params, batch_size=config["optimizer"]["batch"],
    )

    train_utils.save_predictions(out_dir, f"preds_validation", predictions_val)
    train_utils.plot_predictions(
        predictions_val, dataset["validation"], info["subsets"], out_dir,
        f"preds_validation")

    # testing
    print("Test set:")
    predictions_test = trainer_fm.predict(dataset["testing"], trainer_fm.best_params,
                                          batch_size=config["optimizer"]["batch"],
                                          )
    train_utils.plot_predictions(predictions_test, dataset["testing"],
                                 info["subsets"], out_dir, f"preds_testing")
    train_utils.save_predictions(out_dir, f"preds_testing", predictions_test)

    # Optional
    if config["second_stage_training"] is False:
        return
    
    # Change to second stage training
    config["gammas"]["U"] = 1.0  # Increase the weight of energy term
    print("Starting second stage training with gammas:", config["gammas"])
    config["optimizer"]["epochs"] = 50
    config["optimizer"]["init_lr"] = 2.5e-4
    optimizer = train_utils.init_optimizer(config, dataset)
    trainer_fm2 = trainers.ForceMatching(
        trainer_fm.best_params, optimizer, energy_fn_template, nbrs_init,
        batch_per_device=batch_per_device,
        batch_cache=config["optimizer"]["cache"],
        gammas=config["gammas"],
        weights_keys={
            "U": "U_weight",
            "F": "F_weight",
        },
        error_fns=max_likelihood.mse_loss,
        log_file = out_dir / "training2.log"
    )

    trainer_fm2.set_dataset(
        dataset['training'], stage='training')
    trainer_fm2.set_dataset(
        dataset['validation'], stage='validation', include_all=True)
    trainer_fm2.set_dataset(
        dataset['testing'], stage='testing', include_all=True)

    # Train and save the results to a new folder
    trainer_fm2.train(config["optimizer"]["epochs"])
    train_utils.save_training_results(config, out_dir, trainer_fm2)

    train_utils.plot_convergence(trainer_fm2, out_dir)

    # validation
    print("Validation set:")

    predictions_val = trainer_fm2.predict(
        dataset["validation"], trainer_fm2.best_params, batch_size=config["optimizer"]["batch"],
    )

    train_utils.save_predictions(out_dir, f"preds_validation2", predictions_val)
    train_utils.plot_predictions(
        predictions_val, dataset["validation"], info["subsets"], out_dir,
        f"preds_validation2")

    # testing
    print("Test set:")
    predictions_test = trainer_fm2.predict(dataset["testing"], trainer_fm2.best_params,
                                          batch_size=config["optimizer"]["batch"],
                                          )
    train_utils.plot_predictions(predictions_test, dataset["testing"],
                                 info["subsets"], out_dir, f"preds_testing2")
    train_utils.save_predictions(out_dir, f"preds_testing2", predictions_test)

    # Directly export the model for later use in LAMMPS

    export_template, _ = train_utils.define_model(
        config, dataset, nbrs_init, max_edges, per_particle=True,
        avg_num_neighbors=avg_num_neighbors, positive_species=False,
        displacement_fn=displacement_fn
    )

    num_mpl_lookup = {
        "NequIP": 4,
        "MACE": 2,
        "Allegro": 0
    }

    class Model(exporter.Exporter):

        graph_type = export_graphs.SimpleSparseNeighborList

        num_mpl: int = num_mpl_lookup[config["model"]["type"]]

        r_cutoff = 5.0 # Cutoff in angstrom

        def __init__(self, export_template, params, *args, **kwargs):
            self.model = export_template(params)

            super().__init__(*args, **kwargs)

        def energy_fn(self, position, species, graph):
            neighbor = graph.to_neighborlist()
            # We trained the model with units nm and kJ/mol, so we need some scaling
            position /= 10.0
            energies = self.model(position, neighbor, species=species)
            energies /= 4.184

            return energies

    trained_model = Model(export_template, trainer_fm.best_params)
    trained_model.export()

    trained_model.save(out_dir / "model.ptb")


if __name__ == "__main__":
    main()
