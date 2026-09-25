import os
import functools
import pickle
import sys
import re

import argparse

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

device = '-1'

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
try:
    from chemtrain.deploy import exporter, graphs as export_graphs
except ModuleNotFoundError:
    exporter = None
    export_graphs = None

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
from chemtrain.learn import max_likelihood

import e3nn_jax

from chemutils.datasets import combined_freesolv_solvatum

import examples.SFE.train.train_utils as train_utils



def get_default_config():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default=device)
    parser.add_argument("--dir", type=str, default="SPICE_ReSolv_permol_MACE_2026_7_26_20_28_combined")
    parser.add_argument("--data-dir", type=str, default="/ds/project/linying/Datasets")
    parser.add_argument("--restore-checkpoint", type=str, default="")
    parser.add_argument("--output-root", type=str, default=str(SFE_OUTPUT_ROOT))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--num-datapoints", type=int, default=0)
    parser.add_argument("--checkpoint-freq", type=int, default=5)
    parser.add_argument("--skip-export", action="store_true")
    parser.add_argument("--sol-type", type=str, default="descriptor")
    args = parser.parse_args()

    print(f"Run on device {args.device}")
    return OrderedDict(
        seed=42,
        reweight_ratio=0.9,
        max_statepoints=5,
        setup=args.dir,
        data_dir=args.data_dir,
        sol_type=args.sol_type,
        restore_checkpoint=args.restore_checkpoint,
        output_root=args.output_root,
        num_datapoints=args.num_datapoints,
        checkpoint_freq=args.checkpoint_freq,
        skip_export=args.skip_export,
        balance_gamma=False,
        optimizer=OrderedDict(
            init_lr=5e-5,
            lr_decay=0.01,
            epochs=args.epochs,
            batch=5,
            cache=25,
            power=1,
            weight_decay=1e-5,
            type="ADAM",
            optimizer_kwargs=OrderedDict(
                b1=0.9,
                b2=0.99,
                eps=1e-8
            )
        ),
    )

def main():
    config = get_default_config()
    key = random.PRNGKey(config["seed"])

    # Load the model
    try:
        ref_dir = Path("/mnt/drives/sdb/linying/spice/output") / config["setup"]
        with open(ref_dir / "resolv_setup.toml", "rb") as f:
            setup_config = tomli.load(f)
    except:
        ref_dir = Path("output") / config["setup"]
        with open(ref_dir / "resolv_setup.toml", "rb") as f:
            setup_config = tomli.load(f) 
    
    # addition to MACE model
    setup_config.pop("seed", None)
    config.update(setup_config)
    config["pretrained"] = "vacuum"

    config["model"]["type"] =  "MACE_CONSOL"
    config["model"]["model_kwargs"]["solvent_interaction"] = "input"
    config["model"]["model_kwargs"]['embed_solvent_dim'] = 15
    config["model"]["model_kwargs"]["nonlinear_solembed"] = True
    config["model"]["model_kwargs"]["solv_tp"] = True
    config["model"]["model_kwargs"]["block_name"] = config["sol_type"]

    # addition to the dataset
    # config["dataset"].pop("max_samples")
    # config["dataset"]["max_samples"] = 1
    # config["dataset"]["choose_task"] = [31, 11, 104, 34]
    config["dataset"]["choose_id"] = True
    config["dataset"]["choose_task"] = [2, 3, 95, 4, 5, 6, 63, 80, 97, 7, 86, 50, 8, 65, 9, 10, 11, 14, 15, 67, 16, 17, 103, 52, 53, 19, 
                                        61, 69, 88, 23, 24, 25, 28, 29, 30, 31, 71, 72, 107, 54, 33, 109, 34, 55, 56, 38, 41, 59, 74, 78, 
                                        42, 43, 44, 45, 58, 57, 83, 93, 66, 18, 12, 40, 20, 46, 49, 39]
    # config["dataset"]["filter_task"] = 20

    if config.get("restore_checkpoint"):
        restore_checkpoint = Path(config["restore_checkpoint"])
        if restore_checkpoint.parent.name != "checkpoints":
            raise ValueError(
                "Expected --restore-checkpoint to point to "
                "'<run_dir>/checkpoints/epochXXXXX.pkl'."
            )
        out_dir = restore_checkpoint.parent.parent
        out_dir.mkdir(exist_ok=True, parents=True)
        print(f"Saving resumed training to original run folder: {out_dir}")
    else:
        out_dir = train_utils.create_out_dir(config, tag="RESOLV_Run_add_tstest")

    pretrain_dir = SFE_OUTPUT_ROOT / config["pretrained"]

    # using the dataset without gas molecules
    successful, _ = onp.load(ref_dir / "initial_trajstates_og.pkl", allow_pickle=True)
    (flattened_trajs, dataset, quants) = tree_util.tree_map(jnp.asarray, successful)

    if "max_samples" in config["dataset"]:
        dataset = tree_util.tree_map(
            lambda x: x[:config["dataset"]["max_samples"]], dataset)
        flattened_trajs = tree_util.tree_map(
            lambda x: x[:config["dataset"]["max_samples"]], flattened_trajs)
    
    # we setup all the solutes in the dataset, we need to filter out those in the training set
    if "choose_id" in config["dataset"] and config["dataset"]["choose_id"]:
        dataset_filter_training, _ = combined_freesolv_solvatum.download_combined(
                                        config["data_dir"],
                                        fractional=False,
                                        split="stratified",
                                    )
        training_ids = set(dataset_filter_training["training"]["id"])
        print(f"The total training number is : {len(training_ids)}")
        indices = [i for i, sample_id in enumerate(onp.array(dataset["id"])) if sample_id in training_ids]
        dataset = tree_util.tree_map(lambda x: x[jnp.array(indices)], dataset)
        flattened_trajs = tree_util.tree_map(
            lambda x: x[jnp.array(indices)], flattened_trajs)
    
    if "choose_task" in config["dataset"]:
        indices = train_utils.task_filter(dataset, choose_task=config["dataset"]["choose_task"])
        dataset = tree_util.tree_map(lambda x: x[jnp.array(indices)], dataset)
        flattened_trajs = tree_util.tree_map(
            lambda x: x[jnp.array(indices)], flattened_trajs)
    
    if "filter_task" in config["dataset"]:
        indices = train_utils.task_filter1(dataset, config["dataset"]["filter_task"])
        dataset = tree_util.tree_map(lambda x: x[jnp.array(indices)], dataset)
        flattened_trajs = tree_util.tree_map(
            lambda x: x[jnp.array(indices)], flattened_trajs)

    if config.get("num_datapoints", 0) > 0:
        num_datapoints = config["num_datapoints"]
        dataset = tree_util.tree_map(lambda x: x[:num_datapoints], dataset)
        flattened_trajs = tree_util.tree_map(lambda x: x[:num_datapoints], flattened_trajs)

    print(f"Number of samples: {dataset['R'].shape[0]}")
    print(f"Preserved tasks: {jnp.sort(jnp.unique(dataset['task']))}")

    #### finish loading the dataset

    box = jnp.eye(3) * 50.0
    displacement_fn, shift_fn = space.periodic(jnp.diag(box))

    nbrs_init, (max_neighbors, max_edges, avg_num_neighbors) = graphs.allocate_neighborlist(
        dataset, displacement_fn, box, 0.5, mask_key="mask",
        format=partition.Sparse, fractional_coordinates=False, capacity_multiplier=2.0
    )

    print(f"Average number of neighbors: {avg_num_neighbors}, max neighbors: {max_neighbors}, max edges: {max_edges}")
    # Since we deal with atomic numbers, we only provide positive species.
    model_kwargs = {
        "nbrs_init": nbrs_init,
        "max_edges": max_edges,
        "per_particle": False,
        "avg_num_neighbors": avg_num_neighbors,
        "positive_species": True,
        "displacement_fn": displacement_fn,
    }
    full_init_params_path = out_dir / "full_init_params.pkl"
    if config.get("restore_checkpoint"):
        # Build only the energy function and reuse the initialization from the
        # original run. Passing no dataset prevents define_model from
        # regenerating parameters.
        energy_fn_template = train_utils.define_model(config, **model_kwargs)
        with open(full_init_params_path, "rb") as f:
            full_init_params = tree_util.tree_map(
                jnp.asarray, pickle.load(f)
            )
        print(f"Loaded saved full_init_params from: {full_init_params_path}")
    else:
        energy_fn_template, full_init_params = train_utils.define_model(
            config, {"training": dataset}, **model_kwargs
        )

        # Save full_init_params for check_params and future checkpoint resumes.
        with open(full_init_params_path, "wb") as f:
            pickle.dump(full_init_params, f)

    with open(pretrain_dir / "best_params_1.pkl", "rb") as f:
        init_params = tree_util.tree_map(
            jnp.asarray, pickle.load(f)
        )
        
    init_params = {
            key.replace('mace', 'mace_consol') if 'mace' in key else key: value
            for key, value in init_params.items()
        }
    
    if config["model"]["model_kwargs"]["solvent_interaction"] != "output":
        init_params = {
                key.replace('linear_node_embedding_layer', 'linear_node_embedding_block') if 'linear_node_embedding_layer' in key else key: value
                for key, value in init_params.items()
                }
    
    # add params to the model 
    fn_init_params = train_utils.simple_recursive_merge(full_init_params, init_params)

    # generate initial parameters for initial trajectory state
    full_init_params = tree_util.tree_map(lambda x: jnp.zeros_like(x), full_init_params)
    traj_init_params = train_utils.simple_recursive_merge(full_init_params, init_params)
    traj_init_params = tree_util.tree_map(jnp.subtract, traj_init_params, fn_init_params)

    print("The model has been updated with the new params")

    # We learn the difference to the initial model
    energy_fn_template, absolute_params, fn_init_params = train_utils.difference_learning(
        energy_fn_template, fn_init_params
    )

    # Initialize simulator for the resolv method
    key, split = random.split(key)
    
    simulator_template, timings = train_utils.init_simulator(
        config, shift_fn
    )

    optimizer = train_utils.init_optimizer(config, {"training": dataset})


    state_kwargs = {
        "mask": dataset["mask"], "kT": jnp.full_like(dataset["id"], config["simulator_settings"]["kT"], dtype=float),
        "species": dataset["species"], "id": dataset["id"], "solv_species": dataset["solv_species"]
    }

    @jax.vmap
    def init_trajstates(key, flattened_traj, sample):
        trajectory, aux, dyn_kwargs = flattened_traj

        sim_state = tree_util.tree_map(lambda x: x[-1], trajectory)
        nbrs = nbrs_init.update(sim_state.position, mask=sample["mask"])
        reference_state = sampling.SimulatorState(sim_state=sim_state, nbrs=nbrs)

        static_kwargs = {
            key: value[0, ...] for key, value in dyn_kwargs.items()
        }
        static_kwargs["id"] = sample["id"]
        static_kwargs["species"] = sample["species"]
        static_kwargs["mask"] = sample["mask"]
        static_kwargs["solv_species"] = sample["solv_species"]
        static_kwargs["kT"] = config["simulator_settings"]["kT"]

        key, split = random.split(key)
        init_trajstate = sampling.TrajectoryState(
            sim_state=reference_state,
            trajectory=trajectory,
            overflow=False,
            dynamic_kwargs={},
            static_kwargs=static_kwargs,
            aux=aux,
            key=split,
            energy_params=traj_init_params,
            entropy_diff=0.0,
            free_energy_diff=0.0,
        )

        return init_trajstate
    key, split = random.split(key)
    keys = random.split(key, dataset["R"].shape[0])

    gamma_F = jnp.full_like(dataset["dF"], 1.0)
    if config["balance_gamma"]:
        var_F = jnp.var(dataset["dF"])
        mean_F = jnp.mean(dataset["dF"])

        gamma_F = jnp.exp(-0.5 * (dataset["dF"] ** 2 - (dataset["dF"] - mean_F) ** 2) / var_F)
        gamma_F /= jnp.mean(gamma_F)

        print(f"Use gamma_F: {gamma_F}")

    # gamma_F = jnp.where(dataset["task"] == 2, 5.0, gamma_F)

    trainer = trainers.DifftreParallel(
        key,
        fn_init_params,
        optimizer,
        energy_fn_template,
        simulator_template,
        nbrs_init,
        timings,
        state_kwargs,
        allowed_reduction=config.get("allowed_reduction"),
        quantities={
            "connected": custom_quantity.connected
        },
        targets={
            "dF": {"target": dataset["dF"], "gamma": gamma_F}
        },
        observables={
            "dF": observables.init_identity_fn("free_energy"),
        },
        initial_trajstates=init_trajstates(keys, flattened_trajs, dataset),
        sim_batch_size=config["optimizer"]["batch"],
        log_dir=out_dir / "resolv.log",
        reweight_ratio=config["reweight_ratio"],
        checkpoint_path=out_dir / "checkpoints",
        # target_loss_fns={"dF": max_likelihood.mse_loss}
    )
    if "traj_states" not in trainer._statistics.values():
        trainer.traj_states = trainer.checkpoint("traj_states", trainer.traj_states)

    # Ensure that no molecules broke during the simulation
    connectivity_checker = train_utils.ConnectivityChecker()
    trainer.add_task("pre_batch",connectivity_checker.prepare_task)
    trainer.add_task("post_batch", connectivity_checker.check_task)
    # trainer.add_task("post_epoch", trainer._evaluate_convergence)

    epochs_to_train = config["optimizer"]["epochs"]
    if config.get("restore_checkpoint"):
        restore_checkpoint = Path(config["restore_checkpoint"])
        print(f"Restoring training from checkpoint: {restore_checkpoint}")
        with open(restore_checkpoint, "rb") as f:
            checkpoint = pickle.load(f)

        if not isinstance(checkpoint, dict):
            raise ValueError("Expected a partial checkpoint dictionary.")
        if "traj_states" not in checkpoint:
            raise ValueError(
                "Checkpoint does not contain 'traj_states'. "
                "This checkpoint cannot continue ReSolv training from saved trajectories."
            )

        predictions = checkpoint.get("predictions", {})
        has_free_energy = any(
            isinstance(epoch_predictions, dict)
            and "free_energy" in epoch_predictions
            for statepoint_predictions in predictions.values()
            for epoch_predictions in statepoint_predictions.values()
        )
        print(f"Checkpoint contains free_energy predictions: {has_free_energy}")

        trainer.restore(restore_checkpoint)
        trainer.move_to_device()
        trainer.traj_states = tree_util.tree_map(jnp.asarray, trainer.traj_states)
        epochs_to_train = max(config["optimizer"]["epochs"] - trainer._epoch, 0)
        print(f"Resuming at epoch {trainer._epoch}; training {epochs_to_train} more epochs.")

    trainer.train(epochs_to_train, checkpoint_freq=config["checkpoint_freq"])


    train_utils.save_resolv_training(config, out_dir, trainer)
    train_utils.plot_resolv_convergence(trainer, out_dir)

    if config["skip_export"]:
        print("Skipping model export.")
        return
    if exporter is None or export_graphs is None:
        raise ModuleNotFoundError(
            "chemtrain.deploy.exporter could not be imported. "
            "Install the missing export dependencies or run with --skip-export."
        )

    # Directly export the model for later use in LAMMPS
    export_displacement_fn, _ = custom_space.nonperiodic_general(None, fractional_coordinates=False)
    export_template, _ = train_utils.define_model(
        config, {"training": dataset}, nbrs_init, max_edges, per_particle=True,
        avg_num_neighbors=avg_num_neighbors, positive_species=False,
        displacement_fn=export_displacement_fn
    )

    num_mpl_lookup = {
        "NequIP": 4,
        "MACE": 2,
        "Allegro": 0,
        "MACE_CONSOL": 2
    }

    n_interactions = config["model"]["model_kwargs"].get("num_interactions", num_mpl_lookup[config["model"]["type"]])
    print(f"Number of interactions: {n_interactions}")

    class Model(exporter.Exporter):

        r_cutoff = config["model"]["r_cutoff"] * 10. # Cutoff in Angstrom

        graph_type = export_graphs.SimpleSparseNeighborList
        num_mpl: int = n_interactions
        mask = False

        displacement = displacement_fn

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

    trained_model = Model(export_template, absolute_params(trainer.params))
    trained_model.export()

    trained_model.save(out_dir / "resolv_model.ptb")


if __name__ == "__main__":
    main()
