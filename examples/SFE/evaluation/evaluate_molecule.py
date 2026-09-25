import os
import sys
os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[1]  # specify GPU device
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.95"

os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
os.environ["JAX_DEFAULT_MATMUL_PRECISION"] = "float32"

# os.environ["JAX_PLATFORMS"] = "cpu"
from pathlib import Path

SFE_ROOT = Path(__file__).resolve().parents[1]
SFE_OUTPUT_ROOT = SFE_ROOT / "output"
REPOSITORY_ROOT = SFE_ROOT.parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

import mdtraj
import numpy as onp

from jax_md_mod import io

import pickle

import argparse
import time
import warnings

from pathlib import Path

# device = "-1"
# os.chdir(SFE_ROOT)
# print("current dir:", os.getcwd())


import jax_sgmc.util
import tomli
import tomli_w

import jax
# jax.config.update("jax_debug_nans", True)

import numpy as onp

import jax
from jax import tree_util, lax, random

import jax.numpy as jnp


from jax_md_mod import io, custom_quantity
from jax_md import simulate, partition, space, util, energy, quantity as snapshot_quantity

import mdtraj

from chemtrain.data import preprocessing, graphs
from chemtrain.ensemble import sampling, reweighting
from chemtrain import quantity, trainers, util as chem_util

import examples.SFE.train.train_utils as train_utils
from rdkit import Chem
from rdkit.Chem import AllChem

def smiles_to_confs(smiles, conf_dir="conf", num_conformers=20, solv_species=2, name=None):
    """Generate multiple conformers from SMILES string."""
    # Create molecule from SMILES
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Could not parse SMILES: {smiles}")
    
    # Add hydrogens and generate 3D coordinates
    mol_h = Chem.AddHs(mol)
    
    # Generate multiple conformers
    cids = AllChem.EmbedMultipleConfs(mol_h, numConfs=num_conformers, 
                                      useExpTorsionAnglePrefs=True, 
                                      useBasicKnowledge=True,
                                      randomSeed=111)
    
    # Optimize conformers with MMFF
    AllChem.MMFFOptimizeMoleculeConfs(mol_h)

    # Ensure output directory exists
    Path(conf_dir).mkdir(exist_ok=True)
    
    output_files = []
    for cid in cids:
        # Create filename based on SMILES (simplified)
        smiles_name = name
        filename = f"{conf_dir}/{smiles_name}_conf_{cid + 1}.pdb"
        output_files.append(filename)
        Chem.MolToPDBFile(mol_h, filename, confId=cid)
    
    return output_files

def pdb_confs_to_dataset(conf_files, solv_species=2):
    """
    Convert multiple PDB conformer files to a dataset dictionary.
    """
    all_data = []
    
    for conf_idx, conf_file in enumerate(conf_files):
        # Load pdb file
        _, pos, mass, species = io.load_box(conf_file)
        top = mdtraj.load_topology(conf_file)
        
        # Create bondlist (same for all conformers)
        if conf_idx == 0:
            bondlist = onp.zeros((2, 2 * top.n_bonds), dtype=int)
            for idx, (b1, b2) in enumerate(top.bonds):
                bondlist[0, idx] = b1.index
                bondlist[1, idx] = b2.index

                # Make undirected
                bondlist[0, 2 * idx] = b2.index
                bondlist[1, 2 * idx] = b1.index
            
            max_atoms = len(species)
            max_bonds = bondlist.shape[1]
        
        conf_data = {
            "id": conf_idx,
            "R": pos,
            "species": species,
            "mask": onp.ones(mass.size, dtype=bool),
            "mass": mass,
            "bonds": bondlist,
            "solv_species": onp.full(mass.size, solv_species, dtype=int),
            "total_charge": 0.0,
            "radius": onp.ones(mass.size, dtype=float),
        }
        all_data.append(conf_data)
    
    # Combine all conformers into arrays
    num_confs = len(conf_files)
    data = {
        "id": onp.arange(num_confs, dtype=int),
        "R": onp.zeros((num_confs, max_atoms, 3), dtype=float),
        "species": onp.zeros((num_confs, max_atoms), dtype=int),
        "mask": onp.zeros((num_confs, max_atoms), dtype=bool),
        "mass": onp.zeros((num_confs, max_atoms), dtype=float),
        "bonds": onp.full((num_confs, 2, max_bonds), max_atoms, dtype=int),
        "solv_species": onp.zeros((num_confs, max_atoms), dtype=int),
        "total_charge": onp.zeros(num_confs, dtype=float),
        "radius": onp.ones((num_confs, max_atoms), dtype=float),
    }
    
    for i, conf_data in enumerate(all_data):
        data["R"][i, :conf_data["mass"].size] = conf_data["R"]
        data["mask"][i, :conf_data["mass"].size] = conf_data["mask"]
        data["species"][i, :conf_data["species"].size] = conf_data["species"]
        data["mass"][i, :conf_data["mass"].size] = conf_data["mass"]
        data["bonds"][i, :, :conf_data["bonds"].shape[1]] = conf_data["bonds"]
        data["solv_species"][i, :conf_data["mass"].size] = conf_data["solv_species"]
        data["total_charge"][i] = conf_data["total_charge"]
    
    return data

def pdb_to_dataset(conf_dir, solv_species=2):
    """
    Convert a single PDB file to a dataset dictionary.
    """
    conf_dir = Path(conf_dir) / "alanine-dipeptide.pdb" # name and pdb can be changed 
    # Load pdb file
    _, pos, mass, species = io.load_box(conf_dir)
    top = mdtraj.load_topology(conf_dir)

    # Create bondlist
    bondlist = onp.zeros((2, 2 * top.n_bonds), dtype=int)
    for idx, (b1, b2) in enumerate(top.bonds):
        bondlist[0, idx] = b1.index
        bondlist[1, idx] = b2.index

        # Make undirected
        bondlist[0, 2 * idx] = b2.index
        bondlist[1, 2 * idx] = b1.index

    # Prepare data for a single configuration
    max_atoms = len(species)
    max_bonds = bondlist.shape[1]

    data = {
        "id": onp.array([0], dtype=int),
        "R": onp.zeros((1, max_atoms, 3), dtype=float),
        "species": onp.zeros((1, max_atoms), dtype=int),
        "mask": onp.zeros((1, max_atoms), dtype=bool),
        "mass": onp.zeros((1, max_atoms), dtype=float),
        "bonds": onp.full((1, 2, max_bonds), max_atoms, dtype=int),
        "solv_species": onp.zeros((1, max_atoms), dtype=int),
    }

    data["R"][0, :mass.size] = pos
    data["mask"][0, :mass.size] = True
    data["species"][0, :mass.size] = species
    data["mass"][0, :mass.size] = mass
    data["bonds"][0, :, :bondlist.shape[1]] = bondlist
    data["solv_species"][0, :mass.size] = solv_species
    return data

def main(run_dir, conf_dir, smiles, num_chains, sol=34, name=None):
    key = random.PRNGKey(111)
    # Load the model
    run_dir = SFE_OUTPUT_ROOT / run_dir
    with open(run_dir / "config.toml", "rb") as f:
        config = tomli.load(f)

    pretrain_dir = SFE_OUTPUT_ROOT / config["pretrained"]
    local_time = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path("output") / conf_dir / f"{name}_{sol}_{local_time}"
    if not out_dir.exists():
        out_dir.mkdir(parents=True)

    smiles = smiles  
    conf_files = smiles_to_confs(smiles, conf_dir, num_conformers=num_chains, solv_species=sol, name=name)

    dataset = pdb_confs_to_dataset(conf_files, solv_species=sol)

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
    
    fn_vacuum_params = tree_util.tree_map(lambda x: jnp.zeros_like(x), full_vacuum_params)
    vacuum_params = train_utils.simple_recursive_merge(fn_vacuum_params, vacuum_params)

    config["simulator_settings"]["total_time"] = 4000.0
    config["simulator_settings"]["t_equilib"] = 1000.0
    simulator_template, timings = train_utils.init_simulator(
        config, shift_fn
    )

    gen_traj_fn = sampling.trajectory_generator_init(
        simulator_template, energy_fn_template, timings, vmap_batch=1,
        quantities={'energy': custom_quantity.energy_wrapper(energy_fn_template)}
    )

    init_simulator, _ = simulator_template(energy_fn_template(resolv_params))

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

        # @jax_sgmc.util.list_vmap
        def _inner(params):
            # Generate a reference trajectory for testing purposes
            ref_traj = gen_traj_fn(params, reference_state, species=init_species, mask=sample["mask"], id=sample["id"], solv_species=init_solv_species)
            return ref_traj
        
        resolv_traj = _inner(resolv_params)

        return resolv_traj

    print(f"----------Start simulation----------")
    start = time.time()
    resolv = jax.jit(evaluate_fn)(random.split(key, dataset["id"].size), dataset)
    end = time.time()
    print(f"----------Simulation finished after {(end - start) / 60.} minutes----------")

    # Save trajstates
    data = [
        (ts.trajectory, ts.aux, ts.dynamic_kwargs)
        for ts in [resolv]
    ]
    with open(out_dir / "trajstates.pkl", "wb") as f:
        pickle.dump(data, f)

    # Save the setup including model properties and selected subset of the
    # resolv database
    config["run_dir"] = str(run_dir)    
    with open(out_dir / "resolv_evaluation.toml", "wb") as f:
        tomli_w.dump(config, f)

def get_config():
    parser = argparse.ArgumentParser()
    parser.add_argument("device", type=str)
    parser.add_argument("--model", type=str, default="solvent")
    parser.add_argument("--smiles", type=str, required=True,
                        help="SMILES string of the molecule to evaluate")
    parser.add_argument("--name", type=str, default="tri_i")
    args = parser.parse_args()
    return args

if __name__ == "__main__":
    args = get_config()
    run_dir = args.model
    conf_dir = "conf"
    main(run_dir, conf_dir, smiles=args.smiles, num_chains=20, sol=11, name=args.name)
