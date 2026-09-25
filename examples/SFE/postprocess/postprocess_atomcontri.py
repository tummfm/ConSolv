#!/usr/bin/env python
# coding: utf-8

# In[1]:

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["JAX_PLATFORMS"] = "cpu"
from tempfile import template

from chemutils.visualize import molecule
from rdkit import Chem
from rdkit.Chem import Draw
from rdkit.Chem.Draw import SimilarityMaps
from rdkit.Chem import rdPartialCharges
from rdkit.Avalon import pyAvalonTools

from IPython.display import SVG
import io
from PIL import Image
import numpy as np
import rdkit
from IPython.display import Image
print(rdkit.__version__)


# In[2]:


def fake_atom_importance(molecule, mode='uniform', seed=0, signed=False):
    """
    Generate fake per-atom importance scores.
    - mode: 'uniform' | 'normal' | 'hetero' | 'center'
    - signed: if True, allow negative values (red/blue map). If False, map to [0, 1].
    """
    rng = np.random.default_rng(seed)
    num_atoms = molecule.GetNumAtoms()
    w = np.zeros(num_atoms, dtype=float)

    if mode == 'uniform':
        w = rng.random(num_atoms)              # [0,1]
    elif mode == 'normal':
        w = rng.normal(0, 1, num_atoms)        # ~N(0,1)
    elif mode == 'hetero':
        # Higher weights for hetero atoms, lower for carbons; add slight noise
        for i in range(num_atoms):
            z = molecule.GetAtomWithIdx(i).GetAtomicNum()
            base = 1.0 if z != 6 else 0.2
            w[i] = base + 0.1 * rng.standard_normal()
    elif mode == 'center':
        # Higher weights near molecular centroid (based on 2D coords)
        conf = molecule.GetConformer()
        coords = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y] for i in range(num_atoms)])
        c = coords.mean(axis=0)
        d = np.linalg.norm(coords - c, axis=1)
        w = 1.0 / (1e-6 + d)  # closer to center -> larger
    else:
        w = rng.random(num_atoms)

    if not signed:
        # Min-max to [0,1]
        w_min, w_max = float(w.min()), float(w.max())
        if w_max > w_min:
            w = (w - w_min) / (w_max - w_min)
        else:
            w = np.zeros_like(w)
    return w.tolist()


# In[3]:


def get_taste_from_smiles(smiles): 
    # Original output
    output = smiles

    # Mapping of labels to tastes
    taste_labels = ['BITTER', 'SOUR', 'SWEET', 'UMAMI', 'UNDEFINED']

    # Extract label and score
    label_info = output[0]
    label_index = int(label_info['label'].split('_')[1])  # Get the numeric part of the label
    score = label_info['score']

    # Reassign label
    new_label = taste_labels[label_index]

    # Format the title string
    title_string = f"{new_label} score: {score:.2f}"

    # Output the title string
    return title_string

def calculate_aspect_ratio(molecule, base_size):
    """
    Calculates the canvas width and height based on the molecule's aspect ratio.

    Parameters:
    - molecule (Mol): RDKit molecule object.
    - base_size (int): The base size of the canvas, typically 400.

    Returns:
    - (int, int): Calculated width and height for the canvas.
    """
    conf = molecule.GetConformer()
    atom_positions = [conf.GetAtomPosition(i) for i in range(molecule.GetNumAtoms())]
    x_coords = [pos.x for pos in atom_positions]
    y_coords = [pos.y for pos in atom_positions]
    width = max(x_coords) - min(x_coords)
    height = max(y_coords) - min(y_coords)
    aspect_ratio = width / height if height > 0 else 1

    canvas_width = max(base_size, int(base_size * aspect_ratio)) if aspect_ratio > 1 else base_size
    canvas_height = max(base_size, int(base_size / aspect_ratio)) if aspect_ratio < 1 else base_size

    return canvas_width, canvas_height

def visualize_gradients(smiles, num, bw=True, padding=0.05, scale=1.0):
    """
    Visualizes atom-wise gradients or importance scores for a given molecule 
    based on the SMILES representation as a similarity map.

    Parameters:
    - smiles (str): The SMILES string of the molecule to visualize.
    - bw (bool): If True, renders the molecule in black and white (default is False).

    Returns:
    - None: Displays the generated similarity map in the notebook.
    """
    
    # print(get_taste_from_smiles(smiles))

    # Convert SMILES string to RDKit molecule object
    molecule = Chem.MolFromSmiles(smiles)
    Chem.rdDepictor.Compute2DCoords(molecule)
    
    # Set up canvas size based on aspect ratio
    base_size = 400
    width, height = calculate_aspect_ratio(molecule, base_size)
    d = Draw.MolDraw2DCairo(width, height)
    #Draw.SetACS1996Mode(d.drawOptions(),Draw.MeanBondLength(molecule))
    d.drawOptions().padding = padding
    
    # Optionally set black and white palette
    if bw:
        d.drawOptions().useBWAtomPalette()
    
    # Get token importance scores and map to atoms
    # token_importance = cls_explainer(smiles)
    # atom_importance = [c[1] for c in token_importance if c[0].isalpha()]
    # num_atoms = molecule.GetNumAtoms()
    # atom_importance = atom_importance[:num_atoms]

    # atom_importance = fake_atom_importance(molecule, mode='hetero', signed=True)
    atom_importance = np.random.normal(size=molecule.GetNumAtoms())
    atom_importance = (np.ones_like(atom_importance) * num).tolist()  # Uniform importance for demonstration
    min_max = [-scale, scale]
    atom_importance = np.linspace(-num, num, num=molecule.GetNumAtoms()).tolist()  # Linear gradient for demonstration
    print("Atom importance scores:", atom_importance)
    # Generate and display a similarity map based on atom importance scores
    SimilarityMaps.GetSimilarityMapFromWeights(molecule, atom_importance, draw2d=d, scale=scale)  # Set scale to 1.0 for maximum visibility
    # fig = SimilarityMaps.GetSimilarityMapFromWeights_mod(molecule, atom_importance, scale=scale)  # Set scale to 1.0 for maximum visibility
    # return fig
    # Convert drawing to image and display
    d.FinishDrawing()
    png_data = d.GetDrawingText()
    img = Image(data=png_data)
    return img


# In[4]:


def save_high_quality_png(smiles, title, bw=True, padding=0.05, scale=1.0):
    """
    Generates a high-quality PNG of atom-wise gradients or importance scores for a molecule.

    Parameters:
    - smiles (str): The SMILES string of the molecule to visualize.
    - token_importance (list): List of importance scores for each atom.
    - bw (bool): If True, renders the molecule in black and white.
    - padding (float): Padding for molecule drawing.
    - output_file (str): Path to save the high-quality PNG file.

    Returns:
    - None
    """
    
    # Convert SMILES string to RDKit molecule object
    molecule = Chem.MolFromSmiles(smiles)
    Chem.rdDepictor.Compute2DCoords(molecule)
    
    # Get token importance scores and map to atoms
    # token_importance = cls_explainer(smiles)
    # atom_importance = [c[1] for c in token_importance if c[0].isalpha()]
    # num_atoms = molecule.GetNumAtoms()
    # atom_importance = atom_importance[:num_atoms]
    atom_importance = np.random.normal(size=molecule.GetNumAtoms()).tolist()
    
    # Set a large canvas size for high resolution
    d = Draw.MolDraw2DCairo(1500, 1500)

    dopts = d.drawOptions()
    dopts.padding = padding    
    dopts.maxFontSize = 2000
    dopts.bondLineWidth = 5

    # Optionally set black and white palette
    if bw:
        d.drawOptions().useBWAtomPalette()
    
    # Generate and display a similarity map based on atom importance scores
    SimilarityMaps.GetSimilarityMapFromWeights(molecule, atom_importance, draw2d=d, scale=scale)  # Set scale to 1.0 for maximum visibility

    # Draw molecule with color highlights
    d.FinishDrawing()
    
    # Save to PNG file with high quality
    with open(f"{title}.png", "wb") as png_file:
        png_file.write(d.GetDrawingText())
    
    print(f"High-quality PNG file saved as {title}.png")
    d.FinishDrawing()
    png_data = d.GetDrawingText()
    img = Image(data=png_data)
    return img


# In[5]:


alkane = "O=C(O)c1ccc(OC)cc1"

save_high_quality_png(alkane,title=f'fig/alkane_{np.random.randint(10)}', bw=True, padding=0.1)


# In[6]:


alkane = "O=C(O)c1ccc(OC)cc1"

visualize_gradients(alkane, num=1, scale=0.5, bw=True)


# In[7]:


import sys
sys.path.append("/ds/project/linying/Datasets/solvatum/solvatum")
from ui import Database


# In[8]:


d = Database()
print(d.one_mol_from_sdf("PENTANE"))


# In[9]:


# jax.config.update("jax_debug_nans", True)
import numpy as onp

import jax
from jax import tree_util, lax, random
# from chemtrain.deploy import exporter, graphs as export_graphs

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

from chemutils.datasets import freesolv, solvatum, combined_freesolv_solvatum, conditional_solvent
from chemutils.datasets import utils as data_utils

import examples.spice.train.train_utils as train_utils
import tomli
from pathlib import Path
import pickle


# In[10]:


import pandas as pd

# datapoint load
dataset, info = combined_freesolv_solvatum.download_combined(
    "/ds/project/linying/Datasets",
    fractional=False,
    split=None,
)
dataset = dataset["training"]
# filter data based on mol_id and solvent_id
data = pd.read_csv("/ds/project/linying/Datasets/conditional_solvent/smiles.csv", sep=';')
dataset.pop("mol_id")

run_dir = Path(os.environ.get(
    "ATOMCONTRI_RUN_DIR",
    "output/SPICE_RESOLV_Run_add_tstest_MACE_CONSOL_2026_7_28_11_26_f98d4b3f-c3f8-49c1-a0d1-d92c4a9c13d1",
))
with open(run_dir / "config.toml", "rb") as f:
    config = tomli.load(f)
pretrain_dir = Path("output") / config["pretrained"]

box = jnp.eye(3) * 50.0
displacement_fn, shift_fn = space.periodic(jnp.diag(box))

nbrs_init, (
max_neighbors, max_edges, avg_num_neighbors) = graphs.allocate_neighborlist(
    dataset, displacement_fn, box, 0.5, mask_key="mask",
    format=partition.Sparse, fractional_coordinates=False,
    capacity_multiplier=2.0
)

energy_fn_template, _ = train_utils.define_model(
    config, {"training": dataset}, nbrs_init, max_edges, per_particle=True,
    avg_num_neighbors=avg_num_neighbors, positive_species=True,
    displacement_fn=displacement_fn
)

# load params
with open(pretrain_dir / "best_params_1.pkl", "rb") as f:
    vacuum_params = tree_util.tree_map(
        jnp.asarray, pickle.load(f)
    )

vacuum_params = {
        key.replace('mace', 'mace_consol') if 'mace' in key else key: value
        for key, value in vacuum_params.items()
    }

if config["model"]["model_kwargs"]["solvent_interaction"] == "input":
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


# In[11]:


def get_potential_energy_changes(mol_id, solvent_id):
    global nbrs_init
    if data[(data['mol_id'] == mol_id) & (data['solvent_id'] == solvent_id)].empty:
        idx = data[(data['mol_id'] == mol_id)]['id'].values[0]
    else:
        idx = data[(data['mol_id'] == mol_id) & (data['solvent_id'] == solvent_id)]['id']
    # print("dataset", dataset["id"])
    # pass
    datapoint = tree_util.tree_map(lambda x: x[idx], dataset)
    print("Datapoint ID:", datapoint['id'], "Index:", idx)

    # setup molecule
    r_init = jnp.asarray(datapoint['R'][0])
    species_init = jnp.asarray(datapoint['species'][0])
    mask_init = jnp.asarray(datapoint['mask'][0])
    nbrs_init = nbrs_init.update(r_init, mask=mask_init)
    solv_species_init = jnp.asarray(datapoint['solv_species'][0])
    # Set all non-zero values to solvent_id
    solv_species_init = jnp.where(solv_species_init != 0, solvent_id, solv_species_init)

    # energy for molecule in vacuum
    energy_vacuum = energy_fn_template(vacuum_params)(r_init, nbrs_init, mask=mask_init, species=species_init, solv_species=solv_species_init)

    # energy for molecule in solvent
    energy_solvent = energy_fn_template(resolv_params)(r_init, nbrs_init, mask=mask_init, species=species_init, solv_species=solv_species_init)
    print("Energy in vacuum:", energy_vacuum)
    print("Energy in solvent:", energy_solvent)
    return energy_solvent - energy_vacuum
# In[]:
def get_potential_energy_vacuum(mol_id, solvent_id):
    global nbrs_init
    if data[(data['mol_id'] == mol_id) & (data['solvent_id'] == solvent_id)].empty:
        idx = data[(data['mol_id'] == mol_id)]['id'].values[0]
    else:
        idx = data[(data['mol_id'] == mol_id) & (data['solvent_id'] == solvent_id)]['id']
    # print("dataset", dataset["id"])
    # pass
    datapoint = tree_util.tree_map(lambda x: x[idx], dataset)
    print("Datapoint ID:", datapoint['id'], "Index:", idx)

    # setup molecule
    r_init = jnp.asarray(datapoint['R'][0])
    species_init = jnp.asarray(datapoint['species'][0])
    mask_init = jnp.asarray(datapoint['mask'][0])
    nbrs_init = nbrs_init.update(r_init, mask=mask_init)
    solv_species_init = jnp.asarray(datapoint['solv_species'][0])
    # Set all non-zero values to solvent_id
    solv_species_init = jnp.where(solv_species_init != 0, solvent_id, solv_species_init)

    # energy for molecule in vacuum
    energy_vacuum = energy_fn_template(vacuum_params)(r_init, nbrs_init, mask=mask_init, species=species_init, solv_species=solv_species_init)

    return energy_vacuum
# In[]:
def get_potential_energy_solvent(mol_id, solvent_id):
    global nbrs_init
    if data[(data['mol_id'] == mol_id) & (data['solvent_id'] == solvent_id)].empty:
        idx = data[(data['mol_id'] == mol_id)]['id'].values[0]
    else:
        idx = data[(data['mol_id'] == mol_id) & (data['solvent_id'] == solvent_id)]['id']
    # print("dataset", dataset["id"])
    # pass
    datapoint = tree_util.tree_map(lambda x: x[idx], dataset)
    print("Datapoint ID:", datapoint['id'], "Index:", idx)

    # setup molecule
    r_init = jnp.asarray(datapoint['R'][0])
    species_init = jnp.asarray(datapoint['species'][0])
    mask_init = jnp.asarray(datapoint['mask'][0])
    nbrs_init = nbrs_init.update(r_init, mask=mask_init)
    solv_species_init = jnp.asarray(datapoint['solv_species'][0])
    # Set all non-zero values to solvent_id
    solv_species_init = jnp.where(solv_species_init != 0, solvent_id, solv_species_init)

    # energy for molecule in vacuum
    energy_solvent = energy_fn_template(resolv_params)(r_init, nbrs_init, mask=mask_init, species=species_init, solv_species=solv_species_init)

    return energy_solvent

# In[]:

def visualize_gradients_modified(mol_id, solvent_id, energy_fn, bw=True, padding=0.05, global_max=1.0):
    """
    Visualizes atom-wise gradients or importance scores for a given molecule 
    based on the SMILES representation as a similarity map.

    Parameters:
    - smiles (str): The SMILES string of the molecule to visualize.
    - bw (bool): If True, renders the molecule in black and white (default is False).

    Returns:
    - None: Displays the generated similarity map in the notebook.
    """
    
    # print(get_taste_from_smiles(smiles))
    molecule = Chem.MolFromPDBFile(f"/ds/project/linying/Datasets/conditional_solvent/confs/{mol_id}.pdb", sanitize=True, removeHs=False, proximityBonding=False)
    # Convert SMILES string to RDKit molecule object
    # molecule = Chem.MolFromSmiles(smiles)
    # Chem.rdDepictor.Compute2DCoords(molecule)
    pyAvalonTools.Generate2DCoords(molecule)
    
    # Set up canvas size based on aspect ratio
    base_size = 400
    width, height = calculate_aspect_ratio(molecule, base_size)
    d = Draw.MolDraw2DCairo(width, height)
    #Draw.SetACS1996Mode(d.drawOptions(),Draw.MeanBondLength(molecule))
    d.drawOptions().padding = padding
    
    # Optionally set black and white palette
    if bw:
        d.drawOptions().useBWAtomPalette()
    
    # Get token importance scores and map to atoms
    # token_importance = cls_explainer(smiles)
    # atom_importance = [c[1] for c in token_importance if c[0].isalpha()]
    num_atoms = molecule.GetNumAtoms()

    # atom_importance = fake_atom_importance(molecule, mode='hetero', signed=True)
    atom_importance = energy_fn(mol_id, solvent_id)
    atom_importance = atom_importance[:num_atoms].tolist()  # For testing, replace with actual importance scores

    # atom_importance = np.random.random(molecule.GetNumAtoms()).tolist()  # For testing, replace with actual importance scores
    print("Atom importance scores:", atom_importance)
    # Generate and display a similarity map based on atom importance scores
    scale = global_max if (global_max is not None and global_max > 0) else 1.0
    SimilarityMaps.GetSimilarityMapFromWeights(molecule, atom_importance, draw2d=d, scale=scale)
    
    # Convert drawing to image and display
    d.FinishDrawing()
    png_data = d.GetDrawingText()
    img = Image(data=png_data)
    return img


# In[13]:


dataset_stratified, info = combined_freesolv_solvatum.download_combined(
    "/ds/project/linying/Datasets",
    fractional=False,
    split="stratified",
)
dataset_testing = dataset_stratified["testing"]
dataset_validation = dataset_stratified["validation"]
mol_sol = data.iloc[dataset_testing['id']]
mol_sol_validation = data.iloc[dataset_validation['id']]
mol_sol = pd.concat([mol_sol, mol_sol_validation], ignore_index=True)
mol_sol = mol_sol.groupby(['mol_id'])["solvent_id"].apply(list).to_dict()
print(mol_sol)


# In[14]:


def save_high_quality_png_modified(
    mol_id,
    solvent_id,
    energy_fn,
    title,
    bw=True,
    padding=0.05,
    global_max=1.0,
    positive_scale=1.0,
    transparent_background=True,
    background_color=None,
):
    """
    Generates a high-quality PNG of atom-wise gradients or importance scores for a molecule.

    Parameters:
    - smiles (str): The SMILES string of the molecule to visualize.
    - token_importance (list): List of importance scores for each atom.
    - bw (bool): If True, renders the molecule in black and white.
    - padding (float): Padding for molecule drawing.
    - background_color (str | tuple | None): Optional background color for the saved image.
    - output_file (str): Path to save the high-quality PNG file.

    Returns:
    - None
    """
    
    # Convert SMILES string to RDKit molecule object
    molecule = Chem.MolFromPDBFile(f"/ds/project/linying/Datasets/conditional_solvent/confs/{mol_id}.pdb", sanitize=True, removeHs=False, proximityBonding=False)
    # Convert SMILES string to RDKit molecule object
    # molecule = Chem.MolFromSmiles(smiles)
    Chem.rdDepictor.Compute2DCoords(molecule)
    # from rdkit.Avalon import pyAvalonTools
    pyAvalonTools.Generate2DCoords(molecule)
    
    # Get token importance scores and map to atoms
    num_atoms = molecule.GetNumAtoms()
    atom_importance = np.asarray(energy_fn(mol_id, solvent_id)[:num_atoms])
    # Preserve the original asymmetric physical scale: positive values are
    # expanded before drawing so [-global_max, +pos_max] maps to an equal-width
    # blue/white/red range. The RDKit input scale then keeps color intensity
    # consistent between every solvent and model; values outside the shared
    # limits saturate at the endpoint color.
    atom_importance = np.where(
        atom_importance > 0,
        atom_importance * positive_scale,
        atom_importance,
    )
    atom_importance = np.clip(atom_importance, -global_max, global_max)
    scale = (
        float(np.clip(np.abs(atom_importance).max() / global_max, 0.0, 1.0))
        if global_max != 0
        else 1.0
    )
    print(scale)
    atom_importance = atom_importance.tolist()
    
    # Set a large canvas size for high resolution
    d = Draw.MolDraw2DCairo(1500, 1200)

    dopts = d.drawOptions()
    dopts.padding = padding    
    dopts.maxFontSize = 2000
    dopts.bondLineWidth = 5

    # Optionally set black and white palette
    if bw:
        d.drawOptions().useBWAtomPalette()
    
    # Generate and display a similarity map based on atom importance scores
    SimilarityMaps.GetSimilarityMapFromWeights(
        molecule,
        atom_importance,
        draw2d=d,
        colorMap="bwr",
        scale=scale,
    )

    # Draw molecule with color highlights
    d.FinishDrawing()
    
    png_data = d.GetDrawingText()

    if background_color is not None:
        import io as python_io
        from PIL import Image as PILImage

        foreground = PILImage.open(python_io.BytesIO(png_data)).convert("RGBA")
        background = PILImage.new("RGBA", foreground.size, background_color)
        composed = PILImage.alpha_composite(background, foreground)
        output_buffer = python_io.BytesIO()
        composed.save(output_buffer, format="PNG")
        png_data = output_buffer.getvalue()

    # Save to PNG file with high quality
    with open(f"{title}.png", "wb") as png_file:
        png_file.write(png_data)
    
    print(f"High-quality PNG file saved as {title}.png")
    img = Image(data=png_data)
    return img
    

def plot_molecule_after_selected_process(mol_id, bw=True, padding=0.05):
    """
    Plot the molecule after applying the selected 2D coordinate generation process.

    The process is:
    1) Load from PDB
    2) Compute RDKit 2D coordinates
    3) Regenerate 2D coordinates with Avalon
    """
    molecule = Chem.MolFromPDBFile(
        f"/ds/project/linying/Datasets/conditional_solvent/confs/{mol_id}.pdb",
        sanitize=True,
        removeHs=False,
        proximityBonding=False,
    )
    if molecule is None:
        raise ValueError(f"Failed to load molecule from PDB for mol_id={mol_id}")

    Chem.rdDepictor.Compute2DCoords(molecule)
    pyAvalonTools.Generate2DCoords(molecule)

    base_size = 400
    width, height = calculate_aspect_ratio(molecule, base_size)
    d = Draw.MolDraw2DCairo(width, height)
    d.drawOptions().padding = padding

    if bw:
        d.drawOptions().useBWAtomPalette()

    d.DrawMolecule(molecule)
    d.FinishDrawing()
    return Image(data=d.GetDrawingText())
# In[]:
key = "mol_0019"

visualize_gradients_modified(key, mol_sol[key][2], energy_fn=get_potential_energy_changes, bw=True, padding=0.05)

# Plot structure after the selected process block (PDB -> RDKit 2D -> Avalon 2D).
plot_molecule_after_selected_process("mol_0526", bw=True, padding=0.05)

# In[15]:


key = "mol_0019"
# mol_sol.update({key: [4, 53, 11]})
img_list = []
energy_changes = []
for solvent_id in mol_sol[key]:
    potential_energy_change = get_potential_energy_changes(key, solvent_id)
    energy_changes.append(potential_energy_change)

energy_changes = np.array(energy_changes)
print(energy_changes)
global_max = abs(energy_changes).max()
print("Global max energy change:", global_max)
visualize_gradients_modified(key, mol_sol[key][0], energy_fn=get_potential_energy_changes, bw=True, padding=0.05, global_max=global_max)
# energy_changes


# In[16]:


# visualize energy changes for "key" molecule across all its solvents
def visualize_mol_energy_changes(key, sol_list=None, energy_fn=None):
    if energy_fn is None:
        energy_fn = get_potential_energy_changes
    energy_changes = []
    if sol_list is not None:
        mol_sol[key] = sol_list
    for solvent_id in mol_sol[key]:
        potential_energy_change = energy_fn(key, solvent_id)
        energy_changes.append(potential_energy_change)
    energy_changes = np.array(energy_changes)
    print(energy_changes)
    global_max = abs(energy_changes).max()

    img_list = []
    for solvent_id in mol_sol[key]:
        print(f"Molecule ID: {key}, Solvent ID: {solvent_id}")
        img = save_high_quality_png_modified(key, solvent_id, title=f"{run_dir}/{key}_{solvent_id}", energy_fn=energy_fn, bw=True, padding=0.1, global_max=global_max)
        img_list.append(img)
    return img_list

def visualize_mol_energy_changes_with_colorbar(
    key,
    sol_list=None,
    energy_fn=None,
    global_max=None,
    positive_max=None,
    crop_edge_ratio=0.2,
):
    import matplotlib.pyplot as plt
    from PIL import Image as PILImage
    import matplotlib.colors as mcolors

    if energy_fn is None:
        energy_fn = get_potential_energy_changes
    energy_changes = []
    if sol_list is not None:
        mol_sol[key] = sol_list
    for solvent_id in mol_sol[key]:
        potential_energy_change = energy_fn(key, solvent_id)
        energy_changes.append(potential_energy_change)
    energy_changes = np.array(energy_changes)
    
    if global_max is None:
        global_max = float(abs(energy_changes).max())
    if positive_max is None:
        positive_max = float(max(energy_changes.max(), 0.0))
    if positive_max <= 0:
        positive_max = global_max
    print(f"global max: {global_max}")
    print(f"global positive max: {positive_max}")

    img_list = []
    for solvent_id in mol_sol[key]:
        print(f"Molecule ID: {key}, Solvent ID: {solvent_id}")
        title = f"{run_dir}/{key}_{solvent_id}"
        img = save_high_quality_png_modified(
            key,
            solvent_id,
            title=title,
            energy_fn=energy_fn,
            bw=True,
            padding=0.1,
            global_max=global_max,
            positive_scale=global_max / positive_max,
            background_color=(61, 209, 100),
        )
        img_list.append(title + ".png")

    fig, axes = plt.subplots(1, len(img_list), figsize=(4 * len(img_list), 4))
    if len(img_list) == 1:
        axes = [axes]
    
    for ax, img_path, solvent_id in zip(axes, img_list, mol_sol[key]):
        img_data = PILImage.open(img_path)
        # Crop the same ratio from all four edges (e.g., 0.2 means 20% per edge).
        if crop_edge_ratio and crop_edge_ratio > 0:
            w, h = img_data.size
            dx = int(w * 0.15)
            dy = int(h * 0.15)
            left, upper = dx, dy
            right, lower = w - dx, h - dy
            if right > left and lower > upper:
                img_data = img_data.crop((left, upper, right, lower))
        ax.imshow(img_data)
        ax.axis('off')
        # ax.set_title(f"Solvent {solvent_id}")

    # plt.subplots_adjust(wspace=0.5)
    plt.tight_layout()
    plt.subplots_adjust(right=0.98)
    plt.savefig(f"{run_dir}/{key}_combined.png", dpi=300, pad_inches=0.1)
    plt.show()

    # The map is drawn from symmetrically scaled inputs, but the colorbar keeps
    # the corresponding original (unscaled) negative and positive bounds.
    return global_max, positive_max


def plot_energy_change_colorbar(
    global_max,
    vmax,
    save_path=None,
    label_fontsize=20,
    tick_fontsize=20,
    pad_inches=0.35,
):
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors

    # Match the exact blue/white/red colormap used by the RDKit molecule maps.
    cmap = plt.cm.get_cmap('bwr')
    norm = mcolors.TwoSlopeNorm(vmin=-global_max/4.184, vcenter=0.0, vmax=vmax/4.184)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])

    fig, ax = plt.subplots(figsize=(1.6, 5.0))
    ax.axis('off')
    cbar = fig.colorbar(sm, ax=ax, orientation='vertical', fraction=0.9, pad=0.05)
    ticks = [-global_max/4.184, 0, vmax/4.184]
    cbar.set_ticks(ticks)
    cbar.set_ticklabels([f"{tick:.2f}" for tick in ticks])
    cbar.ax.yaxis.set_ticks_position('left')
    cbar.ax.yaxis.set_label_position('left')
    cbar.ax.tick_params(labelsize=tick_fontsize, labelrotation=90, pad=5)
    cbar.set_label(
        'Energy changes [kcal/mol]',
        fontsize=label_fontsize,
        labelpad=12,
    )

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=300, pad_inches=pad_inches, bbox_inches="tight")
    plt.show()

global_max_cb, vmax_cb = visualize_mol_energy_changes_with_colorbar("mol_0019", [88, 31, 14, 9, 15])
global_max_cb, vmax_cb = visualize_mol_energy_changes_with_colorbar("mol_0526", [4, 53, 11])
# In[ ]:
plot_energy_change_colorbar(global_max_cb, vmax_cb, save_path=f"{run_dir}/mol_0019_colorbar.png")
# In[ ]:
visualize_mol_energy_changes("mol_0019", [88, 31, 14, 9, 15, 6])
# In[ ]:
visualize_mol_energy_changes("mol_0526", [4, 53, 11], energy_fn=get_potential_energy_vacuum)
# In[ ]:
visualize_mol_energy_changes("mol_0526", [4, 53, 11])

# In[17]:
evaluation_dir = [
    Path("output/SPICE_RESOLV_Evaluation_MACE_CONSOL_2025_9_2_bfd3d8e1-943e-45c2-9970-b81ad282fc1e"),
    Path("output/SPICE_RESOLV_Evaluation_MACE_CONSOL_2025_9_2_05cb02e6-7105-475b-9152-de99be395019")
]

import json

if len(evaluation_dir) > 1:
    predictions = {}
    for eval_dir in evaluation_dir:
        with open(eval_dir / "predictions.json", "r") as f:
            preds = json.load(f)
            predictions.update(preds)
else:
    with open(evaluation_dir[0] / "predictions.json", "r") as f:
        predictions = json.load(f)
key= "mol_0251"
for _, value in predictions.items():
    if value["mol_id"] == key:
        print(f"Molecule ID: {value['mol_id']}, Solvent IDs: {mol_sol[value['mol_id']]}")
        for solvent_id in mol_sol[value["mol_id"]]:
            if solvent_id == value["task"]:
                print(f"Solvent ID: {solvent_id}, Prediction: {value['predicted']}, reference: {value['reference']}")


# In[18]:


visualize_gradients_modified("mol_0591", 2, energy_fn=get_potential_energy_changes, bw=True, padding=0.05)


# In[19]:


vacuum_params.keys()


# In[20]:


# attention value 
config["model"]["type"]="MACE_CONSOL_VISUAL"
config["model"]["model_kwargs"]["block_name"] = "AttentionVisualization"
energy_fn_template, _ = train_utils.define_model(
    config, {"training": dataset}, nbrs_init, max_edges, per_particle=True,
    avg_num_neighbors=avg_num_neighbors, positive_species=True,
    displacement_fn=displacement_fn
)

# load params
if config["model"]["type"] == "MACE_CONSOL_VISUAL":
    resolv_params = {
        key.replace('mace_consol', 'mace_consol_visual') if 'mace_consol' in key else key: value
        for key, value in resolv_params.items()
    }
    resolv_params = {
            key.replace('linear_node_embedding_block', 'linear_node_embedding_visual') if 'linear_node_embedding_block' in key else key: value
            for key, value in resolv_params.items()
            }
    resolv_params = {
            key.replace('non_linear_solvent_embedding_block4', 'visualization_block') if 'non_linear_solvent_embedding_block4' in key else key: value
            for key, value in resolv_params.items()
            }


# In[49]:


def get_potential_attn_scores(mol_id, solvent_id):
    global nbrs_init
    if data[(data['mol_id'] == mol_id) & (data['solvent_id'] == solvent_id)].empty:
        idx = data[(data['mol_id'] == mol_id)]['id']
    else:
        idx = data[(data['mol_id'] == mol_id)]['id']
    # print("dataset", dataset["id"])
    # pass
    datapoint = tree_util.tree_map(lambda x: x[idx], dataset)
    # print("Datapoint ID:", datapoint['id'], "Index:", idx)

    # setup molecule
    r_init = jnp.asarray(datapoint['R'][0])
    species_init = jnp.asarray(datapoint['species'][0])
    mask_init = jnp.asarray(datapoint['mask'][0])
    nbrs_init = nbrs_init.update(r_init, mask=mask_init)
    solv_species_init = jnp.asarray(datapoint['solv_species'][0])
    # Set all non-zero values to solvent_id
    solv_species_init = jnp.where(solv_species_init != 0, solvent_id, solv_species_init)

    # energy for molecule in solvent
    attn_weights = energy_fn_template(resolv_params)(r_init, nbrs_init, mask=mask_init, species=species_init, solv_species=solv_species_init)
    # print("Attention Weights:", attn_weights)
    return attn_weights


# In[50]:


attn_weights = get_potential_attn_scores("mol_0019", 14)
attn_weights.shape


# In[25]:


import io


# In[31]:


from PIL import Image

from IPython.display import Image as Image_display


# In[45]:


chosen_descriptors  = ['Kappa1','MaxPartialCharge',   'MinEStateIndex', 'MinPartialCharge', 'ExactMolWt','qed', 'MolLogP', 'MolMR', 'MolWt', 'NumRotatableBonds', 'PEOE_VSA1', 'SMR_VSA1', 'SlogP_VSA1', 'VSA_EState1','fr_Al_OH']


# In[53]:


def _save_high_quality_png_modified(mol_id, solvent_id, title, bw=True, padding=0.05, global_max=1.0):
    """
    Generates a high-quality PNG of atom-wise gradients or importance scores for a molecule.

    Parameters:
    - smiles (str): The SMILES string of the molecule to visualize.
    - token_importance (list): List of importance scores for each atom.
    - bw (bool): If True, renders the molecule in black and white.
    - padding (float): Padding for molecule drawing.
    - output_file (str): Path to save the high-quality PNG file.

    Returns:
    - None
    """
    
    # Convert SMILES string to RDKit molecule object
    molecule = Chem.MolFromPDBFile(f"/ds/project/linying/Datasets/conditional_solvent/confs/{mol_id}.pdb", sanitize=True, removeHs=False, proximityBonding=False)
    # Convert SMILES string to RDKit molecule object
    # molecule = Chem.MolFromSmiles(smiles)
    Chem.rdDepictor.Compute2DCoords(molecule)
    
    # Get token importance scores and map to atoms

    atom_importance = get_potential_attn_scores(mol_id, solvent_id)
    num_atoms = molecule.GetNumAtoms()
    # Scale atom_importance to [-1, 1]
    # Save attention maps for descriptors 0 to 14 in one figure
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 5, figsize=(20, 8))
    num_atoms = molecule.GetNumAtoms()
    for head in range(8):
        fig, axes = plt.subplots(3, 5, figsize=(20, 8))
        for i in range(15):
            atom_importance_i = atom_importance[head, :num_atoms, i]
            min_val = atom_importance[head, :num_atoms].min()
            max_val = atom_importance[:, :num_atoms].max()
            scale = atom_importance_i.max() / max_val if max_val != 0 else 1.0
            atom_importance_i = atom_importance_i.tolist()

            d = Draw.MolDraw2DCairo(400, 250)
            dopts = d.drawOptions()
            dopts.padding = padding    
            dopts.maxFontSize = 2000
            dopts.bondLineWidth = 1
            if bw:
                d.drawOptions().useBWAtomPalette()
            SimilarityMaps.GetSimilarityMapFromWeights(molecule, atom_importance_i, draw2d=d, scale=scale, colorMap="BrBG", contourLines=0)
            d.FinishDrawing()
            png_data = d.GetDrawingText()
            img = Image_display(data=png_data)
            buf = io.BytesIO(png_data)
            pil_img = Image.open(buf)
            ax = axes[i // 5, i % 5]
            ax.imshow(pil_img)
            ax.set_title(f"{chosen_descriptors[i]}")
            ax.axis('off')

        plt.tight_layout()
        plt.savefig(f"{title}/{mol_id}_{solvent_id}_attn_maps_head{head}.pdf")
        plt.close(fig)
        print(f"Attention maps for head {head} saved as {title}/{mol_id}_{solvent_id}_attn_maps_head{head}.pdf")
    return None

_save_high_quality_png_modified("mol_0019", 31, run_dir, bw=True, padding=0.07, global_max=None)
# In[ ]:
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Chem import rdDepictor
from rdkit import Geometry
import matplotlib
from matplotlib import cm
# In[ ]:
import matplotlib.colors as mcolors
# color_mapping = [
#     (0.000, "orange"),
#     (0.166, "red"),
#     (0.333, "purple"),
#     (0.500, "white"),  
#     (0.666, "orange"),
#     (0.833, "red"),
#     (1.000, "purple")
# ]["#f7fbff", "#6baed6", "#08306b"]
color_mapping = [
    (0.000, "white"),    # For negative weights (unused here)
    (0.500, "white"),    # 0 weight / background is explicitly mapped to 0.5
    (0.6, "yellow"),   # Low-mid positive weights
    (0.65, "red"),      # High positive weights
    (0.8, "magenta"),   # Max positive weights
    (1.0, "purple")
]
custom_cmap = mcolors.LinearSegmentedColormap.from_list("custom_map", color_mapping)

pos_color_mapping = [
    (0.0, "white"),
    (0.2, "yellow"),
    (0.3, "red"),
    (0.6, "magenta"),
    (1.0, "purple")
]
pos_cmap = mcolors.LinearSegmentedColormap.from_list("pos_map", pos_color_mapping)

def GetSimilarityMapFromWeights(mol, weights, draw2d, colorMap='bwr', scale=0, size=(250, 250),
                                sigma=None, coordScale=1.5, step=0.01, colors='k', contourLines=10,
                                alpha=0.5, **kwargs):
  """
    Generates the similarity map for a molecule given the atomic weights.

    Parameters:
      mol -- the molecule of interest
      weights -- the weights to use
      draw2d -- the RDKit drawing object
      colorMap -- the matplotlib color map scheme, default is custom PiWG color map
      scale -- the scaling: scale < 0 -> the absolute maximum weight is used as maximum scale
                            scale = double -> this is the maximum scale
      size -- the size of the figure
      sigma -- the sigma for the Gaussians
      coordScale -- scaling factor for the coordinates
      step -- the step for calcAtomGaussian
      colors -- color of the contour lines
      contourLines -- if integer number N: N contour lines are drawn
                      if list(numbers): contour lines at these numbers are drawn
      alpha -- the alpha blending value for the contour lines
      kwargs -- additional arguments for drawing
    """

  if mol.GetNumAtoms() < 2:
    raise ValueError("too few atoms")

  if draw2d is None:
    raise ValueError("the draw2d argument must be provided")
  mol = rdMolDraw2D.PrepareMolForDrawing(mol, addChiralHs=False)
  if not mol.GetNumConformers():
    rdDepictor.Compute2DCoords(mol)
  if sigma is None:
    if mol.GetNumBonds() > 0:
      bond = mol.GetBondWithIdx(0)
      idx1 = bond.GetBeginAtomIdx()
      idx2 = bond.GetEndAtomIdx()
      sigma = 0.3 * (mol.GetConformer().GetAtomPosition(idx1) -
                     mol.GetConformer().GetAtomPosition(idx2)).Length()
    else:
      sigma = 0.3 * (mol.GetConformer().GetAtomPosition(0) -
                     mol.GetConformer().GetAtomPosition(1)).Length()
    sigma = round(sigma, 2)

  sigmas = [sigma] * mol.GetNumAtoms()
  locs = []
  for i in range(mol.GetNumAtoms()):
    p = mol.GetConformer().GetAtomPosition(i)
    locs.append(Geometry.Point2D(p.x, p.y))
  draw2d.ClearDrawing()
  ps = Draw.ContourParams()
  ps.fillGrid = True
  ps.gridResolution = 0.1
  ps.extraGridPadding = 0.5
  if isinstance(contourLines, int):
    if contourLines == 0:
      ps.contourWidth = 0

  if colorMap is not None:
    if cm is not None and isinstance(colorMap, type(cm.Blues)):
      # it's a matplotlib colormap:
      clrs = [tuple(x) for x in colorMap([0.5-0.5*scale, 0.5, 0.5+0.5*scale])]
    elif type(colorMap) == str:
      if cm is None:
        raise ValueError("cannot provide named colormaps unless matplotlib is installed")
      clrs = [tuple(x) for x in matplotlib.colormaps[colorMap]([0.5-0.5*scale, 0.5, 0.5+0.5*scale])]
    else:
      clrs = [colorMap[0], colorMap[1], colorMap[2]]
    ps.setColourMap(clrs)
  Draw.ContourAndDrawGaussians(draw2d, locs, weights, sigmas, nContours=contourLines, params=ps)
  draw2d.drawOptions().clearBackground = False
  draw2d.DrawMolecule(mol)
  return draw2d


def GetSimilarityMapFromWeightsFullColourMap(mol, weights, colorMap='bwr', scale=0,
                                             sigma=None, step=0.02, contourLines=12, alpha=0.85,
                                             drawMolecule=True, moleculeLineColor='black', moleculeAtomColor='black',
                                             figureSize=(6.0, 6.0), padding=0.1, draw2d=None, **kwargs):
    """
        Build a similarity-style plot in Matplotlib so the full colour map can be
        used without RDKit's C++ contour fill path.

        This is a Python-only workaround for palettes with more than three stops.
        It evaluates a Gaussian field on a grid, draws it with contourf, and then
        overlays a simple molecule sketch from the RDKit 2D coordinates.
    """

    import matplotlib.colors as mcolors

    if mol.GetNumAtoms() < 2:
        raise ValueError("too few atoms")

    mol = Draw.PrepareMolForDrawing(mol, addChiralHs=False)
    if not mol.GetNumConformers():
        rdDepictor.Compute2DCoords(mol)

    if sigma is None:
        if mol.GetNumBonds() > 0:
            bond = mol.GetBondWithIdx(0)
            idx1 = bond.GetBeginAtomIdx()
            idx2 = bond.GetEndAtomIdx()
            sigma = 0.25 * (mol.GetConformer().GetAtomPosition(idx1) -
                                         mol.GetConformer().GetAtomPosition(idx2)).Length()
        else:
            sigma = 0.25 * (mol.GetConformer().GetAtomPosition(0) -
                                         mol.GetConformer().GetAtomPosition(1)).Length()
        sigma = round(sigma, 2)

    weights = np.asarray(weights, dtype=float)
    if weights.shape[0] != mol.GetNumAtoms():
        raise ValueError(f"weights length {weights.shape[0]} does not match number of atoms {mol.GetNumAtoms()}")

    # Resolve colormap: accept name, Matplotlib Colormap instance, or an
    # iterable of colour stops.
    if isinstance(colorMap, str):
        if cm is None:
            raise ValueError("cannot provide named colormaps unless matplotlib is installed")
        cmap = matplotlib.colormaps[colorMap]
    elif isinstance(colorMap, mcolors.Colormap):
        cmap = colorMap
    else:
        # assume iterable of colours (like list of (pos, color) or hex strings)
        cmap = mcolors.LinearSegmentedColormap.from_list(
                "custom_similarity_map", list(colorMap), N=max(256, len(list(colorMap))))

    if draw2d is None:
        if "size" in kwargs and isinstance(kwargs["size"], tuple) and len(kwargs["size"]) == 2:
            width, height = kwargs["size"]
        else:
            width = int(figureSize[0] * 100)
            height = int(figureSize[1] * 100)
        draw2d = Draw.MolDraw2DCairo(width, height)
        draw2d.drawOptions().padding = padding

    # Build fixed-range normalization using scale when provided.
    if scale is not None and scale > 0:
        norm = mcolors.TwoSlopeNorm(vmin=-float(scale), vcenter=0.0, vmax=float(scale))
    else:
        wmin = float(np.min(weights))
        wmax = float(np.max(weights))
        if wmin < 0 < wmax:
            norm = mcolors.TwoSlopeNorm(vmin=wmin, vcenter=0.0, vmax=wmax)
        else:
            norm = mcolors.Normalize(vmin=wmin, vmax=wmax)

    highlight_atoms = list(range(mol.GetNumAtoms()))
    highlight_atom_colors = {}
    highlight_atom_radii = {}
    radius = max(float(sigma), 1e-3)

    for idx, w in enumerate(weights):
        rgba = cmap(float(np.clip(norm(float(w)), 0.0, 1.0)))
        highlight_atom_colors[idx] = (float(rgba[0]), float(rgba[1]), float(rgba[2]))
        highlight_atom_radii[idx] = radius

    if drawMolecule:
        draw2d.ClearDrawing()
        draw2d.DrawMolecule(
            mol,
            highlightAtoms=highlight_atoms,
            highlightAtomColors=highlight_atom_colors,
            highlightAtomRadii=highlight_atom_radii,
            highlightBonds=[]
        )

    return draw2d

def _save_high_quality_png_two_solvents(mol_id, solvent_id1, solvent_id2, title, bw=True, padding=0.05):
    """
    Generates a high-quality PNG of atom-wise gradients or importance scores for a molecule
    comparing two solvents (Solvent 1 on top, Solvent 2 on bottom) for all descriptors.
    """
    import io
    import matplotlib.pyplot as plt
    from PIL import Image
    from IPython.display import Image as Image_display
    
    # Convert SMILES string to RDKit molecule object
    molecule = Chem.MolFromPDBFile(f"/ds/project/linying/Datasets/conditional_solvent/confs/{mol_id}.pdb", sanitize=True, removeHs=False, proximityBonding=False)
    # Chem.rdDepictor.Compute2DCoords(molecule)
    pyAvalonTools.Generate2DCoords(molecule)
    
    # Get token importance scores for both solvents
    attn1 = get_potential_attn_scores(mol_id, solvent_id1)
    attn2 = get_potential_attn_scores(mol_id, solvent_id2)
    num_atoms = molecule.GetNumAtoms()
    
    # Calculate global max across both solvent attention matrices for proper scaling
    global_max = max(attn1[:, :num_atoms].max(), attn2[:, :num_atoms].max())
    
    # Rank descriptors once using the first head, then reuse the same order for
    # every head so the generated PDFs are directly comparable.
    head0_descriptor_scores_1 = attn1[0, :num_atoms, :].max(axis=0)
    head0_descriptor_scores_2 = attn2[0, :num_atoms, :].max(axis=0)
    descriptor_order = np.argsort(-np.maximum(head0_descriptor_scores_1, head0_descriptor_scores_2))

    for head in range(8):
        # Create a 6x5 grid (3 blocks of 2 rows for Sol1 and Sol2, 5 columns)
        fig, axes = plt.subplots(6, 5, figsize=(20, 11))
        
        for i in range(15):
            descriptor_idx = int(descriptor_order[i])
            col = i % 5
            block_row = (i // 5) * 2
            
            for row_idx, attn in enumerate([attn1, attn2]):
                row = block_row + row_idx
                atom_importance_i = attn[head, :num_atoms, descriptor_idx]
                
                # Scale by global max of both attn arrays
                scale = atom_importance_i.max() / global_max if global_max != 0 else 1.0
                atom_importance_i = atom_importance_i.tolist()

                # Create RDKit canvas and call the new RDKit-based renderer
                d = Draw.MolDraw2DCairo(400, 150)
                dopts = d.drawOptions()
                dopts.padding = padding
                dopts.maxFontSize = 2000
                dopts.bondLineWidth = 1
                if bw:
                    d.drawOptions().useBWAtomPalette()

                # GetSimilarityMapFromWeightsFullColourMap now uses RDKit's DrawMolecule
                # and returns the draw2d object
                d = GetSimilarityMapFromWeightsFullColourMap(
                    molecule, atom_importance_i, draw2d=d, scale=global_max,
                    colorMap=custom_cmap, contourLines=0, alpha=0.85,
                    figureSize=(4.0, 1.5)
                )
                d.FinishDrawing()
                png_data = d.GetDrawingText()
                buf = io.BytesIO(png_data)
                pil_img = Image.open(buf)
                
                ax = axes[row, col]
                w, h = pil_img.size
                dx = int(w * 0.01)
                dy = int(h * 0.01)
                left, upper = dx, dy
                right, lower = w - dx, h - dy
                if right > left and lower > upper:
                    pil_img = pil_img.crop((left, upper, right, lower))
                ax.imshow(pil_img)
                
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)

                # Only add the title on the top image of each pair
                if row_idx == 0:
                    ax.set_title(f"{chosen_descriptors[descriptor_idx]}", fontsize=18, pad=6)

        plt.tight_layout(rect=[0.05, 0, 0.95, 1], w_pad=0.0)
        fig.subplots_adjust(wspace=0.005, hspace=0.0)
        # Add a shared colorbar for the whole figure
        sm = plt.cm.ScalarMappable(cmap=pos_cmap, norm=mcolors.Normalize(vmin=0, vmax=global_max))
        sm.set_array([])
        cax = fig.add_axes([0.95, 0.35, 0.005, 0.3]) # [left, bottom, width, height]
        cbar = fig.colorbar(sm, cax=cax, format='%.2f')
        list_c = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])*global_max
        cbar.set_ticks(list(list_c))
        cbar.ax.tick_params(labelsize=15)
        cbar.set_label('Attention weights', fontsize=18)

        
        output_path = f"{title}/{mol_id}_{solvent_id1}_vs_{solvent_id2}_attn_maps_head{head}.pdf"
        plt.savefig(output_path)
        plt.close(fig)
        print(f"Attention maps for head {head} saved as {output_path}")
    
    return None
_save_high_quality_png_two_solvents("mol_0019", 31, 6, run_dir, bw=True, padding=0.07)
# In[ ]:
import seaborn as sns
from rdkit import Chem
from rdkit.Chem import Draw
# In[ ]:
def plot_head_descriptor_heatmap(mol_id, solvent_id, use_abs=True, save=True, fname=None):
    """
    Heatmap of max attention over atoms for each (head, descriptor).
    Rows: heads (H0..H7), Columns: descriptors (chosen_descriptors).
    """
    attn = get_potential_attn_scores(mol_id, solvent_id)  # shape: (H, N_atoms, D=15)
    if attn.ndim != 3 or attn.shape[2] != len(chosen_descriptors):
        raise ValueError(f"Unexpected attention shape {attn.shape}")
    # max over atoms
    if use_abs:
        data = np.abs(attn).max(axis=1)
        cbar_label = "Max |attention|"
    else:
        data = attn.max(axis=1)
        cbar_label = "Max attention"
    heads = [f"H{h}" for h in range(data.shape[0])]
    fig, ax = plt.subplots(figsize=(0.6*data.shape[1]+2, 0.5*data.shape[0]+2))
    center = 0 if (not use_abs and np.any(data < 0)) else None
    color = sns.color_palette("Blues", as_cmap=True)
    sns.heatmap(
        data,
        xticklabels=chosen_descriptors,
        yticklabels=heads,
        cmap=color,
        annot=True,
        fmt=".2f",
        linewidths=0.5,
        cbar_kws={"label": cbar_label},
        center=center,
        ax=ax
    )
    ax.set_xlabel("Descriptor")
    ax.set_ylabel("Head")
    ax.set_title(f"{mol_id} (solvent {solvent_id})")
    plt.xticks(rotation=60, ha="right")
    plt.tight_layout()
    if save:
        if fname is None:
            fname = f"fig/{mol_id}_{solvent_id}_head_descriptor_heatmap{'_abs' if use_abs else ''}.pdf"
        plt.savefig(fname, dpi=600, bbox_inches="tight")
        print(f"Saved heatmap to {fname}")
    return fig, ax

# Example usage:
plot_head_descriptor_heatmap("mol_0019", 31, use_abs=True)

# In[ ]:
def plot_head_descriptor_heatmap_across_solvents(mol_id, solvent_list=None, use_abs=True, save=True, fname=None):
    """
    Heatmap of max attention over atoms for each (head, descriptor).
    Rows: heads (H0..H7), Columns: descriptors (chosen_descriptors).
    """
    if solvent_list is None:
        solvent_list = [3, 7, 12, 43, 44, 50, 51, 53, 54, 55, 56, 57, 58, 61, 65, 66, 67, 70, 72, 73, 74, 75, 76, 78, 79, 80, 81, 82, 86, 91, 92, 94, 95, 96, 97, 98, 99, 101, 103, 104, 105, 106, 107, 108, 111, 112, 113, 114, 117, 118, 119, 121, 122, 123, 125, 127, 128, 129, 130, 133, 134, 135, 136, 143, 144, 145, 146, 147]
    # solvent_list = list(np.arange(1, 112))
    all_attns = []
    head_idx = 2 # Or pass this as an argument to the function
    for sid in solvent_list:
        attn = get_potential_attn_scores(mol_id, sid)  # shape: (H, N_atoms, D=15)
        # Aggregate over heads and atoms for each descriptor. Here we take the max absolute value.
        # agg_attn = np.abs(attn[head_idx]).max(axis=0)  # shape: (D,)
        agg_attn = np.abs(attn).max(axis=(0,1))  # shape: (D,)
        all_attns.append(agg_attn)
    
    data = np.array(all_attns) # shape: (len(solvent_list), D)
    
    fig, ax = plt.subplots(figsize=(0.6*data.shape[1]+2, 0.3*data.shape[0]+2))
    sns.heatmap(
        data,
        xticklabels=chosen_descriptors,
        yticklabels=solvent_list,
        cmap="Blues",
        annot=True,
        fmt=".2f",
        linewidths=0.5,
        cbar_kws={"label": "Max |attention| across heads and atoms"},
        ax=ax
    )
    ax.set_xlabel("Descriptor")
    ax.set_ylabel("Solvent ID")
    ax.set_title(f"Max Attention for {mol_id} across Solvents")
    plt.xticks(rotation=60, ha="right")
    plt.tight_layout()
    if save:
        if fname is None:
            fname = f"{run_dir}/{mol_id}_solvent_descriptor_heatmap.pdf"
        plt.savefig(fname, dpi=600, bbox_inches="tight")
        print(f"Saved heatmap to {fname}")
    return fig, ax

# Example usage:
# This will now plot a heatmap of descriptors vs solvents for mol_0019
plot_head_descriptor_heatmap_across_solvents("mol_0019", solvent_list=None, save=True)

# In[ ]:
# List of SMILES strings and their corresponding molecule IDs
molecules = [
    ('CCCCCCO', 'hexanol'),
    ('C1CCC=CC1', 'cyclohexene'),
    ('CCCC', 'butane'),
    ('CC(=C)C', 'isobutene'),
    ('Cc1ccccc1', 'toluene'),
    ('CCN(CC)CC', 'triethylamine'),
    ('C1CCCCC1', 'cyclohexane'),
    ('C', 'methane'),
    ('CC(C)(C)Cl', 'tert-butyl chloride'),
]

# Generate RDKit molecule objects and plot them
rdkit_molecules = [Chem.MolFromSmiles(smiles) for smiles, _ in molecules]
legends = [name for _, name in molecules]

img = Draw.MolsToGridImage(rdkit_molecules, molsPerRow=5, subImgSize=(200, 200), legends=legends, useSVG=False)
img
# In[ ]:
molecule = Chem.MolFromPDBFile(f"/ds/project/linying/Datasets/conditional_solvent/confs/mol_0526.pdb", sanitize=True, removeHs=False, proximityBonding=False)
img = Draw.MolsToGridImage([molecule], molsPerRow=5, subImgSize=(200, 200), legends=legends, useSVG=False)
img

# In[ ]:


def _visualize_gradients_modified(molecule, bw=True, padding=0.05):
    """
    Visualizes atom-wise gradients or importance scores for a given molecule 
    based on the SMILES representation as a similarity map.

    Parameters:
    - smiles (str): The SMILES string of the molecule to visualize.
    - bw (bool): If True, renders the molecule in black and white (default is False).

    Returns:
    - None: Displays the generated similarity map in the notebook.
    """
    
    # print(get_taste_from_smiles(smiles))
    # Convert SMILES string to RDKit molecule object
    # molecule = Chem.MolFromSmiles(smiles)
    Chem.rdDepictor.Compute2DCoords(molecule)
    
    # Set up canvas size based on aspect ratio
    base_size = 400
    width, height = calculate_aspect_ratio(molecule, base_size)
    d = Draw.MolDraw2DCairo(width, height)
    #Draw.SetACS1996Mode(d.drawOptions(),Draw.MeanBondLength(molecule))
    d.drawOptions().padding = padding
    
    # Optionally set black and white palette
    if bw:
        d.drawOptions().useBWAtomPalette()
    
    # Get token importance scores and map to atoms
    # token_importance = cls_explainer(smiles)
    # atom_importance = [c[1] for c in token_importance if c[0].isalpha()]
    # num_atoms = molecule.GetNumAtoms()
    # atom_importance = atom_importance[:num_atoms]

    # atom_importance = fake_atom_importance(molecule, mode='hetero', signed=True)
    atom_importance = np.random.random(molecule.GetNumAtoms()).tolist()  # For testing, replace with actual importance scores
    print("Atom importance scores:", atom_importance)
    # Generate and display a similarity map based on atom importance scores
    SimilarityMaps.GetSimilarityMapFromWeights(molecule, atom_importance, draw2d=d)
    
    # Convert drawing to image and display
    d.FinishDrawing()
    png_data = d.GetDrawingText()
    img = Image(data=png_data)
    return img


# In[ ]:


mol = Chem.MolFromPDBFile("/ds/project/linying/Datasets/conditional_solvent/confs/mol_0004.pdb", sanitize=True, removeHs=False, proximityBonding=False)
print("Molecule loaded successfully. Verifying atom order:")
print("-" * 40)
print("Idx | Symbol | Atomic Num")
print("-" * 40)

# Iterate through the atoms in the RDKit molecule
for atom in mol.GetAtoms():
    # Get the RDKit index, symbol, and atomic number
    idx = atom.GetIdx()
    symbol = atom.GetSymbol()
    atomic_num = atom.GetAtomicNum()
    
    print(f"{idx:<3} | {symbol:<6} | {atomic_num:<10}")
_visualize_gradients_modified(mol, bw=True)


# In[ ]:


print(mol.GetNumAtoms())


# In[ ]:


np.random.seed(123)
np.random.random(10)

# In[ ]:
from IPython.display import Image
def plot_2d_structure(mol_id, bw=True, padding=0.05):
    """
    Plots the 2D structure of a molecule based on its molecular ID.

    Parameters:
    - mol_id (str): The molecular ID.
    - bw (bool): If True, renders the molecule in black and white.
    - padding (float): Padding for molecule drawing.

    Returns:
    - img: IPython Image object of the 2D structure.
    """
    molecule = Chem.MolFromPDBFile(
        f"/ds/project/linying/Datasets/conditional_solvent/confs/{mol_id}.pdb",
        sanitize=True, removeHs=False, proximityBonding=False
    )
    Chem.rdDepictor.Compute2DCoords(molecule)

    base_size = 400
    width, height = calculate_aspect_ratio(molecule, base_size)
    d = Draw.MolDraw2DCairo(width, height)
    d.drawOptions().padding = padding

    if bw:
        d.drawOptions().useBWAtomPalette()

    d.DrawMolecule(molecule)
    d.FinishDrawing()
    png_data = d.GetDrawingText()
    return Image(data=png_data)

plot_2d_structure("mol_0526")
# %%
