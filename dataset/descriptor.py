import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.ML.Descriptors.MoleculeDescriptors import MolecularDescriptorCalculator
import jax.numpy as jnp

def smi2RDKIT(smiles):
    """
    Convert list of SMILES strings to RDKIT descriptors
    """

    mols = []
    for i in smiles:
        x= str(i)
        mols.append(Chem.MolFromSmiles(x))

    descriptors = []
    calc = MolecularDescriptorCalculator([x[0] for x in Descriptors._descList])
    for x in mols:
        descrip_x = calc.CalcDescriptors(x)
        gg = np.array(descrip_x)
        descriptors.append(gg)

        header = calc.GetDescriptorNames()
        descript_df = pd.DataFrame(descriptors, columns = header)

    return(descript_df)

result = pd.read_csv("/home/linying/Datasets/conditional_solvent/solvent_info.csv", sep=";")
SMILES = result['smiles'].values
descriptors = smi2RDKIT(SMILES)
chosen_descriptors  = ['Kappa1','MaxPartialCharge',   'MinEStateIndex', 'MinPartialCharge', 'ExactMolWt','qed', 'MolLogP', 'MolMR', 'MolWt', 'NumRotatableBonds', 'PEOE_VSA1', 'SMR_VSA1', 'SlogP_VSA1', 'VSA_EState1','fr_Al_OH']
result_df = descriptors[chosen_descriptors]

result_df.to_csv('/home/linying/Datasets/conditional_solvent/descriptor.csv')

descriptor = pd.read_csv('/home/linying/Datasets/conditional_solvent/descriptor.csv')
zero_row_series = pd.Series(0, index=descriptor.columns, name='zero_row')
zero_row_df = zero_row_series.to_frame().T 
descriptor = pd.concat([zero_row_df, descriptor], ignore_index=True)
descriptor = jnp.asarray(descriptor.iloc[:, 1:])
print(descriptor)