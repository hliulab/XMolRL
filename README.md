# XMolRL
[![DOI](https://zenodo.org/badge/1136140387.svg)](https://doi.org/10.5281/zenodo.19607679)
## Introduction
We present XMolRL, a reinforcement learning framework designed to bridge phenotypic and target-driven drug-like molecule generation. The following is a detailed introduction to the model:

## Environment Installation
The required packages are listed in the requirements.txt. 
User can execute the following command to install the packages:

```
$ pip install -r requirements.txt
```

## File Description
- **data**:This file stores the files which Ledock needs.

- **datasets**: This file stores the training and testing data.

- **model**: The specific implementation of the SmilesGEN model stores here.

- **results**: The training results store here.

- dataset.py: Code used for dataset preprocessing.

- evaluation.py: Code used to evaluate the model.

- generation.py: Code used to generate drug-like molecules.

- main.py: Model parameters, pre-training, training, testing, reinforcement learning code.

- requirements.txt: The environment of the model.

- MolecularOptimization.py: Code for molecular optimization using trained model.

- tokenizer.py: SMILES encoding.

- trainer.py: Training source code.

- utils.py: Other tool codes.
- We collect the drug-treated and untreated expression profiles from the L1000 dataset (https://clue.io/data/CMap2020#LINCS2020). Obtaining molecular SMILES from https://pubchem.ncbi.nlm.nih.gov/. Obtaining known ligands from DTC (https://drugtargetcommons.fimm.fi/). 

## Experimental Reproduction

  - **STEP 1**: Train Phenotype-Guided Generator

  ```
$ python main.py --pre_train_smiles_vae --train --cell_name=MCF7
  ```

  - **STEP 2**: Train XMolRL

  ```
$ python main.py --use_seed --reinforcement_learning --cell_name=MCF7 --protein_name=AKT1
  ```

  - **STEP 3**: Evaluate

  ```
$ python main.py --use_seed --generation --cell_name=MCF7 --protein_name=AKT1
  ```

