# Scripts to run training and simulation on conditional resolv
## Training the prior vacuum model

Train vaccum model without conditional solvent embedding
```
python train.py 4 --batch 128
```

## Generating the initial trajectories for free energy calculation
Gnerate trajectories without conditional solvent embedding
```
python setup_resolv_permol.py "device" --dir "vacuum_dir"
python setup_postprocess_mol_id.py # to broadcast trajectories to different solvents for following training
```

## Training the resolv model

Train ReSolv from MACE vacuum model
```
python resolv_parallel_add.py --device "device" --dir "setup_dir"
```

## Evaluating the resolv model
Evaluate the original conditional resolv
```
python evaluate_resolv_con_add.py --device "device" --dir "run_dir"
```