# Gene_B_PINN

A small physics-informed neural network for predicting Gene B expression.

## Setup

From the project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch numpy scipy
```

## Run

Train the model:

```powershell
python train.py --epochs 1000
```

If `data/gene_expression.csv` does not exist, training creates it automatically.

Generate predictions:

```powershell
python predict.py
```

Compare the PINN with the biological ODE:

```powershell
python compare_ode.py
```

This saves a CSV comparison and a Gene B expression plot of the theoretical ODE
trajectory versus the PINN prediction under `results/`.

Plot the training loss:

```powershell
python plot_training_history.py
```

All output files are created under `checkpoints/`, `data/`, and `results/`.
