# MPO Experiments – Ant Maze Quickstart

This README explains how to start the **Maze experiments with TRL and MPO**.

## Scope of this branch

This branch focuses on the TRL-MPO training pipeline.

- Main entry point: `main_trl_mpo.py`
- Main implementation: `trl_mpo/`
- The `mpo/` directory is included for reference only and is not the main code path for this branch.

## Goal

The goal is to make it easy to run the project on a fresh machine.
For that reason, this repository also includes:

- `requirements.txt` – Python packages needed to run the Robust Ant experiments

## Recommended Python Version

So the safest choice is to use **Python 3.10**, especially to avoid friction with MuJoCo, Gymnasium, and the existing code.

## Quick Setup on a New Machine

### 1) Clone or unpack the repository

Then move into the project directory:

```bash
cd trl_mpo_experiments
```

### 2) Create a virtual environment using Miniconda/Anaconda

```bash
conda create -n trl_mpo_env python=3.10
conda activate trl_mpo_env
```

### 3) Install Python packages

```bash
pip install -r requirements.txt
```

## Optional system packages (Linux)

Depending on the machine, you may need additional system packages for MuJoCo rendering or video recording.
Typical Ubuntu/Debian packages are:

```bash
sudo apt update
sudo apt install -y ffmpeg libgl1 libosmesa6 libglfw3
sudo apt install xvfb
```

Notes:

- `ffmpeg` is useful for video logging.
- If you start **without video**, you often do not need this immediately.
- MuJoCo is used through the Python package `mujoco`, and Gymnasium's MuJoCo environments rely on it.

## Start training

Important: run the script **from the project root**, meaning the directory that contains `main_trl_mpo.py`.

### Default Ant_Maze run

```bash
python main_trl_mpo.py 
```

This is the main entry point.
`main_mpo.py` uses Tyro subcommands

## Recommended first smoke test

For a quick first test on a new machine, start with a small run:

```bash
WANDB_MODE=offline python main_trl_mpo.py \
  --device cpu \
  --num-envs 1 \
  --max-training-steps 10000 \
  --sample-steps-per-iter 256 \
  --warm-up-steps 1000 \
  --no-capture-video
```

Why this setup?

- `WANDB_MODE=offline` keeps Weights & Biases local and avoids login/network issues.
- `--device cpu` is usually the most robust first test on a fresh machine.
- `--num-envs 1` reduces complexity.
- `--no-capture-video` avoids extra rendering/video dependencies on the first run.
- `--max-training-steps 10000` is only meant as a smoke test, not as a real training run.

## Typical GPU run

If CUDA is available and working:

```bash
WANDB_MODE=offline python main_trl_mpo.py \
  --device cuda \
  --num-envs 4
```



## Important directories

After starting a run, these folders are relevant:

- `checkpoints/` – saved models
- `runs/` – TensorBoard logs
- `videos/` – recorded episodes
- `mpo_logs/` – additional logs

## View TensorBoard

```bash
tensorboard --logdir runs
```

Then open the local URL shown in the terminal.

## Common issues

### 1) Python version

Use **Python 3.10** whenever possible.
Newer Python versions can make RL and MuJoCo setups unnecessarily fragile.

### 2) MuJoCo / Gymnasium

`Ant-v5` is a Gymnasium MuJoCo environment, so MuJoCo support must be installed correctly.

### 3) W&B

The current code directly calls `wandb.init(...)`.
On a fresh machine, `WANDB_MODE=offline` is usually the easiest option.

### 4) Video / rendering

If video logging causes problems, start with `--no-capture-video`.

### 5) Always start from the project root

The command should be run from the root of the repository:

```bash
python main_trl_mpo.py 
```


## What this README intentionally does not cover

- benchmark comparisons
- hyperparameter tuning
- cluster/Slurm setup
- evaluation of old checkpoints

This README is intentionally written as a **quickstart for Robust Ant only**.
