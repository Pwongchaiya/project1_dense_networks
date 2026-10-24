# CSB 410 Deep Learning — Project 1: Image Classification with Dense Neural Networks

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR-GITHUB-USERNAME/YOUR-REPO-NAME/blob/main/project1_dense_networks.ipynb)

> **Before submitting:** replace `YOUR-GITHUB-USERNAME/YOUR-REPO-NAME` with this repository's path in three places: the badge above, the clone command below, and the first two cells of the notebook (the badge and the clone command in its README cell). Also replace "Your Name" in the notebook's title cell.

This project trains and compares six fully connected (dense) neural networks on the [Fashion MNIST](https://github.com/zalandoresearch/fashion-mnist) clothing-image dataset using Keras: two architecture templates (shallow and deep) crossed with three hidden-layer activation functions (ReLU, Sigmoid, Tanh). Each model trains until its validation loss stops improving (early stopping), and all six are evaluated on the held-out test set with learning curves, confusion matrices, classification reports, and a side-by-side results table. For extra credit, the complete experiment is repeated on [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) converted to grayscale, and the two datasets are compared.

## Results at a glance

Test-set results from the saved run (seed 42, CPU). Each model trained until validation loss stopped improving for 3 epochs.

| Model | Fashion MNIST accuracy | Fashion MNIST loss | CIFAR-10 (gray) accuracy | CIFAR-10 (gray) loss |
|---|---|---|---|---|
| Shallow · ReLU | 87.27% | 0.3654 | 38.34% | 1.7468 |
| Shallow · Sigmoid | 88.08% | **0.3404** | **41.12%** | **1.6834** |
| Shallow · Tanh | 87.78% | 0.3544 | 37.18% | 1.7760 |
| Deep · ReLU | 86.58% | 0.3659 | 37.51% | 1.7660 |
| Deep · Sigmoid | **88.21%** | 0.3426 | 40.53% | 1.6969 |
| Deep · Tanh | 87.46% | 0.3649 | 33.39% | 1.8637 |

Sigmoid was the best activation in both templates on both datasets, contrary to the usual expectation that ReLU wins, and the deeper template did not outperform the shallow one. The notebook's reflection explains why (Adam's adaptive step sizes, how early stopping on validation loss interacts with fast-learning activations, and initialization) and discusses how much of the Fashion MNIST spread is within test-set noise. The same networks drop from about 88% to about 41% on CIFAR-10, which shows how much dense networks depend on clean, centered images.

## Repository contents

| Path | Purpose |
|---|---|
| `project1_dense_networks.ipynb` | The entire project: code, charts, explanations, and reflection. Saved with every cell already executed. |
| `requirements.yml` | Anaconda environment definition for running the notebook locally. |
| `data/` | Dataset cache. Keras downloads both datasets here on the first run; the contents are excluded from Git (see `data/README.md`). |
| `.gitignore` | Keeps downloaded datasets, checkpoints, and local environment files out of the repository. |

All helper functions live inside the notebook rather than in separate `.py` files. Because the repository is private, a notebook opened in Colab from GitHub cannot import sibling files without an authenticated clone, so keeping everything in one file is what lets the Colab badge work for anyone with access.

## Run it in Google Colab (no installation)

1. Click the **Open in Colab** badge. Because the repository is private, the first time Colab asks for GitHub authorization: sign in, tick **Include private repos**, and approve. Anyone opening the notebook needs collaborator access to the repository and must do the same.
2. Optional: **Runtime → Change runtime type → T4 GPU**. Not required; these are small networks and the full notebook runs on a CPU runtime.
3. **Runtime → Run all.** Colab already includes every library the notebook uses. The first run downloads about 200 MB of data.
4. To save a re-executed copy back to GitHub: **File → Save a copy in GitHub**, choose this repository and the `main` branch, and untick **Include a link to Colab** (the notebook already has a badge).

## Run it locally

Requirements: Git, Python 3.12 (TensorFlow 2.18 does not support 3.13 or newer), about 2 GB of free disk space, and 4 GB of free memory. Pick one of the two setups below.

### Option A: Anaconda

Requires [Anaconda or Miniconda](https://docs.anaconda.com/miniconda/).

```bash
git clone https://github.com/YOUR-GITHUB-USERNAME/YOUR-REPO-NAME.git
cd YOUR-REPO-NAME
conda env create -f requirements.yml
conda activate csb410-project1
jupyter lab project1_dense_networks.ipynb
```

### Option B: venv + pip

```bash
git clone https://github.com/YOUR-GITHUB-USERNAME/YOUR-REPO-NAME.git
cd YOUR-REPO-NAME
python -m venv .venv
.venv\Scripts\activate          # Windows (PowerShell or cmd)
source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
jupyter lab project1_dense_networks.ipynb
```

Then choose **Run → Run All Cells**. The first run needs an internet connection to download the datasets into `data/`; later runs work offline.

Notes:

- **GPU (optional).** On Linux with an NVIDIA GPU, run `pip install "tensorflow[and-cuda]"` inside the activated environment. On Windows, TensorFlow supports GPUs only through WSL2; the CPU version installed by default works everywhere and is fast enough for this project.
- **Download errors** (common behind school or corporate firewalls): re-run the failed cell once you have a connection. If a download was interrupted, delete the partial folder inside `data/keras/datasets/` and run again.
- **Updating the environment** after editing `requirements.yml`: `conda env update -f requirements.yml --prune`.

## Reproducibility

The first code cells set a random seed of 42 for Python's `random` module, NumPy, and TensorFlow/Keras, enable TensorFlow's deterministic operations, and re-apply the seed immediately before each model is built, so every model starts from identical conditions. Re-running the notebook on the same hardware and library versions reproduces the saved results exactly. On different hardware (for example a Colab GPU instead of a CPU), results can differ in the third or fourth decimal place because floating-point operations run in a different order.

## Submission checklist

- [ ] Repository visibility is **Private** (Settings → General → Danger Zone → Change visibility).
- [ ] The professor and TAs are added as collaborators (Settings → Collaborators), using the usernames from the Canvas Reference Information module.
- [ ] `YOUR-GITHUB-USERNAME/YOUR-REPO-NAME` is replaced everywhere (see the note at the top) and the badge opens the notebook.
- [ ] The notebook is committed **with its outputs** (it is saved fully executed; if you re-run it, save it again before committing).
- [ ] The repository URL is submitted on Canvas.
