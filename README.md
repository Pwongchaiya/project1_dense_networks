# CSB 410 Deep Learning — Project 1: Image Classification with Dense Neural Networks

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Pwongchaiya/project1_dense_networks/blob/initial-project/project1_dense_networks.ipynb#scrollTo=a61bc29f)

This project trains and compares six fully connected (dense) neural networks on the [Fashion MNIST](https://github.com/zalandoresearch/fashion-mnist) clothing-image dataset using Keras: two architecture templates (shallow and deep) crossed with three hidden-layer activation functions (ReLU, Sigmoid, Tanh). Each model trains until its validation loss stops improving (early stopping), and all six are evaluated on the held-out test set with learning curves, confusion matrices, classification reports, and a side-by-side results table. The notebook holds the explanations, short call cells, and saved outputs; all of the logic lives in the `src/` package.

## Results at a glance

Test-set results from the saved run (seed 42). Each model trained until validation loss stopped improving for 3 epochs, except Shallow · Sigmoid, which reached the 50-epoch cap.

| Model | Hidden layers | Test accuracy | Test loss |
|---|---|---|---|
| Shallow · ReLU | 128 → 64 | 87.94% | 0.3370 |
| Shallow · Sigmoid | 128 → 64 | 88.23% | 0.3301 |
| Shallow · Tanh | 128 → 64 | 87.41% | 0.3566 |
| Deep · ReLU | 256 → 128 → 64 | **88.62%** | **0.3227** |
| Deep · Sigmoid | 256 → 128 → 64 | 88.38% | 0.3325 |
| Deep · Tanh | 256 → 128 → 64 | 86.86% | 0.3718 |

Deep · ReLU performed best, with the highest test accuracy, the lowest test loss, and the highest macro F1 (0.886). Sigmoid edged out ReLU in the shallow template, and Tanh ranked last in both templates. All six models fall within 1.8 percentage points of each other in a single run, so the ranking is suggestive rather than conclusive. No model solved the hardest class: Shirt F1 stayed between 0.67 and 0.69, mostly because shirts were confused with T-shirts, pullovers, and coats. The notebook's reflection (section 9) discusses why, how the models could be improved, and the ethical risks of systems like this one.

## Project structure

```
project1_dense_networks/
├── project1_dense_networks.ipynb   # Explanations, call cells, charts, and reflection; saved fully executed
├── src/                            # All logic, imported by the notebook
│   ├── configurations/             # Fixed settings (seed, epoch cap, layer sizes) and the dataclasses passed between steps
│   ├── data/                       # Dataset loading, class-distribution and sample-image plots
│   ├── model/                      # Model building, training with early stopping, test-set evaluation
│   └── utils/                      # Random seeding, image preprocessing, results table and charts
├── tests/                          # pytest checks for model building, training, and evaluation
├── data/                           
├── requirements.yml                # Anaconda environment
├── requirements.txt                # The same libraries for pip
└── .gitignore                      # Keeps datasets, checkpoints, and local environments out of Git
```

The notebook imports everything it runs from `src/`. Because the repository is private, Colab can only reach `src/` through an authenticated clone, which the notebook's first code cell performs (see below). Keras downloads Fashion MNIST (about 30 MB) to its default cache, `~/.keras/datasets/`, on the first run.

## Run it in Google Colab (no installation)

1. Click the **Open in Colab** badge. Because the repository is private, the first time Colab asks for GitHub authorization: sign in, tick **Include private repos**, and approve. Anyone opening the notebook needs collaborator access to the repository.
2. Add a GitHub token so the notebook can clone `src/`: open **Secrets** (the key icon in the left sidebar), add a secret named `GITHUB_TOKEN` containing a personal access token that can read this repository, and turn on **Notebook access**.
3. **Runtime → Run all.** The first code cell clones the repository into `repo/` and switches into it. Colab already includes every library the notebook uses, and a CPU runtime is enough; a GPU is not needed.
4. To save a re-executed copy back to GitHub: **File → Save a copy in GitHub**, choose this repository and the `main` branch, and untick **Include a link to Colab** (the notebook already has a badge).

## Run it locally

Requirements: Git, Python 3.12 (TensorFlow 2.18 does not support 3.13 or newer), about 2 GB of free disk space, and 4 GB of free memory. Pick one of the two setups below.

### Option A: Anaconda

Requires [Anaconda or Miniconda](https://docs.anaconda.com/miniconda/).

```bash
git clone https://github.com/pwongchaiya/project1_dense_networks.git
cd project1_dense_networks
conda env create -f requirements.yml
conda activate csb410-project1
jupyter lab project1_dense_networks.ipynb
```

### Option B: venv + pip

```bash
git clone https://github.com/pwongchaiya/project1_dense_networks.git
cd project1_dense_networks
python -m venv .venv
.venv\Scripts\activate          # Windows (PowerShell or cmd)
source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
jupyter lab project1_dense_networks.ipynb
```

Then choose **Run → Run All Cells**. The first run needs an internet connection to download Fashion MNIST; later runs work offline.

### Run the tests

From the repository root, with the environment activated:

```bash
python -m pytest
```

Notes:

- **GPU (optional).** On Linux with an NVIDIA GPU, run `pip install "tensorflow[and-cuda]"` inside the activated environment. On Windows, TensorFlow supports GPUs only through WSL2; the CPU version installed by default works everywhere and is fast enough for this project.
- **Download errors** (common behind school or corporate firewalls): re-run the failed cell once you have a connection. If a download was interrupted, delete the partial files inside `~/.keras/datasets/` and run again.
- **Updating the environment** after editing `requirements.yml`: `conda env update -f requirements.yml --prune`.

## Reproducibility

Section 2 of the notebook calls `set_random_seeds(42)`, which seeds Python's `random` module, NumPy, and TensorFlow/Keras, before the data is loaded and before any model is built. The seed is set once, so the six models are built and trained in order from a single seeded random sequence: run the notebook top to bottom to reproduce the saved results. TensorFlow's deterministic mode is not enabled, so results on different hardware (for example a Colab GPU instead of a CPU) or library versions can differ slightly.

## Submission checklist

- [x] Repository visibility is **Private** (Settings → General → Danger Zone → Change visibility).
- [x] The professor and TAs are added as collaborators (Settings → Collaborators), using the usernames from the Canvas Reference Information module.
- [x] The notebook is committed **with its outputs** (it is saved fully executed; if you re-run it, save it again before committing).
- [x] The repository URL is submitted on Canvas.
