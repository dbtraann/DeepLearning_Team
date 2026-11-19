from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

# ham Gaussian 2D
MU = [0.0, 0.0]
COV = [[0.3, -0.5],
       [-0.5, 2.0]]
X1_RANGE = (-2.0, 2.0)
X2_RANGE = (-4.0, 4.0)

# du lieu
N_TRAIN_POOL = 2000
N_VALID = 200
N_TEST = 100
DATA_SEED = 42

# cau hinh baseline
BASELINE = {
    "n_train": 2000,
    "hidden_sizes": [10],
    "activation": "tanh",
    "optimizer": "adam",
    "lr": 1e-2,
    "batch_size": 64,
    "max_epochs": 2000,
    "patience": 100,
}

SEEDS = [0, 1, 2]
