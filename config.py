from pathlib import Path
import torch

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = (
    BASE_DIR
    / "5_HCS_Data"
    / "preprocessed_seed0"
    / "quantile_seed0.npz"
)

RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

SEED = 0

NOISE_RATE = 0.40
ALPHA = 0.80

BATCH_SIZE = 512
EPOCHS = 20
LEARNING_RATE = 0.001

HIDDEN_1 = 128
HIDDEN_2 = 64
DROPOUT = 0.1

NUM_CLASSES = 19

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)