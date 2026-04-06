import os

RANDOM_SEED = 42
DEV_FRACTION = 0.1
LABEL_NAMES = ["World", "Sports", "Business", "Sci/Tech"]
NUM_LABELS = 4

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
OUTPUTS_TMP_DIR = os.path.join(OUTPUTS_DIR, "_tmp")
GEN_DIR = os.path.join(PROJECT_ROOT, "report", "generated")
FIGURES_DIR = os.path.join(PROJECT_ROOT, "report", "figures")

N_MISCLASSIFIED_EXAMPLES = 20

MODEL_NAME = "roberta-base"
MAX_LENGTH = 256
LR = 2e-5
TRAIN_BATCH = 16
EVAL_BATCH = 32
NUM_EPOCHS = 3
WEIGHT_DECAY = 0.01

SEED = RANDOM_SEED

MASK_KEYWORDS = (
    "ibm",
    "microsoft",
    "google",
    "apple",
    "company",
    "corp",
    "inc",
    "stock",
    "nba",
    "nfl",
)
MASK_TOKEN = "[MASK]"
LENGTH_BINS = ((0, 20), (20, 50), (50, 10**9))
