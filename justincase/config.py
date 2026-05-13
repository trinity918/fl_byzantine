from pathlib import Path
import torch
import random
import numpy as np

# =========================================================
# BASE PATHS
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"

EEG_DATA_DIR = DATA_DIR / "eeg" / "raw"

RESULTS_DIR = BASE_DIR / "results"

LOG_DIR = BASE_DIR / "logs"

CHECKPOINT_DIR = BASE_DIR / "checkpoints"

# =========================================================
# GLOBAL REPRODUCIBILITY
# =========================================================

SEED = 42

random.seed(SEED)

np.random.seed(SEED)

torch.manual_seed(SEED)

if torch.cuda.is_available():

    torch.cuda.manual_seed_all(SEED)

# =========================================================
# DEVICE
# =========================================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

# =========================================================
# EXPERIMENT INFO
# =========================================================

EXPERIMENT_NAME = (
    "EEG_ByzSecureFL"
)

EXPERIMENT_DESCRIPTION = (
    "Adaptive Byzantine-Robust "
    "Privacy-Preserving "
    "Federated EEG Learning"
)

# =========================================================
# EEG DATASET CONFIG
# =========================================================

EEG_DATASET = "EEGMMIDB"

NUM_SUBJECTS = 10

EEG_CHANNELS = 64

EEG_CLASSES = 3

SAMPLING_RATE = 160

WINDOW_SIZE = 256

STEP_SIZE = 128

BANDPASS_LOW = 1.0

BANDPASS_HIGH = 40.0

NOTCH_FREQ = 60

# =========================================================
# FEDERATED LEARNING
# =========================================================

NUM_CLIENTS = 8

CLIENT_FRACTION = 1.0

ROUNDS = 25

LOCAL_EPOCHS = 3

# ---------------------------------------------------------
# FIXED
# ---------------------------------------------------------

CLIENT_LR = 1e-3

LOCAL_LR = CLIENT_LR

# ---------------------------------------------------------

BATCH_SIZE = 32

TEST_BATCH_SIZE = 64

SERVER_LR = 1.0

# =========================================================
# NON-IID CONFIG
# =========================================================

NONIID = True

DIRICHLET_ALPHA = 0.3

SUBJECT_WISE_FL = True

# =========================================================
# CLIENT HETEROGENEITY
# =========================================================

ENABLE_HETEROGENEITY = True

MIN_CLIENT_EPOCHS = 1

MAX_CLIENT_EPOCHS = 3

MIN_CLIENT_LATENCY = 0.01

MAX_CLIENT_LATENCY = 0.10

# =========================================================
# NETWORK SIMULATION
# =========================================================

# ---------------------------------------------------------
# FIXED
# ---------------------------------------------------------

NETWORK_SIMULATION = True

# ---------------------------------------------------------

MIN_LATENCY = 0.01

MAX_LATENCY = 0.10

DROP_PROB = 0.0

PACKET_LOSS_PROB = 0.0

ENABLE_STRAGGLERS = False

STRAGGLER_PROB = 0.0

# =========================================================
# BYZANTINE CONFIG
# =========================================================

MAX_BYZANTINE = 1

TOP_K = 6

BYZANTINE_CLIENT_IDS = [
    3,
    7
]

ATTACK_MAP = {

    3: "sign_flip",

    7: "scaling",
}

# =========================================================
# ATTACK SCHEDULING
# =========================================================

ENABLE_DYNAMIC_ATTACKS = True

ATTACK_START_ROUND = 2

ATTACK_END_ROUND = 5

ATTACK_STRENGTH = 3.0

# =========================================================
# TRUST + DEFENSE
# =========================================================

ENABLE_TRUST_SCORING = True

TRUST_THRESHOLD = 0.20

ENABLE_COSINE_FILTER = True

ENABLE_ANOMALY_DETECTION = True

ENABLE_MULTIKRUM = True

# =========================================================
# CKKS CONFIG
# =========================================================

CKKS_POLY_MODULUS_DEGREE = 8192

CKKS_COEFF_MOD_BIT_SIZES = [
    60,
    40,
    40,
    60
]

CKKS_SCALE = 2**40

CKKS_CHUNK_SIZE = 3000

ENABLE_ENCRYPTION = True

# =========================================================
# GRADIENT PROCESSING
# =========================================================

ENABLE_GRADIENT_CLIPPING = True

GRADIENT_CLIP_VALUE = 5.0

ENABLE_GRADIENT_NORMALIZATION = True

ENABLE_GRADIENT_COMPRESSION = False

# =========================================================
# TELEMETRY
# =========================================================

ENABLE_TELEMETRY = True

SAVE_CLIENT_STATS = True

SAVE_ROUND_STATS = True

SAVE_ATTACK_ANALYTICS = True

# =========================================================
# STREAMING EEG
# =========================================================

ENABLE_STREAMING = False

STREAM_BUFFER_SIZE = 1024

STREAM_OVERLAP = 128

# =========================================================
# CHECKPOINTING
# =========================================================

SAVE_CHECKPOINTS = True

CHECKPOINT_EVERY = 1

# =========================================================
# VISUALIZATION
# =========================================================

ENABLE_PLOTS = True

ENABLE_STREAMLIT = False

# =========================================================
# DEBUGGING
# =========================================================

DEBUG = False

VERBOSE = True