from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"

# --------------------------
# Federated Learning Setup
# --------------------------
SEED = 42
NUM_CLIENTS = 5
ROUNDS = 3
LOCAL_EPOCHS = 1
BATCH_SIZE = 64
TEST_BATCH_SIZE = 128
CLIENT_LR = 0.01
SERVER_LR = 1.0
CLIENT_FRACTION = 1.0  # use all clients each round for now

# --------------------------
# Non-IID Partitioning
# --------------------------
IID_ALPHA = 0.5  # lower => more non-IID

# --------------------------
# Byzantine Setup
# --------------------------
BYZANTINE_CLIENT_IDS = [7, 8]
MAX_BYZANTINE = 1
TOP_K = 5

ATTACK_MAP = {
    7: "sign_flip",
    8: "random_noise",
}

# --------------------------
# Network Simulation
# --------------------------
NETWORK_SIMULATION = True
MIN_LATENCY = 0.00
MAX_LATENCY = 0.20
DROP_PROB = 0.00  # set >0 later to simulate client dropout

# --------------------------
# CKKS / TenSEAL
# --------------------------
CKKS_POLY_MODULUS_DEGREE = 8192
CKKS_COEFF_MOD_BIT_SIZES = [60, 40, 40, 60]
CKKS_SCALE = 2**40

# CKKS slot count is ~ poly_modulus_degree / 2
# Keep chunk size safely below this
CKKS_CHUNK_SIZE = 3900

# --------------------------
# Data / Output
# --------------------------
MNIST_PATH = str(DATA_DIR)