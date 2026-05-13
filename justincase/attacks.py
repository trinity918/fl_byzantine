import numpy as np


# =========================================================
# BASIC ATTACKS
# =========================================================

def sign_flip(
    update,
    scale=5.0
):

    return -scale * update


def random_noise(
    update,
    std=0.5
):

    noise = np.random.normal(
        0,
        std,
        size=update.shape
    )

    return update + noise


def zero_gradient(
    update
):

    return np.zeros_like(update)


def gaussian_attack(
    update,
    mean=0.0,
    std=1.0
):

    return np.random.normal(
        mean,
        std,
        size=update.shape
    )


def scaling_attack(
    update,
    scale=10.0
):

    return scale * update


def model_replacement_attack(
    update,
    scale=20.0
):

    return -scale * update


# =========================================================
# STEALTH ATTACKS
# =========================================================

def stealth_sign_flip(
    update,
    scale=1.5
):

    """
    Smaller norm
    harder to detect
    """

    return -scale * update


def sparse_poisoning_attack(
    update,
    fraction=0.05,
    scale=20.0
):

    """
    Poison only subset
    of dimensions.
    """

    poisoned = update.copy()

    n = len(update)

    k = int(fraction * n)

    idx = np.random.choice(
        n,
        k,
        replace=False
    )

    poisoned[idx] *= -scale

    return poisoned


def drift_attack(
    update,
    round_num=1,
    max_scale=10.0
):

    """
    Gradually increases poisoning
    across rounds.
    """

    scale = min(
        1.0 + round_num * 0.5,
        max_scale
    )

    return scale * update


# =========================================================
# CAMOUFLAGE ATTACK
# =========================================================

def camouflage_attack(
    update,
    noise_std=0.01
):

    """
    Mimics honest updates
    while subtly poisoning.
    """

    poisoned = -1.2 * update

    noise = np.random.normal(
        0,
        noise_std,
        size=update.shape
    )

    return poisoned + noise


# =========================================================
# TEMPORAL EEG ATTACK
# =========================================================

def eeg_temporal_attack(
    update,
    drift_strength=0.1
):

    """
    Simulates gradual EEG drift.
    """

    drift = np.sin(
        np.linspace(
            0,
            np.pi,
            len(update)
        )
    )

    drift *= drift_strength

    return update + drift


# =========================================================
# COLLUSION ATTACK
# =========================================================

def collusion_attack(
    update,
    shared_direction=None,
    scale=5.0
):

    """
    Multiple Byzantine clients
    share same malicious direction.
    """

    if shared_direction is None:

        shared_direction = np.ones_like(
            update
        )

    return update + scale * shared_direction


# =========================================================
# SIGN CAMOUFLAGE
# =========================================================

def sign_camouflage_attack(
    update,
    flip_fraction=0.10
):

    """
    Flip only small subset
    of signs.
    """

    poisoned = update.copy()

    n = len(update)

    k = int(flip_fraction * n)

    idx = np.random.choice(
        n,
        k,
        replace=False
    )

    poisoned[idx] *= -1

    return poisoned


# =========================================================
# ADAPTIVE ATTACK
# =========================================================

def adaptive_attack(
    update,
    trust_score=1.0
):

    """
    Becomes stealthier when trust drops.
    """

    if trust_score > 0.8:

        return scaling_attack(
            update,
            scale=5
        )

    elif trust_score > 0.5:

        return stealth_sign_flip(
            update,
            scale=1.5
        )

    else:

        return camouflage_attack(
            update
        )


# =========================================================
# ATTACK REGISTRY
# =========================================================

ATTACKS = {

    # baseline
    "sign_flip": sign_flip,
    "random_noise": random_noise,
    "zero": zero_gradient,
    "gaussian": gaussian_attack,
    "scaling": scaling_attack,
    "model_replacement": model_replacement_attack,

    # advanced
    "stealth_sign_flip": stealth_sign_flip,
    "sparse_poisoning": sparse_poisoning_attack,
    "drift": drift_attack,
    "camouflage": camouflage_attack,
    "eeg_temporal": eeg_temporal_attack,
    "collusion": collusion_attack,
    "sign_camouflage": sign_camouflage_attack,
    "adaptive": adaptive_attack,
}