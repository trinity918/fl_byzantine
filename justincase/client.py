import copy
import random
import time

import numpy as np
import torch

from attacks import ATTACKS

from config import (
    NETWORK_SIMULATION,
    MIN_LATENCY,
    MAX_LATENCY,
    DROP_PROB,
    LOCAL_EPOCHS,
    LOCAL_LR,
)

from model import (
    Net,
    DEVICE,
    train_local,
    model_to_vector,
)

# =========================================================
# EEG FEDERATED CLIENT
# =========================================================

class FederatedClient:

    """
    Federated EEG Client

    Each client represents:
        one EEG subject/device

    Responsibilities:
    - local EEG training
    - Byzantine behavior
    - update generation
    - telemetry reporting
    """

    def __init__(
        self,
        client_id,
        train_loader,
        byzantine=False,
        attack_name="none"
    ):

        self.client_id = client_id

        self.subject_id = client_id + 1

        self.name = (
            f"Subject-{self.subject_id}"
            + (" [BYZANTINE]" if byzantine else "")
        )

        self.byzantine = byzantine

        self.attack_name = attack_name

        self.train_loader = train_loader

        self.net = Net().to(DEVICE)

    # =====================================================
    # SYNC FROM GLOBAL
    # =====================================================

    def sync_from_global(
        self,
        global_model
    ):

        self.net.load_state_dict(
            global_model.state_dict()
        )

    # =====================================================
    # UPDATE STATISTICS
    # =====================================================

    def compute_update_statistics(
    self,
    delta
    ):

        l2_norm = np.linalg.norm(delta)

        mean = np.mean(delta)

        std = np.std(delta)

        max_val = np.max(delta)

        min_val = np.min(delta)

        sparsity = np.mean(
            np.abs(delta) < 1e-6
        )

        sign_ratio = np.mean(
            delta > 0
        )

        energy = np.sum(
            delta ** 2
        )

        return {

            "l2_norm": float(l2_norm),

            "mean": float(mean),

            "std": float(std),

            "max": float(max_val),

            "min": float(min_val),

            "sparsity": float(sparsity),

            "sign_ratio": float(sign_ratio),

            "energy": float(energy),
        }

    # =====================================================
    # LOCAL TRAINING + UPDATE
    # =====================================================

    def local_train_and_update(
        self,
        global_model
    ):

        """
        Performs:

        global sync
            ↓
        local EEG training
            ↓
        Byzantine attack (optional)
            ↓
        update statistics
            ↓
        returns model delta
        """

        # -------------------------------------------------
        # NETWORK SIMULATION
        # -------------------------------------------------

        if NETWORK_SIMULATION:

            latency = random.uniform(
                MIN_LATENCY,
                MAX_LATENCY
            )

            time.sleep(latency)

        # -------------------------------------------------
        # RANDOM CLIENT DROPOUT
        # -------------------------------------------------

        if random.random() < DROP_PROB:

            print(
                f"⚠ {self.name} dropped out"
            )

            return None

        # -------------------------------------------------
        # GLOBAL MODEL SYNC
        # -------------------------------------------------

        self.sync_from_global(global_model)

        # -------------------------------------------------
        # SAVE BASE MODEL VECTOR
        # -------------------------------------------------

        base_vector = model_to_vector(
            self.net
        )

        # -------------------------------------------------
        # LOCAL TRAINING
        # -------------------------------------------------

        start = time.time()

        train_local(
            self.net,
            self.train_loader,
            epochs=LOCAL_EPOCHS,
            lr=LOCAL_LR
        )

        train_time = (
            time.time() - start
        )

        # -------------------------------------------------
        # UPDATED MODEL VECTOR
        # -------------------------------------------------

        updated_vector = model_to_vector(
            self.net
        )

        # -------------------------------------------------
        # MODEL DELTA
        # -------------------------------------------------

        delta = (
            updated_vector - base_vector
        )

        # -------------------------------------------------
        # GRADIENT CLIPPING
        # Helps stabilize FL
        # -------------------------------------------------

        delta = np.clip(
            delta,
            -5.0,
            5.0
        )

        # -------------------------------------------------
        # UPDATE STATISTICS
        # -------------------------------------------------

        stats = self.compute_update_statistics(
            delta
        )

        # -------------------------------------------------
        # BYZANTINE ATTACK
        # -------------------------------------------------

        attack = "none"

        if self.byzantine:

            attack = self.attack_name

            delta = ATTACKS[attack](delta)

            print(
                f"⚠ Byzantine attack on "
                f"{self.name}: {attack}"
            )

        # -------------------------------------------------
        # FINAL RETURN
        # -------------------------------------------------

        return {

            "client_id": self.client_id,

            "subject_id": self.subject_id,

            "name": self.name,

            "delta": delta.astype(np.float64),

            "train_time": float(train_time),

            "attack": attack,

            "byzantine": self.byzantine,

            "stats": stats,
        }