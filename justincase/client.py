import copy
import random
import time

import numpy as np

from attacks import ATTACKS
from config import (
    NETWORK_SIMULATION,
    MIN_LATENCY,
    MAX_LATENCY,
    DROP_PROB,
)
from model import (
    Net,
    DEVICE,
    train_local,
    model_to_vector,
)


class FederatedClient:
    def __init__(self, client_id, train_loader, byzantine=False, attack_name="none"):
        self.client_id = client_id
        self.name = f"Client-{client_id}" + (" [BYZANTINE]" if byzantine else "")
        self.byzantine = byzantine
        self.attack_name = attack_name
        self.train_loader = train_loader
        self.net = Net().to(DEVICE)

    def sync_from_global(self, global_model):
        self.net.load_state_dict(global_model.state_dict())

    def local_train_and_update(self, global_model, epochs=1, lr=0.01):
        """
        Returns:
            {
              "name": str,
              "delta": np.ndarray,
              "train_time": float,
              "attack": str,
              "byzantine": bool,
            }
        or None if dropped out.
        """
        if NETWORK_SIMULATION:
            time.sleep(random.uniform(MIN_LATENCY, MAX_LATENCY))

        if random.random() < DROP_PROB:
            print(f"⚠ {self.name} dropped out this round")
            return None

        self.sync_from_global(global_model)

        base_vector = model_to_vector(self.net)

        start = time.time()
        train_local(self.net, self.train_loader, epochs=epochs, lr=lr)
        train_time = time.time() - start

        updated_vector = model_to_vector(self.net)
        delta = updated_vector - base_vector

        attack = "none"
        if self.byzantine:
            attack = self.attack_name
            delta = ATTACKS[attack](delta)
            print(f"⚠ Byzantine attack applied on {self.name}: {attack}")

        return {
            "name": self.name,
            "delta": delta.astype(np.float64),
            "train_time": train_time,
            "attack": attack,
            "byzantine": self.byzantine,
        }