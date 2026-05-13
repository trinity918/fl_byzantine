import socket
import time
import random
import numpy as np
import torch

from justincase.network.protocol import (
    send_msg,
    recv_msg
)

from justincase.model import (
    Net,
    train_local,
    model_to_vector,
)

from justincase.attacks import ATTACKS

from justincase.data_utils import (
    build_client_loader
)

from justincase.config import *

# =========================================================
# SOCKET CONFIG
# =========================================================

HOST = "127.0.0.1"

PORT = 5000

# =========================================================
# EEG FEDERATED EDGE CLIENT
# =========================================================

class FLClient:

    """
    EEG Federated Edge Node
    """

    def __init__(self, client_id):

        self.client_id = client_id

        self.subject_id = client_id + 1

        self.name = (
            f"Subject-{self.subject_id}"
        )

        # -------------------------------------------------
        # MODEL
        # -------------------------------------------------

        self.net = Net()

        # -------------------------------------------------
        # EEG DATA LOADER
        # -------------------------------------------------

        print(
            f"[{self.name}] Loading EEG dataset..."
        )

        self.train_loader = build_client_loader(
            subject_id=self.subject_id,
            batch_size=BATCH_SIZE
        )

        print(
            f"[{self.name}] EEG dataset ready"
        )

        # -------------------------------------------------
        # BYZANTINE CONFIG
        # -------------------------------------------------

        self.byzantine = (
            self.client_id
            in BYZANTINE_CLIENT_IDS
        )

        self.attack_name = ATTACK_MAP.get(
            self.client_id,
            "sign_flip"
        )

        self.sock = None

    # =====================================================
    # UPDATE TELEMETRY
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

        sparsity = np.mean(delta == 0)

        sign_ratio = np.mean(delta > 0)

        energy = np.sum(delta ** 2)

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
    # CONNECT
    # =====================================================

    def connect(self):

        self.sock = socket.socket(
            socket.AF_INET,
            socket.SOCK_STREAM
        )

        self.sock.setsockopt(
            socket.SOL_SOCKET,
            socket.SO_REUSEADDR,
            1
        )

        connected = False

        while not connected:

            try:

                self.sock.connect(
                    (HOST, PORT)
                )

                connected = True

            except Exception:

                print(
                    f"[{self.name}] "
                    f"Waiting for server..."
                )

                time.sleep(2)

        send_msg(
            self.sock,
            {
                "type": "JOIN",
                "client": self.name
            }
        )

        print(
            f"[CONNECTED] {self.name}"
        )

        send_msg(
            self.sock,
            {
                "type": "READY",
                "client": self.name
            }
        )

        print(
            f"[READY] {self.name}"
        )

    # =====================================================
    # LOCAL TRAINING
    # =====================================================

    def local_training_cycle(self):

        # -------------------------------------------------
        # SAVE BASE MODEL
        # -------------------------------------------------

        base_vector = model_to_vector(
            self.net
        )

        # -------------------------------------------------
        # NETWORK LATENCY SIMULATION
        # -------------------------------------------------

        if NETWORK_SIMULATION:

            latency = random.uniform(
                MIN_LATENCY,
                MAX_LATENCY
            )

            time.sleep(latency)

        # -------------------------------------------------
        # CLIENT DROPOUT
        # -------------------------------------------------

        if random.random() < DROP_PROB:

            print(
                f"[{self.name}] DROPPED OUT"
            )

            return None

        # -------------------------------------------------
        # LOCAL EEG TRAINING
        # -------------------------------------------------

        print(
            f"[{self.name}] Training..."
        )

        start = time.time()

        train_local(
            self.net,
            self.train_loader,
            epochs=LOCAL_EPOCHS,
            lr=CLIENT_LR
        )

        train_time = (
            time.time() - start
        )

        print(
            f"[{self.name}] "
            f"Train Time: "
            f"{train_time:.2f}s"
        )

        # -------------------------------------------------
        # UPDATED MODEL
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
        # CLIPPING
        # -------------------------------------------------

        delta = np.clip(
            delta,
            -5.0,
            5.0
        )

        # -------------------------------------------------
        # TELEMETRY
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

            delta = ATTACKS[attack](
                delta
            )

            print(
                f"[{self.name}] "
                f"Byzantine Attack: "
                f"{attack}"
            )

        # -------------------------------------------------
        # RETURN UPDATE
        # -------------------------------------------------

        return {

            "name": self.name,

            "subject_id": self.subject_id,

            "client_id": self.client_id,

            "delta": delta.astype(np.float64),

            "train_time": float(train_time),

            "attack": attack,

            "byzantine": self.byzantine,

            "stats": stats,
        }

    # =====================================================
    # MAIN LOOP
    # =====================================================

    def run(self):

        while True:

            try:

                msg = recv_msg(
                    self.sock
                )

                if msg is None:

                    print(
                        f"[{self.name}] "
                        f"Disconnected"
                    )

                    break

                # -------------------------------------------------
                # STOP SIGNAL
                # -------------------------------------------------

                if msg["type"] == "STOP":

                    print(
                        f"[{self.name}] "
                        f"Training Complete"
                    )

                    break

                # -------------------------------------------------
                # GLOBAL MODEL RECEIVED
                # -------------------------------------------------

                if msg["type"] == "MODEL":

                    print(
                        f"\n[{self.name}] "
                        f"Received Global Model"
                    )

                    self.net.load_state_dict(
                        msg["data"]
                    )

                    # ---------------------------------------------
                    # ACKNOWLEDGEMENT
                    # ---------------------------------------------

                    send_msg(
                        self.sock,
                        {
                            "type": "MODEL_ACK",
                            "client": self.name
                        }
                    )

                    # ---------------------------------------------
                    # LOCAL TRAINING
                    # ---------------------------------------------

                    update = self.local_training_cycle()

                    # ---------------------------------------------
                    # DROPOUT CASE
                    # ---------------------------------------------

                    if update is None:

                        continue

                    # ---------------------------------------------
                    # SEND UPDATE
                    # ---------------------------------------------

                    send_msg(
                        self.sock,
                        {
                            "type": "UPDATE",
                            "data": update
                        }
                    )

                    print(
                        f"[{self.name}] "
                        f"Update Sent"
                    )

            except Exception as e:

                print(
                    f"[{self.name}] ERROR: {e}"
                )

                break

        try:
            self.sock.close()
        except:
            pass

# =========================================================
# ENTRYPOINT
# =========================================================

if __name__ == "__main__":

    import sys

    cid = int(
        sys.argv[1]
    ) if len(sys.argv) > 1 else 0

    client = FLClient(cid)

    client.connect()

    client.run()