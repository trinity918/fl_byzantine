import json
from pathlib import Path
import socket
import threading
import time
import numpy as np
import torch

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

from justincase.network.protocol import (
    send_msg,
    recv_msg
)

from justincase.model import (
    Net,
    apply_model_delta,
)

from justincase.byzantine import (
    ByzantineDefense
)

from justincase.crypto import (
    CKKSManager
)

from justincase.data_utils import (
    build_test_loader
)

from justincase.config import *

# =========================================================
# SOCKET CONFIG
# =========================================================

HOST = "127.0.0.1"

PORT = 5000

# =========================================================
# RSA-FL CONFIG
# =========================================================

RSA_FL = True

RSA_LAMBDA = 0.001

# =========================================================
# EEG FEDERATED SERVER
# =========================================================

class FLServer:

    """
    Distributed EEG Federated Learning Server
    """

    def __init__(self):

        # -------------------------------------------------
        # GLOBAL MODEL
        # -------------------------------------------------

        self.global_model = Net()

        self.test_loader = build_test_loader()

        # -------------------------------------------------
        # METRICS STORAGE
        # -------------------------------------------------

        self.metrics_history = []

        self.metrics_file = Path(
            "justincase/results/metrics.json"
        )

        self.metrics_file.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        # -------------------------------------------------
        # CLIENT MANAGEMENT
        # -------------------------------------------------

        self.clients = []

        self.client_names = {}

        self.client_updates = []

        self.ready_clients = set()

        self.model_acks = set()

        # -------------------------------------------------
        # DEFENSE
        # -------------------------------------------------

        self.defense = ByzantineDefense(
            f=MAX_BYZANTINE
        )

        # -------------------------------------------------
        # CKKS
        # -------------------------------------------------

        self.crypto = CKKSManager(
            chunk_size=CKKS_CHUNK_SIZE
        )

        # -------------------------------------------------
        # THREAD SAFETY
        # -------------------------------------------------

        self.lock = threading.Lock()

        # -------------------------------------------------
        # TRUST
        # -------------------------------------------------

        self.client_trust = {}

    # =====================================================
    # REMOVE CLIENT
    # =====================================================

    def remove_client(self, conn):

        with self.lock:

            if conn in self.clients:

                name = self.client_names.get(
                    conn,
                    "Unknown"
                )

                print(
                    f"[DISCONNECTED] {name}"
                )

                self.clients.remove(conn)

                if conn in self.client_names:
                    del self.client_names[conn]

                if conn in self.ready_clients:
                    self.ready_clients.remove(conn)

        try:
            conn.close()
        except:
            pass

    # =====================================================
    # CLIENT THREAD
    # =====================================================

    def handle_client(
        self,
        conn,
        addr
    ):

        print(
            f"[CONNECTED] {addr}"
        )

        while True:

            try:

                msg = recv_msg(conn)

                if msg is None:

                    break

                # -----------------------------------------
                # JOIN
                # -----------------------------------------

                if msg["type"] == "JOIN":

                    with self.lock:

                        if conn not in self.clients:

                            self.clients.append(conn)

                        self.client_names[
                            conn
                        ] = msg["client"]

                        self.client_trust[
                            msg["client"]
                        ] = 1.0

                    print(
                        f"JOINED: "
                        f"{msg['client']}"
                    )

                # -----------------------------------------
                # READY
                # -----------------------------------------

                elif msg["type"] == "READY":

                    with self.lock:

                        self.ready_clients.add(conn)

                    print(
                        f"READY: "
                        f"{msg['client']}"
                    )

                # -----------------------------------------
                # MODEL ACK
                # -----------------------------------------

                elif msg["type"] == "MODEL_ACK":

                    with self.lock:

                        self.model_acks.add(
                            msg["client"]
                        )

                    print(
                        f"ACK: "
                        f"{msg['client']}"
                    )

                # -----------------------------------------
                # UPDATE
                # -----------------------------------------

                elif msg["type"] == "UPDATE":

                    with self.lock:

                        self.client_updates.append(
                            msg["data"]
                        )

                    print(
                        f"UPDATE: "
                        f"{msg['data']['name']}"
                    )

            except Exception as e:

                print(
                    f"[ERROR] {addr}: {e}"
                )

                break

        self.remove_client(conn)

    # =====================================================
    # ACCEPT CLIENTS
    # =====================================================

    def accept_clients(
        self,
        server
    ):

        while True:

            try:

                conn, addr = server.accept()

                threading.Thread(
                    target=self.handle_client,
                    args=(conn, addr),
                    daemon=True
                ).start()

            except Exception as e:

                print(
                    f"[ACCEPT ERROR] {e}"
                )

    # =====================================================
    # BROADCAST MODEL
    # =====================================================

    def broadcast_model(self):

        dead_clients = []

        for c in self.clients:

            try:

                send_msg(
                    c,
                    {
                        "type": "MODEL",
                        "data": self.global_model.state_dict()
                    }
                )

            except:

                dead_clients.append(c)

        for c in dead_clients:

            self.remove_client(c)

    # =====================================================
    # EEG EVALUATION
    # =====================================================

    def evaluate_global_model(self):

        self.global_model.eval()

        y_true = []

        y_pred = []

        with torch.no_grad():

            for signals, labels in self.test_loader:

                signals = signals.to(DEVICE)

                outputs = self.global_model(signals)

                preds = torch.argmax(
                    outputs,
                    dim=1
                ).cpu().numpy()

                y_pred.extend(preds)

                y_true.extend(
                    labels.numpy()
                )

        accuracy = accuracy_score(
            y_true,
            y_pred
        )

        precision = precision_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        )

        recall = recall_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        )

        f1 = f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        )

        print("\n[EEG Evaluation]")

        print(
            f"Accuracy : {accuracy:.4f}"
        )

        print(
            f"Precision: {precision:.4f}"
        )

        print(
            f"Recall   : {recall:.4f}"
        )

        print(
            f"F1 Score : {f1:.4f}"
        )

        print("\nClassification Report")

        print(
            classification_report(
                y_true,
                y_pred,
                zero_division=0
            )
        )

        return {

            "accuracy": float(accuracy),

            "precision": float(precision),

            "recall": float(recall),

            "f1_score": float(f1)
        }

    # =====================================================
    # TELEMETRY ANALYSIS
    # =====================================================

    def analyze_telemetry(
        self,
        updates
    ):

        print(
            "\n[Telemetry Analysis]"
        )

        suspicious = []

        for u in updates:

            stats = u["stats"]

            name = u["name"]

            print(
                f"{name} | "
                f"L2={stats['l2_norm']:.2f} | "
                f"STD={stats['std']:.6f} | "
                f"Sparsity={stats['sparsity']:.4f}"
            )

            anomaly_score = 0

            if stats["l2_norm"] > 300:
                anomaly_score += 1

            if stats["std"] > 5:
                anomaly_score += 1

            if stats["sparsity"] > 0.95:
                anomaly_score += 1

            if anomaly_score >= 2:

                suspicious.append(name)

                self.client_trust[name] *= 0.9

            else:

                self.client_trust[name] *= 1.01

                self.client_trust[name] = min(
                    1.0,
                    self.client_trust[name]
                )

        if suspicious:

            print(
                "\n⚠ Suspicious Clients:"
            )

            for s in suspicious:

                print(f" - {s}")

    # =====================================================
    # START SERVER
    # =====================================================

    def start(self):

        server = socket.socket(
            socket.AF_INET,
            socket.SOCK_STREAM
        )

        server.setsockopt(
            socket.SOL_SOCKET,
            socket.SO_REUSEADDR,
            1
        )

        server.bind(
            (HOST, PORT)
        )

        server.listen()

        print(
            f"[SERVER STARTED] "
            f"{HOST}:{PORT}"
        )

        threading.Thread(
            target=self.accept_clients,
            args=(server,),
            daemon=True
        ).start()

        print(
            "\nWaiting for EEG clients...\n"
        )

        while len(self.ready_clients) < NUM_CLIENTS:

            print(
                f"READY: "
                f"{len(self.ready_clients)}/"
                f"{NUM_CLIENTS}"
            )

            time.sleep(1)

        print(
            "\nAll EEG clients connected\n"
        )

        self.run_training()

    # =====================================================
    # TRAINING LOOP
    # =====================================================

    def run_training(self):

        for rnd in range(ROUNDS):

            print("\n" + "=" * 70)

            print(
                f"ROUND {rnd+1}"
            )

            print("=" * 70)

            round_start = time.time()

            self.client_updates = []

            self.model_acks = set()

            # =================================================
            # BROADCAST MODEL
            # =================================================

            print(
                "\nBroadcasting global model..."
            )

            self.broadcast_model()

            # =================================================
            # WAIT FOR ACKS
            # =================================================

            ack_timeout = 60

            ack_start = time.time()

            while len(self.model_acks) < len(self.clients):

                print(
                    f"ACKS: "
                    f"{len(self.model_acks)}/"
                    f"{len(self.clients)}"
                )

                if time.time() - ack_start > ack_timeout:

                    print(
                        "ACK timeout reached"
                    )

                    break

                time.sleep(1)

            # =================================================
            # WAIT FOR UPDATES
            # =================================================

            update_timeout = 120

            update_start = time.time()

            while len(self.client_updates) < len(self.clients):

                print(
                    f"UPDATES: "
                    f"{len(self.client_updates)}/"
                    f"{len(self.clients)}"
                )

                if (
                    time.time() - update_start
                    > update_timeout
                ):

                    print(
                        "Update timeout reached"
                    )

                    break

                time.sleep(1)

            print(
                "All updates received"
            )

            # =================================================
            # TELEMETRY
            # =================================================

            self.analyze_telemetry(
                self.client_updates
            )

            # =================================================
            # KRUM
            # =================================================

            print(
                "\n[Krum Defense]"
            )

            deltas = [

                u["delta"]

                for u in self.client_updates
            ]

            names = [

                u["name"]

                for u in self.client_updates
            ]

            _, scores = self.defense.krum(
                deltas,
                names
            )

            self.defense.print_scores(
                scores
            )

            selected_idx = [

                idx

                for _, idx, _
                in sorted(scores)[:TOP_K]
            ]

            selected_updates = [

                self.client_updates[i]

                for i in selected_idx
            ]

            selected_deltas = [

                u["delta"]

                for u in selected_updates
            ]

            # =================================================
            # PLAINTEXT MEAN
            # =================================================

            plaintext_mean = np.mean(
                selected_deltas,
                axis=0
            )

            # =================================================
            # CKKS
            # =================================================

            print(
                "\n[CKKS Aggregation]"
            )

            encrypted = []

            total_enc_time = 0

            for d in selected_deltas:

                ctxt, _, enc_time = \
                    self.crypto.encrypt_vector(d)

                encrypted.append(ctxt)

                total_enc_time += enc_time

            agg_ctxt, agg_time = \
                self.crypto.aggregate_encrypted_vectors(
                    encrypted
                )

            decrypted_sum, dec_time = \
                self.crypto.decrypt_vector(
                    agg_ctxt,
                    len(plaintext_mean)
                )

            decrypted_mean = (
                decrypted_sum / len(selected_deltas)
            )

            # =================================================
            # VALIDATION
            # =================================================

            valid = np.allclose(
                plaintext_mean,
                decrypted_mean,
                atol=1e-2
            )

            print(
                f"CKKS Validation: {valid}"
            )

            # =================================================
            # RSA-FL ROBUST OPTIMIZATION
            # =================================================

            if RSA_FL:

                print(
                    "\n[RSA-FL Robust Optimization]"
                )

                rsa_delta = (
                    decrypted_mean
                    - RSA_LAMBDA
                    * np.sign(decrypted_mean)
                )

            else:

                rsa_delta = decrypted_mean

            # =================================================
            # UPDATE MODEL
            # =================================================

            apply_model_delta(
                self.global_model,
                rsa_delta
            )

            # =================================================
            # EVALUATION
            # =================================================

            eval_metrics = self.evaluate_global_model()

            # =================================================
            # SUMMARY
            # =================================================

            round_time = (
                time.time() - round_start
            )

            print("\n[Round Summary]")

            print(
                f"Round Time: "
                f"{round_time:.2f}s"
            )

            print(
                f"Encryption Time: "
                f"{total_enc_time:.2f}s"
            )

            print(
                f"Aggregation Time: "
                f"{agg_time:.2f}s"
            )

            print(
                f"Decryption Time: "
                f"{dec_time:.2f}s"
            )

            # =================================================
            # SAVE METRICS
            # =================================================

            round_metrics = {

                "round": rnd + 1,

                "accuracy": eval_metrics["accuracy"],

                "precision": eval_metrics["precision"],

                "recall": eval_metrics["recall"],

                "f1_score": eval_metrics["f1_score"],

                "round_time": float(round_time),

                "encryption_time": float(total_enc_time),

                "aggregation_time": float(agg_time),

                "decryption_time": float(dec_time)
            }

            self.metrics_history.append(
                round_metrics
            )

            with open(
                self.metrics_file,
                "w"
            ) as f:

                json.dump(
                    self.metrics_history,
                    f,
                    indent=4
                )

            print(
                f"\n✓ Metrics saved to "
                f"{self.metrics_file}"
            )

        print("\n" + "=" * 70)

        print(
            "EEG Federated Training Complete"
        )

        print("=" * 70)

        # =================================================
        # STOP CLIENTS
        # =================================================

        for c in self.clients:

            try:

                send_msg(
                    c,
                    {
                        "type": "STOP"
                    }
                )

                c.close()

            except:
                pass

        print("\nAll clients terminated")

# =========================================================
# ENTRYPOINT
# =========================================================

if __name__ == "__main__":

    server = FLServer()

    server.start()