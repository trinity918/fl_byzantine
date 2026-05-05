import socket
import threading
import numpy as np
import time

from justincase.network.protocol import send_msg, recv_msg
from justincase.model import Net, apply_model_delta
from justincase.byzantine import ByzantineDefense
from justincase.crypto import CKKSManager
from justincase.config import *

HOST = "127.0.0.1"
PORT = 5000


class FLServer:
    def __init__(self):
        self.global_model = Net()

        self.clients = []
        self.client_updates = []
        self.ready_clients = set()
        self.model_acks = set()

        self.defense = ByzantineDefense(f=MAX_BYZANTINE)
        self.crypto = CKKSManager(chunk_size=CKKS_CHUNK_SIZE)

        self.lock = threading.Lock()

    def handle_client(self, conn, addr):
        print(f"[CONNECTED] {addr}")

        while True:
            msg = recv_msg(conn)
            if msg is None:
                break

            if msg["type"] == "JOIN":
                with self.lock:
                    self.clients.append(conn)
                print(f"Client joined: {addr}")

            elif msg["type"] == "READY":
                with self.lock:
                    self.ready_clients.add(conn)
                print(f"Client ready: {addr}")

            elif msg["type"] == "MODEL_ACK":
                with self.lock:
                    self.model_acks.add(msg["client"])
                print(f"ACK from {msg['client']}")

            elif msg["type"] == "UPDATE":
                with self.lock:
                    self.client_updates.append(msg["data"])
                print(f"Update from {addr}")

        conn.close()

    def accept_clients(self, server):
        while True:
            conn, addr = server.accept()
            threading.Thread(
                target=self.handle_client,
                args=(conn, addr),
                daemon=True
            ).start()

    def start(self):
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.bind((HOST, PORT))
        server.listen()

        print(f"[SERVER STARTED] {HOST}:{PORT}")

        threading.Thread(
            target=self.accept_clients,
            args=(server,),
            daemon=True
        ).start()

        print("\nWaiting for clients...\n")

        while len(self.ready_clients) < NUM_CLIENTS:
            print(f"Ready: {len(self.ready_clients)}/{NUM_CLIENTS}")
            time.sleep(1)

        print("\nAll clients ready. Starting training...\n")

        self.run_training()

    def run_training(self):
        for rnd in range(ROUNDS):
            print(f"\n=== ROUND {rnd+1} ===")

            self.client_updates = []
            self.model_acks = set()

            # 🔥 SEND MODEL
            print("Broadcasting model...")
            for c in self.clients:
                send_msg(c, {
                    "type": "MODEL",
                    "data": self.global_model.state_dict()
                })

            # 🔥 WAIT FOR ACKS
            while len(self.model_acks) < len(self.clients):
                print(f"ACKs: {len(self.model_acks)}/{len(self.clients)}")
                time.sleep(1)

            print("All clients received model")

            # 🔥 WAIT FOR UPDATES
            while len(self.client_updates) < len(self.clients):
                print(f"Updates: {len(self.client_updates)}/{len(self.clients)}")
                time.sleep(1)

            print("All updates received")

            deltas = [u["delta"] for u in self.client_updates]
            names = [u["name"] for u in self.client_updates]

            # ---- Krum ----
            _, scores = self.defense.krum(deltas, names)
            selected_idx = [idx for _, idx, _ in sorted(scores)[:TOP_K]]
            selected = [deltas[i] for i in selected_idx]

            # ---- Mean ----
            mean_delta = np.mean(selected, axis=0)

            # ---- CKKS ----
            ctxts = []
            for d in selected:
                ctxt, _, _ = self.crypto.encrypt_vector(d)
                ctxts.append(ctxt)

            agg_ctxt, _ = self.crypto.aggregate_encrypted_vectors(ctxts)
            dec, _ = self.crypto.decrypt_vector(agg_ctxt, len(mean_delta))
            dec_mean = dec / len(selected)

            # ---- Update model ----
            apply_model_delta(self.global_model, dec_mean)

            print("Model updated")


if __name__ == "__main__":
    server = FLServer()
    server.start()