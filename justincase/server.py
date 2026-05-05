import time
import numpy as np
import torch
from torchvision import datasets, transforms

from config import (
    DATA_DIR,
    NUM_CLIENTS,
    ROUNDS,
    LOCAL_EPOCHS,
    CLIENT_LR,
    BATCH_SIZE,
    TEST_BATCH_SIZE,
    IID_ALPHA,
    BYZANTINE_CLIENT_IDS,
    ATTACK_MAP,
    MAX_BYZANTINE,
    TOP_K,
    CKKS_POLY_MODULUS_DEGREE,
    CKKS_COEFF_MOD_BIT_SIZES,
    CKKS_SCALE,
    CKKS_CHUNK_SIZE,
    RESULTS_DIR,
    SEED,
)
from data_utils import build_client_loaders
from model import Net, DEVICE, evaluate_accuracy, apply_model_delta
from byzantine import ByzantineDefense
from crypto import CKKSManager
from metrics import MetricsTracker
from client import FederatedClient


class FederatedServer:
    def __init__(self):
        torch.manual_seed(SEED)
        np.random.seed(SEED)

        self.global_model = Net().to(DEVICE)
        self.defense = ByzantineDefense(f=MAX_BYZANTINE)
        self.crypto = CKKSManager(
            poly_modulus_degree=CKKS_POLY_MODULUS_DEGREE,
            coeff_mod_bit_sizes=CKKS_COEFF_MOD_BIT_SIZES,
            scale=CKKS_SCALE,
            chunk_size=CKKS_CHUNK_SIZE,
        )
        self.metrics = MetricsTracker(save_dir=str(RESULTS_DIR))

        self.train_loader_list = None
        self.test_loader = None
        self.clients = []

    def load_data_and_build_clients(self):
        train_dataset = datasets.MNIST(
            str(DATA_DIR),
            train=True,
            download=True,
            transform=transforms.ToTensor(),
        )

        test_dataset = datasets.MNIST(
            str(DATA_DIR),
            train=False,
            download=True,
            transform=transforms.ToTensor(),
        )

        self.test_loader = torch.utils.data.DataLoader(
            test_dataset,
            batch_size=TEST_BATCH_SIZE,
            shuffle=False,
        )

        self.train_loader_list = build_client_loaders(
            train_dataset,
            num_clients=NUM_CLIENTS,
            batch_size=BATCH_SIZE,
            alpha=IID_ALPHA,
            seed=SEED,
        )

        self.clients = []
        for i in range(NUM_CLIENTS):
            byz = i in BYZANTINE_CLIENT_IDS
            attack = ATTACK_MAP.get(i, "sign_flip")
            client = FederatedClient(
                client_id=i,
                train_loader=self.train_loader_list[i],
                byzantine=byz,
                attack_name=attack,
            )
            self.clients.append(client)

    def print_header(self):
        print("=" * 72)
        print(" BYZSECUREFL — Client/Server FL + Krum + Chunked CKKS ")
        print("=" * 72)
        print("Device:", DEVICE)
        print("Clients:", NUM_CLIENTS)
        print("Rounds:", ROUNDS)
        print("Top-K:", TOP_K)
        print("Byzantine clients:", BYZANTINE_CLIENT_IDS)
        print("=" * 72)

    def run(self):
        self.print_header()
        self.load_data_and_build_clients()

        for rnd in range(ROUNDS):
            round_start = time.time()
            print("\n" + "=" * 32)
            print(f"ROUND {rnd + 1}")
            print("=" * 32)

            client_updates = []

            # --------------------------
            # Client-side local training
            # --------------------------
            for client in self.clients:
                print(f"\nTraining {client.name}")
                result = client.local_train_and_update(
                    self.global_model,
                    epochs=LOCAL_EPOCHS,
                    lr=CLIENT_LR,
                )
                if result is not None:
                    client_updates.append(result)
                    print(f"Train time: {result['train_time']:.2f}s")
                    print(f"Delta range: [{result['delta'].min():.4f}, {result['delta'].max():.4f}]")

            if len(client_updates) <= 2 * MAX_BYZANTINE + 2:
                raise ValueError(
                    f"Not enough active clients for Krum: got {len(client_updates)}"
                )

            # --------------------------
            # Server-side Byzantine defense
            # --------------------------
            print("\n[1] Byzantine filtering with Krum")
            vectors = [u["delta"] for u in client_updates]
            names = [u["name"] for u in client_updates]

            _, scores = self.defense.krum(vectors, names)
            self.defense.print_scores(scores)

            scores_sorted = sorted(scores, key=lambda x: x[0])
            top_k = min(TOP_K, len(scores_sorted))
            selected_indices = [idx for _, idx, _ in scores_sorted[:top_k]]
            selected = [client_updates[i] for i in selected_indices]

            print(f"\n✓ Selected {len(selected)} clients:")
            for u in selected:
                print(f"  - {u['name']} | Byzantine={u['byzantine']} | Attack={u['attack']}")

            selected_deltas = np.array([u["delta"] for u in selected], dtype=np.float64)
            plaintext_mean_delta = np.mean(selected_deltas, axis=0)

            # --------------------------
            # CKKS encryption + aggregation
            # --------------------------
            print("\n[2] Chunked CKKS encryption / aggregation / decryption")

            encrypted_vectors = []
            enc_times = []
            for u in selected:
                ctxt_chunks, original_len, enc_time = self.crypto.encrypt_vector(u["delta"])
                encrypted_vectors.append(ctxt_chunks)
                enc_times.append(enc_time)

            total_enc_time = sum(enc_times)
            agg_ctxt_chunks, agg_time = self.crypto.aggregate_encrypted_vectors(encrypted_vectors)
            cipher_size_kb = self.crypto.ciphertext_size_kb(agg_ctxt_chunks)
            dec_sum, dec_time = self.crypto.decrypt_vector(agg_ctxt_chunks, len(plaintext_mean_delta))
            dec_mean = dec_sum / len(selected)

            print(f"Encryption time (total): {total_enc_time:.2f}s")
            print(f"Aggregation time: {agg_time:.2f}s")
            print(f"Decryption time: {dec_time:.2f}s")
            print(f"Ciphertext size: {cipher_size_kb:.2f} KB")

            matches = np.allclose(dec_mean, plaintext_mean_delta, atol=1e-2)
            print("Encrypted aggregation matches plaintext mean:", matches)

            # --------------------------
            # Apply update to global model
            # --------------------------
            print("\n[3] Updating global model")
            apply_model_delta(self.global_model, dec_mean, scale=1.0)

            # Broadcast updated model back to clients
            for client in self.clients:
                client.sync_from_global(self.global_model)

            # --------------------------
            # Evaluation
            # --------------------------
            acc = evaluate_accuracy(self.global_model, self.test_loader)
            print(f"Global Test Accuracy: {acc:.2f}%")

            round_time = time.time() - round_start
            print(f"Round time: {round_time:.2f}s")

            self.metrics.log_round(
                rnd=rnd + 1,
                accuracy=acc,
                train_time=sum(u["train_time"] for u in client_updates),
                enc_time=total_enc_time,
                dec_time=dec_time,
                ciphertext_size=cipher_size_kb,
                aggregation_time=agg_time,
                round_time=round_time,
                selected_clients=len(selected),
            )

        self.metrics.save_json()
        self.metrics.plot()

        print("\n" + "=" * 72)
        print("SUCCESS: Federated learning run complete")
        print("=" * 72)