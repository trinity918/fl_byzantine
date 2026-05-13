import time
import numpy as np
import torch

from torch.utils.tensorboard import SummaryWriter

from config import (
    NUM_CLIENTS,
    ROUNDS,
    MAX_BYZANTINE,
    TOP_K,
    BYZANTINE_CLIENT_IDS,
    ATTACK_MAP,
    CKKS_POLY_MODULUS_DEGREE,
    CKKS_COEFF_MOD_BIT_SIZES,
    CKKS_SCALE,
    CKKS_CHUNK_SIZE,
    RESULTS_DIR,
    SEED,
)

from model import (
    Net,
    DEVICE,
    apply_model_delta,
)

from data_utils import (
    build_federated_loaders
)

from byzantine import ByzantineDefense

from detector import ByzantineDetector

from evaluator import EEGEvaluator

from crypto import CKKSManager

from metrics import MetricsTracker

from client import FederatedClient

from checkpoint_utils import save_checkpoint


# =========================================================
# FEDERATED EEG SERVER
# =========================================================

class FederatedServer:

    """
    Research-grade EEG Federated Learning Server
    """

    def __init__(self):

        torch.manual_seed(SEED)

        np.random.seed(SEED)

        # -------------------------------------------------
        # GLOBAL MODEL
        # -------------------------------------------------

        self.global_model = Net().to(DEVICE)

        # -------------------------------------------------
        # BYZANTINE DEFENSE
        # -------------------------------------------------

        self.defense = ByzantineDefense(
            f=MAX_BYZANTINE
        )

        # -------------------------------------------------
        # AI DETECTOR
        # -------------------------------------------------

        self.detector = ByzantineDetector()

        # -------------------------------------------------
        # EVALUATOR
        # -------------------------------------------------

        self.evaluator = EEGEvaluator(
            save_dir=str(RESULTS_DIR)
        )

        # -------------------------------------------------
        # CKKS MANAGER
        # -------------------------------------------------

        self.crypto = CKKSManager(
            poly_modulus_degree=CKKS_POLY_MODULUS_DEGREE,
            coeff_mod_bit_sizes=CKKS_COEFF_MOD_BIT_SIZES,
            scale=CKKS_SCALE,
            chunk_size=CKKS_CHUNK_SIZE,
        )

        # -------------------------------------------------
        # METRICS
        # -------------------------------------------------

        self.metrics = MetricsTracker(
            save_dir=str(RESULTS_DIR)
        )

        # -------------------------------------------------
        # TENSORBOARD
        # -------------------------------------------------

        self.writer = SummaryWriter("logs")

        self.clients = []

        self.test_loader = None

        self.previous_embeddings = None

        self.trust_history = {}

    # =====================================================
    # HEADER
    # =====================================================

    def print_header(self):

        print("=" * 80)

        print(" EEG-BYZSECUREFL ")

        print(
            " Byzantine-Robust Encrypted EEG Federated Learning "
        )

        print("=" * 80)

        print(f"Device: {DEVICE}")

        print(f"Clients: {NUM_CLIENTS}")

        print(f"Rounds: {ROUNDS}")

        print(
            f"Byzantine Clients: "
            f"{BYZANTINE_CLIENT_IDS}"
        )

        print("=" * 80)

    # =====================================================
    # BUILD CLIENTS
    # =====================================================

    def build_clients(self):

        print(
            "\n[1] Building EEG federated clients"
        )

        loaders = build_federated_loaders(
            num_clients=NUM_CLIENTS,
            batch_size=32
        )

        self.clients = []

        for i in range(NUM_CLIENTS):

            byz = i in BYZANTINE_CLIENT_IDS

            attack = ATTACK_MAP.get(
                i,
                "sign_flip"
            )

            client = FederatedClient(
                client_id=i,
                train_loader=loaders[i],
                byzantine=byz,
                attack_name=attack
            )

            self.clients.append(client)

            print(f"✓ {client.name}")

        # -------------------------------------------------
        # TEST LOADER
        # -------------------------------------------------

        self.test_loader = loaders[-1]

    # =====================================================
    # TELEMETRY
    # =====================================================

    def analyze_client_statistics(
        self,
        updates
    ):

        print("\n[2] EEG Update Telemetry")

        suspicious = []

        for u in updates:

            stats = u["stats"]

            print(
                f"{u['name']} | "
                f"L2={stats['l2_norm']:.2f} | "
                f"STD={stats['std']:.4f} | "
                f"Sparsity={stats['sparsity']:.4f}"
            )

            if stats["l2_norm"] > 500:

                suspicious.append(
                    u["name"]
                )

        if suspicious:

            print("\n⚠ Suspicious clients:")

            for s in suspicious:

                print(f"  - {s}")

    # =====================================================
    # TRUST TRACKING
    # =====================================================

    def update_trust_history(
        self,
        analysis
    ):

        for a in analysis:

            name = a["name"]

            trust = a["trust"]

            if name not in self.trust_history:

                self.trust_history[name] = []

            self.trust_history[name].append(
                trust
            )

    # =====================================================
    # MAIN LOOP
    # =====================================================

    def run(self):

        self.print_header()

        self.build_clients()

        # -------------------------------------------------
        # TRAINING ROUNDS
        # -------------------------------------------------

        for rnd in range(ROUNDS):

            round_start = time.time()

            print("\n" + "=" * 40)

            print(f"ROUND {rnd+1}")

            print("=" * 40)

            # =============================================
            # CLIENT TRAINING
            # =============================================

            client_updates = []

            print("\n[3] Local EEG training")

            for client in self.clients:

                print(
                    f"\nTraining {client.name}"
                )

                result = client.local_train_and_update(
                    self.global_model
                )

                if result is not None:

                    client_updates.append(result)

                    print(
                        f"Train Time: "
                        f"{result['train_time']:.2f}s"
                    )

            # =============================================
            # KRUM REQUIREMENT
            # =============================================

            if len(client_updates) <= 2 * MAX_BYZANTINE + 2:

                raise ValueError(
                    "Not enough active clients "
                    "for Krum"
                )

            # =============================================
            # TELEMETRY
            # =============================================

            self.analyze_client_statistics(
                client_updates
            )

            # =============================================
            # DETECTOR
            # =============================================

            print(
                "\n[4] AI Byzantine Detection"
            )

            analysis = self.detector.detect(
                client_updates
            )

            self.detector.print_analysis(
                analysis
            )

            self.update_trust_history(
                analysis
            )

            accepted, rejected = \
                self.detector.filter_updates(
                    client_updates,
                    analysis
                )

            print("\nAccepted Clients:")

            for a in accepted:

                print(f"  - {a['name']}")

            print("\nRejected Clients:")

            for r in rejected:

                print(f"  - {r['name']}")

            # =============================================
            # SAFETY CHECK
            # =============================================

            min_clients_required = (
                2 * MAX_BYZANTINE + 2
            )

            if len(accepted) < min_clients_required:

                print(
                    "\n⚠ Too many rejected clients."
                )

                print(
                    "Falling back to all updates "
                    "for stability."
                )

                accepted = client_updates

            # =============================================
            # KRUM
            # =============================================

            print(
                "\n[5] Robust Aggregation"
            )

            vectors = [
                u["delta"]
                for u in accepted
            ]

            names = [
                u["name"]
                for u in accepted
            ]

            _, scores = self.defense.krum(
                vectors,
                names
            )

            self.defense.print_scores(
                scores
            )

            scores_sorted = sorted(
                scores,
                key=lambda x: x[0]
            )

            top_k = min(
                TOP_K,
                len(scores_sorted)
            )

            selected_indices = [

                idx

                for _, idx, _
                in scores_sorted[:top_k]
            ]

            selected = [

                accepted[i]

                for i in selected_indices
            ]

            print(
                "\nFinal Selected Clients:"
            )

            for s in selected:

                print(f"  - {s['name']}")

            # =============================================
            # PLAINTEXT MEAN
            # =============================================

            selected_deltas = np.array(
                [
                    u["delta"]
                    for u in selected
                ],
                dtype=np.float64
            )

            plaintext_mean = np.mean(
                selected_deltas,
                axis=0
            )

            # =============================================
            # CKKS
            # =============================================

            print(
                "\n[6] CKKS Aggregation"
            )

            encrypted_vectors = []

            enc_times = []

            for u in selected:

                ctxt_chunks, _, enc_time = \
                    self.crypto.encrypt_vector(
                        u["delta"]
                    )

                encrypted_vectors.append(
                    ctxt_chunks
                )

                enc_times.append(enc_time)

            total_enc_time = sum(
                enc_times
            )

            agg_ctxt, agg_time = \
                self.crypto.aggregate_encrypted_vectors(
                    encrypted_vectors
                )

            cipher_size = \
                self.crypto.ciphertext_size_kb(
                    agg_ctxt
                )

            dec_sum, dec_time = \
                self.crypto.decrypt_vector(
                    agg_ctxt,
                    len(plaintext_mean)
                )

            dec_mean = (
                dec_sum / len(selected)
            )

            # =============================================
            # VALIDATION
            # =============================================

            matches = np.allclose(
                dec_mean,
                plaintext_mean,
                atol=1e-2
            )

            print(
                f"CKKS Match: {matches}"
            )

            print(
                f"Cipher Size: "
                f"{cipher_size:.2f} KB"
            )

            # =============================================
            # GLOBAL UPDATE
            # =============================================

            print(
                "\n[7] Updating Global Model"
            )

            apply_model_delta(
                self.global_model,
                dec_mean,
                scale=1.0
            )

            # =============================================
            # MODEL EVALUATION
            # =============================================

            print(
                "\n[8] EEG Evaluation"
            )

            eval_results = \
                self.evaluator.evaluate_model(
                    self.global_model,
                    self.test_loader
                )

            # =============================================
            # EMBEDDINGS + TSNE
            # =============================================

            embeddings, labels = \
                self.evaluator.extract_embeddings(
                    self.global_model,
                    self.test_loader
                )

            self.evaluator.plot_tsne(
                embeddings,
                labels
            )

            signal_drift = \
                self.evaluator.compute_signal_drift(
                    embeddings,
                    self.previous_embeddings
                )

            self.previous_embeddings = embeddings

            # =============================================
            # SIMILARITY MATRIX
            # =============================================

            self.evaluator.plot_similarity_matrix(
                vectors,
                names
            )

            # =============================================
            # TRUST PLOTS
            # =============================================

            self.evaluator.plot_trust_history(
                self.trust_history
            )

            # =============================================
            # CHECKPOINT
            # =============================================

            save_checkpoint(
                self.global_model,
                rnd + 1
            )

            # =============================================
            # TENSORBOARD
            # =============================================

            self.writer.add_scalar(
                "Accuracy",
                eval_results["accuracy"],
                rnd + 1
            )

            self.writer.add_scalar(
                "F1",
                eval_results["f1"],
                rnd + 1
            )

            self.writer.add_scalar(
                "Signal_Drift",
                signal_drift,
                rnd + 1
            )

            # =============================================
            # ROUND METRICS
            # =============================================

            round_time = (
                time.time() - round_start
            )

            gradient_norm = np.mean([
                np.linalg.norm(u["delta"])
                for u in client_updates
            ])

            gradient_mean = np.mean([
                np.mean(u["delta"])
                for u in client_updates
            ])

            gradient_std = np.mean([
                np.std(u["delta"])
                for u in client_updates
            ])

            self.metrics.log_round(

                rnd=rnd + 1,

                accuracy=eval_results["accuracy"],

                train_time=sum(
                    u["train_time"]
                    for u in client_updates
                ),

                enc_time=total_enc_time,

                dec_time=dec_time,

                ciphertext_size=cipher_size,

                aggregation_time=agg_time,

                round_time=round_time,

                selected_clients=len(
                    selected
                ),

                gradient_norm=gradient_norm,

                gradient_mean=gradient_mean,

                gradient_std=gradient_std,

                signal_drift=signal_drift,
            )

            print(
                f"\nAccuracy: "
                f"{eval_results['accuracy']:.4f}"
            )

            print(
                f"F1 Score: "
                f"{eval_results['f1']:.4f}"
            )

            print(
                f"Signal Drift: "
                f"{signal_drift:.4f}"
            )

            print(
                f"Round Time: "
                f"{round_time:.2f}s"
            )

        # -------------------------------------------------
        # SAVE RESULTS
        # -------------------------------------------------

        self.metrics.save_json()

        self.metrics.plot()

        self.writer.close()

        print("\n" + "=" * 80)

        print(
            "SUCCESS: EEG Federated Learning Complete"
        )

        print("=" * 80)