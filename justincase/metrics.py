import os
import json
import numpy as np
import matplotlib.pyplot as plt


# =========================================================
# RESEARCH-GRADE METRICS TRACKER
# =========================================================

class MetricsTracker:

    def __init__(
        self,
        save_dir="results"
    ):

        self.save_dir = save_dir

        os.makedirs(
            save_dir,
            exist_ok=True
        )

        # =================================================
        # TELEMETRY STORAGE
        # =================================================

        self.history = {

            # ---------------------------------------------
            # FL
            # ---------------------------------------------

            "round": [],
            "accuracy": [],
            "round_time": [],

            # ---------------------------------------------
            # TRAINING
            # ---------------------------------------------

            "train_time": [],
            "gradient_norm": [],
            "gradient_mean": [],
            "gradient_std": [],

            # ---------------------------------------------
            # ENCRYPTION
            # ---------------------------------------------

            "encryption_time": [],
            "decryption_time": [],
            "aggregation_time": [],
            "ciphertext_size_kb": [],

            # ---------------------------------------------
            # NETWORK
            # ---------------------------------------------

            "latency": [],
            "dropout_rate": [],
            "bandwidth_mb": [],

            # ---------------------------------------------
            # BYZANTINE / SECURITY
            # ---------------------------------------------

            "krum_scores": [],
            "selected_clients": [],
            "detected_byzantine": [],
            "trust_scores": [],
            "anomaly_scores": [],

            # ---------------------------------------------
            # EEG
            # ---------------------------------------------

            "signal_drift": [],
            "temporal_variance": [],
        }

    # =====================================================
    # LOG ROUND
    # =====================================================

    def log_round(

        self,

        rnd,

        accuracy,

        train_time,

        enc_time,

        dec_time,

        ciphertext_size,

        aggregation_time,

        round_time,

        selected_clients,

        gradient_norm=0.0,

        gradient_mean=0.0,

        gradient_std=0.0,

        latency=0.0,

        dropout_rate=0.0,

        bandwidth_mb=0.0,

        krum_scores=None,

        detected_byzantine=0,

        trust_scores=None,

        anomaly_scores=None,

        signal_drift=0.0,

        temporal_variance=0.0,
    ):

        # ---------------------------------------------
        # CORE FL
        # ---------------------------------------------

        self.history["round"].append(rnd)

        self.history["accuracy"].append(
            float(accuracy)
        )

        self.history["round_time"].append(
            float(round_time)
        )

        # ---------------------------------------------
        # TRAINING
        # ---------------------------------------------

        self.history["train_time"].append(
            float(train_time)
        )

        self.history["gradient_norm"].append(
            float(gradient_norm)
        )

        self.history["gradient_mean"].append(
            float(gradient_mean)
        )

        self.history["gradient_std"].append(
            float(gradient_std)
        )

        # ---------------------------------------------
        # CRYPTO
        # ---------------------------------------------

        self.history["encryption_time"].append(
            float(enc_time)
        )

        self.history["decryption_time"].append(
            float(dec_time)
        )

        self.history["aggregation_time"].append(
            float(aggregation_time)
        )

        self.history["ciphertext_size_kb"].append(
            float(ciphertext_size)
        )

        # ---------------------------------------------
        # NETWORK
        # ---------------------------------------------

        self.history["latency"].append(
            float(latency)
        )

        self.history["dropout_rate"].append(
            float(dropout_rate)
        )

        self.history["bandwidth_mb"].append(
            float(bandwidth_mb)
        )

        # ---------------------------------------------
        # BYZANTINE
        # ---------------------------------------------

        self.history["krum_scores"].append(
            krum_scores if krum_scores else []
        )

        self.history["selected_clients"].append(
            selected_clients
        )

        self.history["detected_byzantine"].append(
            detected_byzantine
        )

        self.history["trust_scores"].append(
            trust_scores if trust_scores else []
        )

        self.history["anomaly_scores"].append(
            anomaly_scores if anomaly_scores else []
        )

        # ---------------------------------------------
        # EEG
        # ---------------------------------------------

        self.history["signal_drift"].append(
            float(signal_drift)
        )

        self.history["temporal_variance"].append(
            float(temporal_variance)
        )

    # =====================================================
    # SAVE JSON
    # =====================================================

    def save_json(self):

        path = os.path.join(
            self.save_dir,
            "metrics.json"
        )

        with open(path, "w") as f:

            json.dump(
                self.history,
                f,
                indent=4
            )

        print(
            f"✓ Metrics saved to {path}"
        )

    # =====================================================
    # PLOT UTIL
    # =====================================================

    def save_plot(
        self,
        x,
        y,
        title,
        ylabel,
        filename
    ):

        plt.figure(figsize=(8, 5))

        plt.plot(x, y)

        plt.title(title)

        plt.xlabel("Round")

        plt.ylabel(ylabel)

        plt.grid(True)

        plt.tight_layout()

        plt.savefig(
            os.path.join(
                self.save_dir,
                filename
            )
        )

        plt.close()

    # =====================================================
    # MAIN PLOTS
    # =====================================================

    def plot(self):

        rounds = self.history["round"]

        # -------------------------------------------------
        # ACCURACY
        # -------------------------------------------------

        self.save_plot(
            rounds,
            self.history["accuracy"],
            "Accuracy vs Round",
            "Accuracy (%)",
            "accuracy.png"
        )

        # -------------------------------------------------
        # ROUND TIME
        # -------------------------------------------------

        self.save_plot(
            rounds,
            self.history["round_time"],
            "Round Time",
            "Seconds",
            "round_time.png"
        )

        # -------------------------------------------------
        # ENCRYPTION TIME
        # -------------------------------------------------

        self.save_plot(
            rounds,
            self.history["encryption_time"],
            "Encryption Overhead",
            "Seconds",
            "encryption_time.png"
        )

        # -------------------------------------------------
        # DECRYPTION TIME
        # -------------------------------------------------

        self.save_plot(
            rounds,
            self.history["decryption_time"],
            "Decryption Overhead",
            "Seconds",
            "decryption_time.png"
        )

        # -------------------------------------------------
        # CIPHERTEXT SIZE
        # -------------------------------------------------

        self.save_plot(
            rounds,
            self.history["ciphertext_size_kb"],
            "Ciphertext Size",
            "KB",
            "ciphertext_size.png"
        )

        # -------------------------------------------------
        # GRADIENT NORM
        # -------------------------------------------------

        self.save_plot(
            rounds,
            self.history["gradient_norm"],
            "Gradient Norm",
            "L2 Norm",
            "gradient_norm.png"
        )

        # -------------------------------------------------
        # NETWORK LATENCY
        # -------------------------------------------------

        self.save_plot(
            rounds,
            self.history["latency"],
            "Network Latency",
            "Seconds",
            "latency.png"
        )

        # -------------------------------------------------
        # BANDWIDTH
        # -------------------------------------------------

        self.save_plot(
            rounds,
            self.history["bandwidth_mb"],
            "Bandwidth Usage",
            "MB",
            "bandwidth.png"
        )

        # -------------------------------------------------
        # SIGNAL DRIFT
        # -------------------------------------------------

        self.save_plot(
            rounds,
            self.history["signal_drift"],
            "EEG Signal Drift",
            "Drift Score",
            "signal_drift.png"
        )

        # -------------------------------------------------
        # TEMPORAL VARIANCE
        # -------------------------------------------------

        self.save_plot(
            rounds,
            self.history["temporal_variance"],
            "Temporal Variance",
            "Variance",
            "temporal_variance.png"
        )

        print(
            "✓plots saved"
        )