import os
import json
import matplotlib.pyplot as plt


class MetricsTracker:
    def __init__(self, save_dir="results"):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

        self.history = {
            "round": [],
            "accuracy": [],
            "train_time": [],
            "encryption_time": [],
            "decryption_time": [],
            "ciphertext_size_kb": [],
            "aggregation_time": [],
            "round_time": [],
            "selected_clients": [],
        }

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
    ):
        self.history["round"].append(rnd)
        self.history["accuracy"].append(accuracy)
        self.history["train_time"].append(train_time)
        self.history["encryption_time"].append(enc_time)
        self.history["decryption_time"].append(dec_time)
        self.history["ciphertext_size_kb"].append(ciphertext_size)
        self.history["aggregation_time"].append(aggregation_time)
        self.history["round_time"].append(round_time)
        self.history["selected_clients"].append(selected_clients)

    def save_json(self):
        path = os.path.join(self.save_dir, "metrics.json")
        with open(path, "w") as f:
            json.dump(self.history, f, indent=4)
        print(f"✓ Metrics saved to {path}")

    def plot(self):
        rounds = self.history["round"]

        plt.figure()
        plt.plot(rounds, self.history["accuracy"])
        plt.xlabel("Round")
        plt.ylabel("Accuracy (%)")
        plt.title("Accuracy vs Round")
        plt.savefig(os.path.join(self.save_dir, "accuracy.png"))
        plt.close()

        plt.figure()
        plt.plot(rounds, self.history["train_time"], label="Train")
        plt.plot(rounds, self.history["encryption_time"], label="Encrypt")
        plt.plot(rounds, self.history["decryption_time"], label="Decrypt")
        plt.plot(rounds, self.history["aggregation_time"], label="Aggregate")
        plt.xlabel("Round")
        plt.ylabel("Time (seconds)")
        plt.title("Time Overhead")
        plt.legend()
        plt.savefig(os.path.join(self.save_dir, "time_overhead.png"))
        plt.close()

        plt.figure()
        plt.plot(rounds, self.history["round_time"])
        plt.xlabel("Round")
        plt.ylabel("Seconds")
        plt.title("Total Round Time")
        plt.savefig(os.path.join(self.save_dir, "round_time.png"))
        plt.close()

        print("✓ Plots saved in results/")