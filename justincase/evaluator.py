import os
import json
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

from sklearn.manifold import TSNE

from sklearn.decomposition import PCA

import seaborn as sns

import torch

from model import DEVICE


# =========================================================
# RESEARCH-GRADE EEG EVALUATOR
# =========================================================

class EEGEvaluator:

    """
    Full neuroscience evaluation engine.

    Handles:
    - EEG classification metrics
    - Byzantine detection metrics
    - trust analysis
    - embedding visualization
    - drift analytics
    """

    def __init__(self, save_dir="results"):

        self.save_dir = save_dir

        os.makedirs(
            save_dir,
            exist_ok=True
        )

    # =====================================================
    # CLASSIFICATION EVALUATION
    # =====================================================

    def evaluate_model(
        self,
        model,
        test_loader
    ):

        model.to(DEVICE)

        model.eval()

        all_preds = []

        all_labels = []

        with torch.no_grad():

            for signals, labels in test_loader:

                signals = signals.to(DEVICE)

                labels = labels.to(DEVICE)

                outputs = model(signals)

                preds = torch.argmax(
                    outputs,
                    dim=1
                )

                all_preds.extend(
                    preds.cpu().numpy()
                )

                all_labels.extend(
                    labels.cpu().numpy()
                )

        all_preds = np.array(all_preds)

        all_labels = np.array(all_labels)

        accuracy = np.mean(
            all_preds == all_labels
        )

        precision = precision_score(
            all_labels,
            all_preds,
            average="macro",
            zero_division=0
        )

        recall = recall_score(
            all_labels,
            all_preds,
            average="macro",
            zero_division=0
        )

        f1 = f1_score(
            all_labels,
            all_preds,
            average="macro",
            zero_division=0
        )

        report = classification_report(
            all_labels,
            all_preds,
            zero_division=0
        )

        cm = confusion_matrix(
            all_labels,
            all_preds
        )

        print("\nEEG Classification Metrics")

        print(f"Accuracy : {accuracy:.4f}")

        print(f"Precision: {precision:.4f}")

        print(f"Recall   : {recall:.4f}")

        print(f"F1 Score : {f1:.4f}")

        print("\nClassification Report")

        print(report)

        self.plot_confusion_matrix(cm)

        return {

            "accuracy": float(accuracy),

            "precision": float(precision),

            "recall": float(recall),

            "f1": float(f1),
        }

    # =====================================================
    # CONFUSION MATRIX
    # =====================================================

    def plot_confusion_matrix(
        self,
        cm
    ):

        plt.figure(figsize=(6, 5))

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues"
        )

        plt.title(
            "EEG Confusion Matrix"
        )

        plt.xlabel("Predicted")

        plt.ylabel("True")

        plt.tight_layout()

        plt.savefig(
            os.path.join(
                self.save_dir,
                "confusion_matrix.png"
            )
        )

        plt.close()

    # =====================================================
    # TRUST EVOLUTION
    # =====================================================

    def plot_trust_history(
        self,
        trust_history
    ):

        plt.figure(figsize=(8, 5))

        for client, history in trust_history.items():

            plt.plot(
                history,
                label=client
            )

        plt.title(
            "Client Trust Evolution"
        )

        plt.xlabel("Round")

        plt.ylabel("Trust Score")

        plt.legend()

        plt.grid(True)

        plt.tight_layout()

        plt.savefig(
            os.path.join(
                self.save_dir,
                "trust_evolution.png"
            )
        )

        plt.close()

    # =====================================================
    # EMBEDDING EXTRACTION
    # =====================================================

    def extract_embeddings(
        self,
        model,
        loader
    ):

        model.to(DEVICE)

        model.eval()

        embeddings = []

        labels_all = []

        with torch.no_grad():

            for signals, labels in loader:

                signals = signals.to(DEVICE)

                feats = model.forward_features(
                    signals
                )

                embeddings.append(
                    feats.cpu().numpy()
                )

                labels_all.append(
                    labels.numpy()
                )

        embeddings = np.concatenate(
            embeddings,
            axis=0
        )

        labels_all = np.concatenate(
            labels_all,
            axis=0
        )

        return embeddings, labels_all

    # =====================================================
    # TSNE VISUALIZATION
    # =====================================================

    def plot_tsne(
        self,
        embeddings,
        labels
    ):

        tsne = TSNE(
            n_components=2,
            perplexity=20,
            random_state=42
        )

        reduced = tsne.fit_transform(
            embeddings
        )

        plt.figure(figsize=(8, 6))

        scatter = plt.scatter(
            reduced[:, 0],
            reduced[:, 1],
            c=labels,
            alpha=0.7
        )

        plt.title(
            "EEG Embedding t-SNE"
        )

        plt.colorbar(scatter)

        plt.tight_layout()

        plt.savefig(
            os.path.join(
                self.save_dir,
                "tsne_embeddings.png"
            )
        )

        plt.close()

    # =====================================================
    # SIGNAL DRIFT
    # =====================================================

    def compute_signal_drift(
        self,
        current_embeddings,
        previous_embeddings
    ):

        if previous_embeddings is None:

            return 0.0

        drift = np.linalg.norm(
            np.mean(current_embeddings, axis=0)
            -
            np.mean(previous_embeddings, axis=0)
        )

        return float(drift)

    # =====================================================
    # CLIENT SIMILARITY MATRIX
    # =====================================================

    def plot_similarity_matrix(
        self,
        client_vectors,
        client_names
    ):

        n = len(client_vectors)

        sim = np.zeros((n, n))

        for i in range(n):

            for j in range(n):

                a = client_vectors[i]

                b = client_vectors[j]

                denom = (
                    np.linalg.norm(a)
                    * np.linalg.norm(b)
                )

                if denom == 0:

                    s = 0.0

                else:

                    s = np.dot(a, b) / denom

                sim[i, j] = s

        plt.figure(figsize=(8, 6))

        sns.heatmap(
            sim,
            xticklabels=client_names,
            yticklabels=client_names,
            cmap="coolwarm",
            annot=True
        )

        plt.title(
            "Client Similarity Matrix"
        )

        plt.tight_layout()

        plt.savefig(
            os.path.join(
                self.save_dir,
                "client_similarity.png"
            )
        )

        plt.close()

    # =====================================================
    # SAVE JSON
    # =====================================================

    def save_results(
        self,
        results,
        filename="evaluation.json"
    ):

        path = os.path.join(
            self.save_dir,
            filename
        )

        with open(path, "w") as f:

            json.dump(
                results,
                f,
                indent=4
            )

        print(
            f"✓ Evaluation saved to {path}"
        )