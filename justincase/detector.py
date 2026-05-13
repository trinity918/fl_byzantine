import numpy as np

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


class ByzantineDetector:

    """
    Research-grade Byzantine Detector

    Uses:
    - Isolation Forest
    - Temporal trust smoothing
    - Statistical telemetry analysis

    Detects:
    - anomalous gradients
    - poisoning attempts
    - update outliers
    """

    def __init__(self):

        self.scaler = StandardScaler()

        self.iforest = IsolationForest(

            contamination=0.20,

            random_state=42
        )

        # -------------------------------------------------
        # TRUST MEMORY
        # -------------------------------------------------

        self.client_history = {}

    # =====================================================
    # FEATURE EXTRACTION
    # =====================================================

    def extract_features(
        self,
        update
    ):

        delta = update["delta"]

        stats = update["stats"]

        features = [

            stats["l2_norm"],

            stats["mean"],

            stats["std"],

            stats["max"],

            stats["min"],

            stats["sparsity"],

            stats.get("sign_ratio", 0.0),

            stats.get("energy", 0.0),

            np.mean(np.abs(delta)),

            np.std(delta),

            np.max(np.abs(delta)),
        ]

        return np.array(
            features,
            dtype=np.float32
        )

    # =====================================================
    # BUILD FEATURE MATRIX
    # =====================================================

    def build_matrix(
        self,
        updates
    ):

        matrix = []

        for u in updates:

            feats = self.extract_features(u)

            matrix.append(feats)

        return np.array(matrix)

    # =====================================================
    # TRUST MANAGEMENT
    # =====================================================

    def update_trust(

        self,

        client_name,

        malicious
    ):

        # -------------------------------------------------
        # INIT TRUST
        # -------------------------------------------------

        if client_name not in self.client_history:

            self.client_history[client_name] = 1.0

        # -------------------------------------------------
        # PENALIZE MALICIOUS
        # -------------------------------------------------

        if malicious:

            self.client_history[client_name] = max(

                0.05,

                self.client_history[client_name] * 0.90
            )

        # -------------------------------------------------
        # SLOW RECOVERY
        # -------------------------------------------------

        else:

            self.client_history[client_name] = min(

                1.0,

                self.client_history[client_name] + 0.01
            )

        return self.client_history[client_name]

    # =====================================================
    # DETECTION
    # =====================================================

    def detect(
        self,
        updates
    ):

        X = self.build_matrix(updates)

        X = self.scaler.fit_transform(X)

        # -------------------------------------------------
        # ISOLATION FOREST
        # -------------------------------------------------

        preds = self.iforest.fit_predict(X)

        scores = self.iforest.decision_function(X)

        analysis = []

        for i, p in enumerate(preds):

            malicious = (p == -1)

            trust = self.update_trust(

                updates[i]["name"],

                malicious
            )

            analysis.append({

                "name": updates[i]["name"],

                "malicious": malicious,

                "trust": trust,

                "anomaly_score": float(scores[i]),

                "features": X[i]
            })

        return analysis

    # =====================================================
    # FILTER
    # =====================================================

    def filter_updates(

        self,

        updates,

        analysis,

        trust_threshold=0.35
    ):

        accepted = []

        rejected = []

        for upd, a in zip(
            updates,
            analysis
        ):

            if (

                not a["malicious"]

                and

                a["trust"] >= trust_threshold
            ):

                accepted.append(upd)

            else:

                rejected.append(upd)

        return accepted, rejected

    # =====================================================
    # PRINT
    # =====================================================

    def print_analysis(
        self,
        analysis
    ):

        print("\nAI Byzantine Detector")

        for a in analysis:

            print(

                f"{a['name']} | "

                f"Malicious={a['malicious']} | "

                f"Trust={a['trust']:.2f} | "

                f"Score={a['anomaly_score']:.4f}"
            )