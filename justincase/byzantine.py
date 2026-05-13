import numpy as np


class ByzantineDefense:

    """
    Research-grade Byzantine Defense

    Includes:
    - Krum
    - Multi-Krum
    - Trust Scoring
    - Cosine Similarity
    - Statistical Telemetry
    - Adaptive Suspicion Tracking
    """

    def __init__(self, f: int):

        self.f = f

        # ---------------------------------------------
        # Historical trust memory
        # ---------------------------------------------

        self.client_history = {}

    # =====================================================
    # UPDATE STATISTICS
    # =====================================================

    def compute_statistics(self, vector):

        l2_norm = np.linalg.norm(vector)

        mean = np.mean(vector)

        std = np.std(vector)

        sparsity = np.mean(
            np.abs(vector) < 1e-6
        )

        max_val = np.max(np.abs(vector))

        return {
            "l2_norm": float(l2_norm),
            "mean": float(mean),
            "std": float(std),
            "sparsity": float(sparsity),
            "max_abs": float(max_val),
        }

    # =====================================================
    # COSINE SIMILARITY
    # =====================================================

    def cosine_similarity(self, a, b):

        denom = (
            np.linalg.norm(a)
            * np.linalg.norm(b)
        )

        if denom == 0:
            return 0.0

        return float(
            np.dot(a, b) / denom
        )

    # =====================================================
    # KRUM
    # =====================================================

    def krum(
        self,
        client_vectors,
        client_names=None
    ):

        n = len(client_vectors)

        if n <= 2 * self.f + 2:

            raise ValueError(
                f"Krum requires n > 2f + 2 "
                f"(got n={n}, f={self.f})"
            )

        scores = []

        for i in range(n):

            distances = []

            for j in range(n):

                if i == j:
                    continue

                dist = np.linalg.norm(
                    client_vectors[i]
                    - client_vectors[j]
                )

                distances.append(dist)

            distances.sort()

            score = sum(
                distances[: n - self.f - 2]
            )

            name = (
                client_names[i]
                if client_names
                else f"Client-{i}"
            )

            scores.append(
                (score, i, name)
            )

        scores.sort(
            key=lambda x: x[0]
        )

        return scores[0][1], scores

    # =====================================================
    # MULTI-KRUM
    # =====================================================

    def multikrum(
        self,
        client_vectors,
        m,
        client_names=None
    ):

        _, scores = self.krum(
            client_vectors,
            client_names
        )

        selected = scores[:m]

        return (
            [idx for _, idx, _ in selected],
            scores
        )

    # =====================================================
    # TRUST SCORE UPDATE
    # =====================================================

    def update_trust_score(
        self,
        client_name,
        suspicious
    ):

        if client_name not in self.client_history:

            self.client_history[client_name] = {
                "trust": 1.0,
                "suspicious_rounds": 0,
            }

        hist = self.client_history[client_name]

        if suspicious:

            hist["trust"] *= 0.9

            hist["suspicious_rounds"] += 1

        else:

            hist["trust"] = min(
                1.0,
                hist["trust"] + 0.02
            )

        return hist["trust"]

    # =====================================================
    # TELEMETRY ANALYSIS
    # =====================================================

    def analyze_updates(
        self,
        client_vectors,
        client_names
    ):

        analysis = []

        global_mean = np.mean(
            client_vectors,
            axis=0
        )

        for vec, name in zip(
            client_vectors,
            client_names
        ):

            stats = self.compute_statistics(
                vec
            )

            cosine = self.cosine_similarity(
                vec,
                global_mean
            )

            suspicious = False

            # -----------------------------------------
            # HEURISTICS
            # -----------------------------------------

            if stats["l2_norm"] > 500:
                suspicious = True

            if stats["std"] > 5:
                suspicious = True

            if stats["max_abs"] > 50:
                suspicious = True

            if cosine < -0.2:
                suspicious = True

            trust = self.update_trust_score(
                name,
                suspicious
            )

            analysis.append({

                "name": name,

                "stats": stats,

                "cosine": cosine,

                "suspicious": suspicious,

                "trust": trust,
            })

        return analysis

    # =====================================================
    # FILTER BY TRUST
    # =====================================================

    def trust_filter(
        self,
        analysis,
        threshold=0.35
    ):

        accepted = []

        rejected = []

        for item in analysis:

            if item["trust"] >= threshold:

                accepted.append(
                    item["name"]
                )

            else:

                rejected.append(
                    item["name"]
                )

        return accepted, rejected

    # =====================================================
    # PRINT ANALYSIS
    # =====================================================

    def print_analysis(
        self,
        analysis
    ):

        print("\nAdaptive Byzantine Analysis")

        for item in analysis:

            stats = item["stats"]

            print(
                f"\n{item['name']}"
            )

            print(
                f"  Trust: "
                f"{item['trust']:.2f}"
            )

            print(
                f"  Cosine: "
                f"{item['cosine']:.4f}"
            )

            print(
                f"  L2 Norm: "
                f"{stats['l2_norm']:.2f}"
            )

            print(
                f"  STD: "
                f"{stats['std']:.4f}"
            )

            print(
                f"  Sparsity: "
                f"{stats['sparsity']:.4f}"
            )

            print(
                f"  Max Abs: "
                f"{stats['max_abs']:.2f}"
            )

            print(
                f"  Suspicious: "
                f"{item['suspicious']}"
            )

    # =====================================================
    # PRINT KRUM SCORES
    # =====================================================

    def print_scores(
        self,
        scores
    ):

        print("\nKrum scores:")

        for score, idx, name in scores:

            print(
                f"  {name}: "
                f"{score:.4f}"
            )