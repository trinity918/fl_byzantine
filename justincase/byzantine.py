import numpy as np


class ByzantineDefense:
    """
    Plaintext Krum / Multi-Krum style defense.
    Operates on model-update vectors in plaintext.
    """

    def __init__(self, f: int):
        self.f = f

    def krum(self, client_vectors, client_names=None):
        n = len(client_vectors)

        if n <= 2 * self.f + 2:
            raise ValueError(f"Krum requires n > 2f + 2 (got n={n}, f={self.f})")

        scores = []

        for i in range(n):
            distances = []
            for j in range(n):
                if i == j:
                    continue
                dist = np.linalg.norm(client_vectors[i] - client_vectors[j])
                distances.append(dist)

            distances.sort()
            score = sum(distances[: n - self.f - 2])

            name = client_names[i] if client_names else f"Client-{i}"
            scores.append((score, i, name))

        scores.sort(key=lambda x: x[0])
        return scores[0][1], scores

    def multikrum(self, client_vectors, m, client_names=None):
        """
        Return indices of the top-m smallest Krum scores.
        """
        _, scores = self.krum(client_vectors, client_names=client_names)
        selected = scores[:m]
        return [idx for _, idx, _ in selected], scores

    def print_scores(self, scores):
        print("\nKrum scores:")
        for score, idx, name in scores:
            print(f"  {name}: {score:.4f}")