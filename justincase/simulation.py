"""
Quick sanity test for Krum + chunked CKKS
"""

import numpy as np
from byzantine import ByzantineDefense
from crypto import CKKSManager


def main():
    defense = ByzantineDefense(f=1)
    crypto = CKKSManager()

    grads = [
        np.ones(5000),
        np.ones(5000) + 0.01,
        np.ones(5000) - 0.01,
        np.ones(5000) + 0.02,
        -5 * np.ones(5000),  # Byzantine
    ]

    names = [
        "Client-0",
        "Client-1",
        "Client-2",
        "Client-3",
        "Client-4 [BYZ]",
    ]

    idx, scores = defense.krum(grads, names)
    defense.print_scores(scores)

    selected = grads[idx]

    ctxt_chunks, length, _ = crypto.encrypt_vector(selected)
    dec, _ = crypto.decrypt_vector(ctxt_chunks, length)

    print("\nDecryption match:", np.allclose(dec, selected, atol=1e-2))


if __name__ == "__main__":
    main()