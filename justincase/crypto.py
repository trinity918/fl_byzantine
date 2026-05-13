import time
import numpy as np
import tenseal as ts


class CKKSManager:

    """
    Research-Grade CKKS Manager

    Features:
    - chunked encryption
    - chunk telemetry
    - precision monitoring
    - aggregation validation
    - ciphertext analytics
    - secure FL aggregation
    """

    # =====================================================
    # INIT
    # =====================================================

    def __init__(

        self,

        poly_modulus_degree=8192,

        coeff_mod_bit_sizes=None,

        scale=2**40,

        chunk_size=3900,
    ):

        if coeff_mod_bit_sizes is None:

            coeff_mod_bit_sizes = [
                60,
                40,
                40,
                60
            ]

        self.poly_modulus_degree = (
            poly_modulus_degree
        )

        self.coeff_mod_bit_sizes = (
            coeff_mod_bit_sizes
        )

        self.scale = scale

        self.chunk_size = chunk_size

        # -------------------------------------------------
        # CKKS CONTEXT
        # -------------------------------------------------

        self.context = ts.context(

            ts.SCHEME_TYPE.CKKS,

            poly_modulus_degree=(
                poly_modulus_degree
            ),

            coeff_mod_bit_sizes=(
                coeff_mod_bit_sizes
            ),
        )

        self.context.global_scale = (
            scale
        )

        self.context.generate_galois_keys()

        # -------------------------------------------------
        # TELEMETRY
        # -------------------------------------------------

        self.total_encryptions = 0

        self.total_decryptions = 0

        self.total_aggregations = 0

        print(
            "✓ Research-grade CKKS initialized"
        )

    # =====================================================
    # VECTOR SPLITTING
    # =====================================================

    def _split_vector(
        self,
        vector
    ):

        vector = np.asarray(
            vector,
            dtype=np.float64
        )

        for start in range(
            0,
            len(vector),
            self.chunk_size
        ):

            yield vector[
                start:start + self.chunk_size
            ]

    # =====================================================
    # ENCRYPT VECTOR
    # =====================================================

    def encrypt_vector(
        self,
        vector
    ):

        """
        Encrypts large vector
        into chunked CKKS ciphertexts.
        """

        start = time.time()

        vector = np.asarray(
            vector,
            dtype=np.float64
        )

        ciphertext_chunks = []

        chunk_stats = []

        # -------------------------------------------------
        # CHUNK ENCRYPTION
        # -------------------------------------------------

        for chunk in self._split_vector(
            vector
        ):

            ctxt = ts.ckks_vector(
                self.context,
                chunk.tolist()
            )

            ciphertext_chunks.append(
                ctxt
            )

            chunk_stats.append({

                "mean": float(
                    np.mean(chunk)
                ),

                "std": float(
                    np.std(chunk)
                ),

                "max_abs": float(
                    np.max(np.abs(chunk))
                ),

                "size": len(chunk),
            })

        enc_time = (
            time.time() - start
        )

        self.total_encryptions += 1

        metadata = {

            "original_length": len(vector),

            "num_chunks": len(
                ciphertext_chunks
            ),

            "chunk_stats": chunk_stats,

            "encryption_time": enc_time,
        }

        return (
            ciphertext_chunks,
            metadata,
            enc_time
        )

    # =====================================================
    # AGGREGATE
    # =====================================================

    def aggregate_encrypted_vectors(
        self,
        encrypted_vectors
    ):

        """
        Chunk-wise encrypted aggregation.
        """

        if not encrypted_vectors:

            raise ValueError(
                "No encrypted vectors"
            )

        start = time.time()

        # -------------------------------------------------
        # INITIALIZE
        # -------------------------------------------------

        agg = [
            chunk
            for chunk in encrypted_vectors[0]
        ]

        # -------------------------------------------------
        # ADDITION
        # -------------------------------------------------

        for vec in encrypted_vectors[1:]:

            if len(vec) != len(agg):

                raise ValueError(
                    "Chunk count mismatch"
                )

            for i in range(len(agg)):

                agg[i] += vec[i]

        agg_time = (
            time.time() - start
        )

        self.total_aggregations += 1

        return agg, agg_time

    # =====================================================
    # DECRYPT VECTOR
    # =====================================================

    def decrypt_vector(
        self,
        ciphertext_chunks,
        original_length
    ):

        """
        Decrypt chunked ciphertexts
        into numpy vector.
        """

        start = time.time()

        values = []

        chunk_errors = []

        # -------------------------------------------------
        # DECRYPT EACH CHUNK
        # -------------------------------------------------

        for chunk in ciphertext_chunks:

            dec = chunk.decrypt()

            values.extend(dec)

            dec_arr = np.array(
                dec,
                dtype=np.float64
            )

            chunk_errors.append({

                "mean": float(
                    np.mean(dec_arr)
                ),

                "std": float(
                    np.std(dec_arr)
                ),

                "max_abs": float(
                    np.max(np.abs(dec_arr))
                ),
            })

        values = np.array(
            values[:original_length],
            dtype=np.float64
        )

        dec_time = (
            time.time() - start
        )

        self.total_decryptions += 1

        metadata = {

            "decryption_time": dec_time,

            "chunk_statistics": (
                chunk_errors
            ),

            "vector_norm": float(
                np.linalg.norm(values)
            ),
        }

        # =================================================
        # MINIMAL FIX:
        # RETURN ONLY 2 VALUES
        # =================================================

        return (
            values,
            dec_time
        )

    # =====================================================
    # CIPHERTEXT SIZE
    # =====================================================

    def ciphertext_size_kb(
        self,
        ciphertext_chunks
    ):

        total_bytes = 0

        for chunk in ciphertext_chunks:

            try:

                raw = chunk.serialize()

                total_bytes += len(raw)

            except Exception:

                pass

        return total_bytes / 1024.0

    # =====================================================
    # VALIDATION
    # =====================================================

    def validate_decryption(

        self,

        plaintext,

        decrypted,

        tolerance=1e-2
    ):

        return np.allclose(

            plaintext,

            decrypted,

            atol=tolerance
        )

    # =====================================================
    # TELEMETRY REPORT
    # =====================================================

    def telemetry_report(self):

        print("\nCKKS TELEMETRY")

        print(
            f"Encryptions: "
            f"{self.total_encryptions}"
        )

        print(
            f"Decryptions: "
            f"{self.total_decryptions}"
        )

        print(
            f"Aggregations: "
            f"{self.total_aggregations}"
        )

        print(
            f"Chunk Size: "
            f"{self.chunk_size}"
        )

        print(
            f"Scale: "
            f"{self.scale}"
        )

        print(
            f"Poly Modulus Degree: "
            f"{self.poly_modulus_degree}"
        )