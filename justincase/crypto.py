import time
import numpy as np
import tenseal as ts


class CKKSManager:
    """
    Chunked CKKS wrapper.
    Encrypts large vectors by splitting them into smaller ciphertext chunks.
    """

    def __init__(
        self,
        poly_modulus_degree=8192,
        coeff_mod_bit_sizes=[60, 40, 40, 60],
        scale=2**40,
        chunk_size=3900,
    ):
        self.poly_modulus_degree = poly_modulus_degree
        self.coeff_mod_bit_sizes = coeff_mod_bit_sizes
        self.scale = scale
        self.chunk_size = chunk_size

        self.context = ts.context(
            ts.SCHEME_TYPE.CKKS,
            poly_modulus_degree=poly_modulus_degree,
            coeff_mod_bit_sizes=coeff_mod_bit_sizes,
        )
        self.context.global_scale = scale
        self.context.generate_galois_keys()

        print("✓ CKKS context initialized")

    def _split_vector(self, vector):
        vector = np.asarray(vector, dtype=np.float64)
        for start in range(0, len(vector), self.chunk_size):
            yield vector[start:start + self.chunk_size]

    def encrypt_vector(self, vector):
        """
        Encrypt a large numpy vector into multiple CKKS ciphertext chunks.
        Returns: (ciphertext_chunks, original_length, encryption_time)
        """
        start = time.time()
        vector = np.asarray(vector, dtype=np.float64)

        ciphertext_chunks = []
        for chunk in self._split_vector(vector):
            ciphertext_chunks.append(ts.ckks_vector(self.context, chunk.tolist()))

        enc_time = time.time() - start
        return ciphertext_chunks, len(vector), enc_time

    def aggregate_encrypted_vectors(self, encrypted_vectors):
        """
        encrypted_vectors = [ [ctxt_chunk0, ctxt_chunk1, ...], ... ]
        Performs chunk-wise addition.
        Returns aggregated ciphertext chunks and aggregation time.
        """
        if not encrypted_vectors:
            raise ValueError("No ciphertexts to aggregate")

        start = time.time()

        base = encrypted_vectors[0]
        agg = [c for c in base]

        for vec in encrypted_vectors[1:]:
            if len(vec) != len(agg):
                raise ValueError("Ciphertext chunk count mismatch")
            for i in range(len(agg)):
                agg[i] += vec[i]

        agg_time = time.time() - start
        return agg, agg_time

    def decrypt_vector(self, ciphertext_chunks, original_length):
        """
        Decrypt chunked ciphertexts back to a single numpy vector.
        """
        start = time.time()

        values = []
        for chunk in ciphertext_chunks:
            values.extend(chunk.decrypt())

        values = np.array(values[:original_length], dtype=np.float64)
        dec_time = time.time() - start
        return values, dec_time

    def ciphertext_size_kb(self, ciphertext_chunks):
        """
        Approximate size of all ciphertext chunks in KB.
        """
        size_bytes = 0
        for chunk in ciphertext_chunks:
            try:
                raw = chunk.serialize()
                size_bytes += len(raw)
            except Exception:
                size_bytes += 0
        return size_bytes / 1024.0