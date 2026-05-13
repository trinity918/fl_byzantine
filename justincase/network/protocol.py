import pickle
import struct
import zlib
import time
import hashlib
import random
import socket

# =========================================================
# NETWORK SIMULATION CONFIG
# =========================================================

SIMULATE_PACKET_LOSS = False

PACKET_LOSS_PROB = 0.02

SIMULATE_NETWORK_JITTER = True

MIN_JITTER = 0.005

MAX_JITTER = 0.050

SOCKET_TIMEOUT = 30

# =========================================================
# TELEMETRY
# =========================================================

NETWORK_STATS = {

    "bytes_sent": 0,

    "bytes_received": 0,

    "messages_sent": 0,

    "messages_received": 0,

    "compression_ratio": [],
}

# =========================================================
# SERIALIZATION
# =========================================================

def serialize_message(data):

    """
    Serialize + compress message.
    """

    raw = pickle.dumps(
        data,
        protocol=pickle.HIGHEST_PROTOCOL
    )

    compressed = zlib.compress(
        raw,
        level=6
    )

    ratio = len(compressed) / len(raw)

    NETWORK_STATS[
        "compression_ratio"
    ].append(ratio)

    return compressed

# =========================================================
# DESERIALIZATION
# =========================================================

def deserialize_message(blob):

    """
    Decompress + deserialize.
    """

    decompressed = zlib.decompress(blob)

    return pickle.loads(
        decompressed
    )

# =========================================================
# MESSAGE HASH
# =========================================================

def compute_hash(blob):

    return hashlib.sha256(
        blob
    ).hexdigest()

# =========================================================
# SEND MESSAGE
# =========================================================

def send_msg(
    sock,
    data
):

    """
    Research-grade FL transport.

    Features:
    - compression
    - integrity verification
    - telemetry
    - jitter simulation
    """

    try:

        sock.settimeout(
            SOCKET_TIMEOUT
        )

        # -------------------------------------------------
        # JITTER
        # -------------------------------------------------

        if SIMULATE_NETWORK_JITTER:

            time.sleep(
                random.uniform(
                    MIN_JITTER,
                    MAX_JITTER
                )
            )

        # -------------------------------------------------
        # PACKET LOSS
        # -------------------------------------------------

        if SIMULATE_PACKET_LOSS:

            if random.random() < PACKET_LOSS_PROB:

                print(
                    "[NETWORK] Packet dropped"
                )

                return False

        # -------------------------------------------------
        # SERIALIZE
        # -------------------------------------------------

        payload = serialize_message(
            data
        )

        # -------------------------------------------------
        # HASH
        # -------------------------------------------------

        msg_hash = compute_hash(
            payload
        )

        hash_bytes = msg_hash.encode()

        # -------------------------------------------------
        # HEADER
        # -------------------------------------------------

        header = struct.pack(
            ">I",
            len(payload)
        )

        packet = (
            header
            + hash_bytes
            + payload
        )

        # -------------------------------------------------
        # SEND
        # -------------------------------------------------

        sock.sendall(packet)

        # -------------------------------------------------
        # TELEMETRY
        # -------------------------------------------------

        NETWORK_STATS[
            "bytes_sent"
        ] += len(packet)

        NETWORK_STATS[
            "messages_sent"
        ] += 1

        return True

    except Exception as e:

        print(
            f"[NETWORK] Send Error: {e}"
        )

        return False

# =========================================================
# RECEIVE MESSAGE
# =========================================================

def recv_msg(sock):

    """
    Receive compressed FL message.
    """

    try:

        sock.settimeout(
            SOCKET_TIMEOUT
        )

        # -------------------------------------------------
        # RECEIVE HEADER
        # -------------------------------------------------

        raw_len = recvall(
            sock,
            4
        )

        if not raw_len:

            return None

        msg_len = struct.unpack(
            ">I",
            raw_len
        )[0]

        # -------------------------------------------------
        # RECEIVE HASH
        # -------------------------------------------------

        hash_bytes = recvall(
            sock,
            64
        )

        if hash_bytes is None:

            return None

        expected_hash = hash_bytes.decode()

        # -------------------------------------------------
        # RECEIVE PAYLOAD
        # -------------------------------------------------

        payload = recvall(
            sock,
            msg_len
        )

        if payload is None:

            return None

        # -------------------------------------------------
        # VERIFY HASH
        # -------------------------------------------------

        actual_hash = compute_hash(
            payload
        )

        if actual_hash != expected_hash:

            raise ValueError(
                "Message integrity failed"
            )

        # -------------------------------------------------
        # TELEMETRY
        # -------------------------------------------------

        NETWORK_STATS[
            "bytes_received"
        ] += (
            4 + 64 + len(payload)
        )

        NETWORK_STATS[
            "messages_received"
        ] += 1

        # -------------------------------------------------
        # DESERIALIZE
        # -------------------------------------------------

        return deserialize_message(
            payload
        )

    except socket.timeout:

        print(
            "[NETWORK] Receive Timeout"
        )

        return None

    except Exception as e:

        print(
            f"[NETWORK] Receive Error: {e}"
        )

        return None

# =========================================================
# RECVALL
# =========================================================

def recvall(
    sock,
    n
):

    """
    Receive exactly n bytes.
    """

    data = b""

    while len(data) < n:

        try:

            packet = sock.recv(
                n - len(data)
            )

            if not packet:

                return None

            data += packet

        except socket.timeout:

            return None

        except Exception:

            return None

    return data

# =========================================================
# BANDWIDTH REPORT
# =========================================================

def print_network_stats():

    """
    Print transport telemetry.
    """

    sent_mb = (
        NETWORK_STATS["bytes_sent"]
        / (1024 * 1024)
    )

    recv_mb = (
        NETWORK_STATS["bytes_received"]
        / (1024 * 1024)
    )

    ratios = NETWORK_STATS[
        "compression_ratio"
    ]

    avg_ratio = (
        sum(ratios) / len(ratios)
        if ratios else 1.0
    )

    print("\n" + "=" * 60)

    print("NETWORK TELEMETRY")

    print("=" * 60)

    print(
        f"Messages Sent: "
        f"{NETWORK_STATS['messages_sent']}"
    )

    print(
        f"Messages Received: "
        f"{NETWORK_STATS['messages_received']}"
    )

    print(
        f"Data Sent: "
        f"{sent_mb:.2f} MB"
    )

    print(
        f"Data Received: "
        f"{recv_mb:.2f} MB"
    )

    print(
        f"Avg Compression Ratio: "
        f"{avg_ratio:.3f}"
    )

    print("=" * 60)