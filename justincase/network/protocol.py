import pickle
import struct


def send_msg(sock, data):
    """
    Send serialized message with length prefix
    """
    serialized = pickle.dumps(data)
    msg = struct.pack(">I", len(serialized)) + serialized
    sock.sendall(msg)


def recv_msg(sock):
    """
    Receive length-prefixed message
    """
    raw_len = recvall(sock, 4)
    if not raw_len:
        return None
    msg_len = struct.unpack(">I", raw_len)[0]
    return pickle.loads(recvall(sock, msg_len))


def recvall(sock, n):
    """
    Receive n bytes
    """
    data = b""
    while len(data) < n:
        packet = sock.recv(n - len(data))
        if not packet:
            return None
        data += packet
    return data