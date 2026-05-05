import socket
import torch
from torchvision import datasets, transforms

from justincase.network.protocol import send_msg, recv_msg
from justincase.model import Net, train_local, model_to_vector
from justincase.attacks import ATTACKS
from justincase.config import *

HOST = "127.0.0.1"
PORT = 5000


class FLClient:
    def __init__(self, client_id):
        self.client_id = client_id
        self.name = f"Client-{client_id}"

        self.net = Net()

        self.train_loader = torch.utils.data.DataLoader(
            datasets.MNIST(
                MNIST_PATH,
                train=True,
                download=True,
                transform=transforms.ToTensor(),
            ),
            batch_size=BATCH_SIZE,
            shuffle=True,
        )

        self.byzantine = client_id in BYZANTINE_CLIENT_IDS

    def connect(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.connect((HOST, PORT))

        send_msg(self.sock, {"type": "JOIN"})
        print(f"[CONNECTED] {self.name}")

        send_msg(self.sock, {"type": "READY"})
        print(f"[READY] {self.name}")

    def run(self):
        while True:
            msg = recv_msg(self.sock)

            if msg is None:
                print(f"[{self.name}] Disconnected")
                break

            if msg["type"] == "MODEL":
                print(f"[{self.name}] Received model")

                self.net.load_state_dict(msg["data"])

                # 🔥 SEND ACK
                send_msg(self.sock, {
                    "type": "MODEL_ACK",
                    "client": self.name
                })

                base = model_to_vector(self.net)

                train_local(self.net, self.train_loader, epochs=LOCAL_EPOCHS)

                updated = model_to_vector(self.net)
                delta = updated - base

                if self.byzantine:
                    attack = ATTACK_MAP.get(self.client_id, "sign_flip")
                    delta = ATTACKS[attack](delta)
                    print(f"[{self.name}] Attack: {attack}")

                send_msg(self.sock, {
                    "type": "UPDATE",
                    "data": {
                        "name": self.name,
                        "delta": delta
                    }
                })

                print(f"[{self.name}] Sent update")


if __name__ == "__main__":
    import sys
    cid = int(sys.argv[1]) if len(sys.argv) > 1 else 0

    client = FLClient(cid)
    client.connect()
    client.run()