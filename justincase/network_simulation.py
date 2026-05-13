import threading
import time

from justincase.network.client_node import FLClient

# =========================================================
# CLIENT THREAD
# =========================================================

def launch_client(client_id):

    try:

        client = FLClient(client_id)

        client.connect()

        client.run()

    except Exception as e:

        print(
            f"[Client-{client_id}] ERROR: {e}"
        )

# =========================================================
# MAIN
# =========================================================

def main():

    print("\n" + "=" * 60)

    print("EEG FEDERATED NETWORK SIMULATION")

    print("=" * 60)

    threads = []

    # -----------------------------------------------------
    # LAUNCH CLIENTS
    # -----------------------------------------------------

    for client_id in range(8):

        print(
            f"Launching Client-{client_id}"
        )

        t = threading.Thread(

            target=launch_client,

            args=(client_id,)
        )

        t.start()

        threads.append(t)

        # small delay
        time.sleep(1)

    print(
        "\nAll EEG clients launched\n"
    )

    # -----------------------------------------------------
    # WAIT FOR CLIENTS TO FINISH
    # -----------------------------------------------------

    for t in threads:

        t.join()

    print(
        "\nAll client threads finished"
    )

# =========================================================

if __name__ == "__main__":

    main()