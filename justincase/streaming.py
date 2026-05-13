import time
import numpy as np
import torch

from model import DEVICE


# =========================================================
# EEG STREAM SIMULATOR
# =========================================================

class EEGStreamSimulator:

    """
    Simulates real-time EEG streaming.

    Features:
    - sequential EEG windows
    - online inference
    - streaming latency simulation
    - live prediction loop
    """

    def __init__(

        self,

        model,

        loader,

        detector=None,

        delay=0.10
    ):

        self.model = model.to(DEVICE)

        self.loader = loader

        self.detector = detector

        self.delay = delay

        self.class_names = {

            0: "REST",

            1: "LEFT FIST",

            2: "RIGHT FIST"
        }

    # =====================================================
    # STREAM LOOP
    # =====================================================

    def stream(self):

        print("\n" + "=" * 60)

        print(" LIVE EEG STREAM STARTED ")

        print("=" * 60)

        self.model.eval()

        with torch.no_grad():

            for batch_idx, (signals, labels) in enumerate(self.loader):

                signals = signals.to(DEVICE)

                labels = labels.to(DEVICE)

                outputs = self.model(signals)

                probs = torch.softmax(
                    outputs,
                    dim=1
                )

                preds = torch.argmax(
                    probs,
                    dim=1
                )

                # -------------------------------------------------
                # PROCESS EACH EEG WINDOW
                # -------------------------------------------------

                for i in range(len(preds)):

                    pred = preds[i].item()

                    true = labels[i].item()

                    confidence = torch.max(
                        probs[i]
                    ).item()

                    pred_name = self.class_names.get(
                        pred,
                        str(pred)
                    )

                    true_name = self.class_names.get(
                        true,
                        str(true)
                    )

                    print(
                        f"\nEEG Window {batch_idx}-{i}"
                    )

                    print(
                        f"Prediction : {pred_name}"
                    )

                    print(
                        f"Ground Truth: {true_name}"
                    )

                    print(
                        f"Confidence : {confidence:.4f}"
                    )

                    # ---------------------------------------------
                    # ONLINE DETECTION HOOK
                    # ---------------------------------------------

                    if self.detector is not None:

                        anomaly_score = float(
                            np.max(
                                probs[i]
                                .cpu()
                                .numpy()
                            )
                        )

                        print(
                            f"Online Score: "
                            f"{anomaly_score:.4f}"
                        )

                    # ---------------------------------------------
                    # REAL-TIME DELAY
                    # ---------------------------------------------

                    time.sleep(self.delay)

        print("\n" + "=" * 60)

        print(" EEG STREAM FINISHED ")

        print("=" * 60)


# =========================================================
# QUICK STREAM RUNNER
# =========================================================

def run_live_stream(

    model,

    loader,

    detector=None,

    delay=0.10
):

    simulator = EEGStreamSimulator(

        model=model,

        loader=loader,

        detector=detector,

        delay=delay
    )

    simulator.stream()