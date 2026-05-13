import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# =========================================================
# DEVICE
# =========================================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# =========================================================
# ATTENTION BLOCK
# =========================================================

class TemporalAttention(nn.Module):

    """
    Lightweight temporal attention for EEG sequences.
    """

    def __init__(self, channels):

        super().__init__()

        self.query = nn.Conv1d(
            channels,
            channels // 8,
            kernel_size=1
        )

        self.key = nn.Conv1d(
            channels,
            channels // 8,
            kernel_size=1
        )

        self.value = nn.Conv1d(
            channels,
            channels,
            kernel_size=1
        )

        self.gamma = nn.Parameter(
            torch.zeros(1)
        )

    def forward(self, x):

        B, C, T = x.shape

        q = self.query(x).permute(
            0,
            2,
            1
        )

        k = self.key(x)

        attention = torch.bmm(q, k)

        attention = F.softmax(
            attention,
            dim=-1
        )

        v = self.value(x)

        out = torch.bmm(
            v,
            attention.permute(0, 2, 1)
        )

        out = self.gamma * out + x

        return out


# =========================================================
# EEGNET + ATTENTION
# =========================================================

class Net(nn.Module):

    """
    EEGNet-Attention Hybrid

    Expected Input:
        (batch, channels, time)

    Example:
        (32, 64, 256)
    """

    def __init__(

        self,

        num_channels=64,

        num_classes=3,

        time_samples=256
    ):

        super().__init__()

        # -------------------------------------------------
        # BLOCK 1
        # -------------------------------------------------

        self.temporal_conv = nn.Sequential(

            nn.Conv1d(
                in_channels=num_channels,
                out_channels=32,
                kernel_size=7,
                padding=3,
                bias=False
            ),

            nn.BatchNorm1d(32),

            nn.ELU()
        )

        # -------------------------------------------------
        # BLOCK 2
        # -------------------------------------------------

        self.depthwise_conv = nn.Sequential(

            nn.Conv1d(
                in_channels=32,
                out_channels=64,
                kernel_size=5,
                padding=2,
                groups=32,
                bias=False
            ),

            nn.BatchNorm1d(64),

            nn.ELU(),

            nn.MaxPool1d(2),

            nn.Dropout(0.25)
        )

        # -------------------------------------------------
        # BLOCK 3
        # -------------------------------------------------

        self.separable_conv = nn.Sequential(

            nn.Conv1d(
                in_channels=64,
                out_channels=64,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm1d(64),

            nn.ELU(),

            nn.MaxPool1d(2),

            nn.Dropout(0.25)
        )

        # -------------------------------------------------
        # ATTENTION
        # -------------------------------------------------

        self.attention = TemporalAttention(64)

        # -------------------------------------------------
        # GLOBAL POOL
        # -------------------------------------------------

        self.global_pool = nn.AdaptiveAvgPool1d(1)

        # -------------------------------------------------
        # CLASSIFIER
        # -------------------------------------------------

        self.classifier = nn.Sequential(

            nn.Linear(64, 128),

            nn.ELU(),

            nn.Dropout(0.4),

            nn.Linear(128, num_classes)
        )

    # =====================================================
    # FEATURE EXTRACTION
    # =====================================================

    def forward_features(self, x):

        x = self.temporal_conv(x)

        x = self.depthwise_conv(x)

        x = self.separable_conv(x)

        x = self.attention(x)

        x = self.global_pool(x)

        x = x.squeeze(-1)

        return x

    # =====================================================
    # FORWARD
    # =====================================================

    def forward(self, x):

        x = self.forward_features(x)

        x = self.classifier(x)

        return x


# =========================================================
# LOCAL TRAINING
# =========================================================

def train_local(

    net,

    trainloader,

    epochs=1,

    lr=1e-3
):

    net.to(DEVICE)

    net.train()

    # -----------------------------------------------------
    # CLASS BALANCING
    # -----------------------------------------------------

    labels_all = []

    for _, labels in trainloader:

        labels_all.extend(
            labels.numpy()
        )

    labels_all = np.array(labels_all)

    class_counts = np.bincount(
        labels_all,
        minlength=3
    )

    class_weights = 1.0 / (
        class_counts + 1e-6
    )

    class_weights = torch.tensor(

        class_weights,

        dtype=torch.float32,

        device=DEVICE
    )

    print("\nClass Counts:", class_counts)

    print("Class Weights:", class_weights)

    # -----------------------------------------------------
    # LOSS
    # -----------------------------------------------------

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    # -----------------------------------------------------
    # OPTIMIZER
    # -----------------------------------------------------

    optimizer = torch.optim.AdamW(

        net.parameters(),

        lr=lr,

        weight_decay=1e-4
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(

        optimizer,

        T_max=max(epochs, 1)
    )

    # -----------------------------------------------------
    # TRAINING LOOP
    # -----------------------------------------------------

    for epoch in range(epochs):

        running_loss = 0.0

        for signals, labels in trainloader:

            signals = signals.to(DEVICE)

            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = net(signals)

            loss = criterion(
                outputs,
                labels
            )

            print(
                f"Epoch {epoch+1} "
                f"Loss: {loss.item():.4f}"
            )

            loss.backward()

            # ---------------------------------------------
            # GRADIENT CLIPPING
            # ---------------------------------------------

            torch.nn.utils.clip_grad_norm_(
                net.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            running_loss += loss.item()

        avg_loss = (
            running_loss / len(trainloader)
        )

        print(
            f"\nEpoch {epoch+1} "
            f"Average Loss: "
            f"{avg_loss:.4f}"
        )

        scheduler.step()

    return net


# =========================================================
# EVALUATION
# =========================================================

def evaluate_accuracy(
    net,
    testloader
):

    net.to(DEVICE)

    net.eval()

    correct = 0

    total = 0

    with torch.no_grad():

        for signals, labels in testloader:

            signals = signals.to(DEVICE)

            labels = labels.to(DEVICE)

            outputs = net(signals)

            _, predicted = torch.max(
                outputs,
                1
            )

            total += labels.size(0)

            correct += (
                predicted == labels
            ).sum().item()

    return 100.0 * correct / total


# =========================================================
# MODEL → VECTOR
# =========================================================

def model_to_vector(net):

    parts = []

    for p in net.parameters():

        parts.append(
            p.detach()
            .cpu()
            .numpy()
            .ravel()
        )

    return np.concatenate(parts).astype(
        np.float64
    )


# =========================================================
# VECTOR → MODEL
# =========================================================

def vector_to_model(
    net,
    vector
):

    pointer = 0

    vector = np.asarray(
        vector,
        dtype=np.float64
    )

    with torch.no_grad():

        for param in net.parameters():

            n = param.numel()

            chunk = vector[
                pointer:pointer+n
            ]

            chunk_tensor = torch.tensor(

                chunk,

                dtype=param.dtype,

                device=DEVICE

            ).view_as(param)

            param.copy_(chunk_tensor)

            pointer += n

    return net


# =========================================================
# MODEL DELTA
# =========================================================

def get_model_delta(
    base_model,
    updated_model
):

    base_vec = model_to_vector(
        base_model
    )

    updated_vec = model_to_vector(
        updated_model
    )

    return updated_vec - base_vec


# =========================================================
# APPLY MODEL DELTA
# =========================================================

def apply_model_delta(

    model,

    delta,

    scale=1.0
):

    delta = np.asarray(
        delta,
        dtype=np.float64
    )

    pointer = 0

    with torch.no_grad():

        for param in model.parameters():

            n = param.numel()

            chunk = (
                delta[pointer:pointer+n]
                * scale
            )

            chunk_tensor = torch.tensor(

                chunk,

                dtype=param.dtype,

                device=DEVICE

            ).view_as(param)

            param.add_(chunk_tensor)

            pointer += n

    return model


# =========================================================
# CLONE MODEL
# =========================================================

def clone_model(net):

    return copy.deepcopy(net)