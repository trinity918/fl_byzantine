import torch
import os


def save_checkpoint(
    model,
    round_num,
    path="checkpoints"
):

    os.makedirs(path, exist_ok=True)

    save_path = os.path.join(
        path,
        f"round_{round_num}.pt"
    )

    torch.save({
        "round": round_num,
        "model_state": model.state_dict(),
    }, save_path)

    print(f"✓ Checkpoint saved: {save_path}")