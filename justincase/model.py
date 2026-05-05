import copy
import numpy as np
import torch
import torch.nn as nn

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = x.view(-1, 784)
        x = torch.relu(self.fc1(x))
        return self.fc2(x)


def train_local(net, trainloader, epochs=1, lr=0.01):
    net.to(DEVICE)
    net.train()

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(net.parameters(), lr=lr)

    for _ in range(epochs):
        for images, labels in trainloader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = net(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

    return net


def evaluate_accuracy(net, testloader):
    net.to(DEVICE)
    net.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in testloader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = net(images)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    return 100.0 * correct / total


def model_to_vector(net):
    parts = []
    for p in net.parameters():
        parts.append(p.detach().cpu().numpy().ravel())
    return np.concatenate(parts).astype(np.float64)


def vector_to_model(net, vector):
    pointer = 0
    vector = np.asarray(vector, dtype=np.float64)

    with torch.no_grad():
        for param in net.parameters():
            n = param.numel()
            chunk = vector[pointer:pointer + n]
            chunk_tensor = torch.tensor(chunk, dtype=param.dtype, device=DEVICE).view_as(param)
            param.copy_(chunk_tensor)
            pointer += n

    return net


def get_model_delta(base_model, updated_model):
    base_vec = model_to_vector(base_model)
    updated_vec = model_to_vector(updated_model)
    return updated_vec - base_vec


def apply_model_delta(model, delta, scale=1.0):
    delta = np.asarray(delta, dtype=np.float64)
    pointer = 0

    with torch.no_grad():
        for param in model.parameters():
            n = param.numel()
            chunk = delta[pointer:pointer + n] * scale
            chunk_tensor = torch.tensor(chunk, dtype=param.dtype, device=DEVICE).view_as(param)
            param.add_(chunk_tensor)
            pointer += n

    return model


def clone_model(net):
    return copy.deepcopy(net)