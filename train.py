import torch
from utils.metrics import accuracy


def _flatten(images, flatten: bool):
    if flatten:
        return images.view(images.size(0), -1)
    return images


def train(model, loader, optimizer, loss_fn, device, flatten: bool = False):
    model.train()

    total_loss = 0
    total_acc = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        images = _flatten(images, flatten)

        optimizer.zero_grad()

        outputs = model(images)
        loss = loss_fn(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_acc += accuracy(outputs, labels)

    return total_loss / len(loader), total_acc / len(loader)


def validate(model, loader, loss_fn, device, flatten: bool = False):
    model.eval()

    total_loss = 0
    total_acc = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            images = _flatten(images, flatten)

            outputs = model(images)
            loss = loss_fn(outputs, labels)

            total_loss += loss.item()
            total_acc += accuracy(outputs, labels)

    return total_loss / len(loader), total_acc / len(loader)
