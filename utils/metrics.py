import torch


def accuracy(outputs, labels):
    """
    outputs: logits (batch_size, num_classes)
    labels: ground truth
    """
    preds = torch.argmax(outputs, dim=1)
    correct = (preds == labels).sum().item()
    return correct / labels.size(0)
