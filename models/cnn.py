import torch
import torch.nn as nn


class CNNNet(nn.Module):
    def __init__(self, in_channels, num_classes):
        super(CNNNet, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 56 * 56, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)

if __name__ == "__main__":
    # model = CNNNet(in_channels=1, num_classes=10)
    model = CNNNet(in_channels=3, num_classes=38)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Total parameters:", total_params)

# ==========================
# Total parameters: 51409638
# Total parameters: 51401866
