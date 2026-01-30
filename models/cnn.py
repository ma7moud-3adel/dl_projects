import torch
import torch.nn as nn

class CNNNet(nn.Module):
    def __init__(self, in_channels, num_classes):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.flatten = nn.Flatten()
        self.classifier = None
        self.num_classes = num_classes

    def forward(self, x):
        x = self.features(x)
        x = self.flatten(x)

        # build classifier dynamically based on actual feature size
        if self.classifier is None:
            self.classifier = nn.Linear(
                x.shape[1], self.num_classes
            ).to(x.device)

        return self.classifier(x)

if __name__ == "__main__":
    # model = CNNNet(in_channels=1, num_classes=10)
    model = CNNNet(in_channels=3, num_classes=38)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Total parameters:", total_params)

# ==========================
# Total parameters: 51409638
# Total parameters: 51401866
