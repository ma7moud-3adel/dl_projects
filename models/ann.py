import torch
import torch.nn as nn


class DenseNet(nn.Module):
    def __init__(self, in_features, num_classes):
        super().__init__()

        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features, 512),
            nn.ReLU(),

            nn.Linear(512, 256),
            nn.ReLU(),

            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.net(x)

if __name__ == "__main__":
    # model = DenseNet(in_features=28*28, num_classes=10)
    model = DenseNet(in_features=224*224*3, num_classes=38)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Total parameters:", total_params)


#=========================
# Total parameters: 535818
# Total parameters: 77211942