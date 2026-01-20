import torch
import torch.nn as nn


class DenseNet(nn.Module):
    def __init__(self, input, num_classes):
        super(DenseNet, self).__init__()

        self.flatten = nn.Flatten()

        self.net = nn.Sequential(
            nn.Linear(input, 512),
            nn.ReLU(),

            nn.Linear(512, 256),
            nn.ReLU(),

            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.flatten(x)
        return self.net(x)

if __name__ == "__main__":
    # model = DenseNet(input=28*28, num_classes=10)
    model = DenseNet(input=224*224*3, num_classes=38)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Total parameters:", total_params)


#=========================
# Total parameters: 535818
# Total parameters: 77211942