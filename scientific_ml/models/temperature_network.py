import torch
import torch.nn as nn


class TemperatureNetwork(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(4, 64),
            nn.Tanh(),

            nn.Linear(64, 64),
            nn.Tanh(),

            nn.Linear(64, 64),
            nn.Tanh(),

            nn.Linear(64, 1)
        )

    def forward(self, inputs):
        return self.network(inputs)


if __name__ == "__main__":

    model = TemperatureNetwork()

    inputs = torch.tensor([
        [0.5, 0.2, 0.3, 1.0]
    ])

    temperature = model(inputs)

    print("Model Architecture:")
    print(model)

    print("Predicted Temperature:")
    print(temperature.item())