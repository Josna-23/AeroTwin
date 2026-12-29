import torch
import numpy as np
import matplotlib.pyplot as plt
from scientific_ml.models.pinn_model import PINNModel

def generate_heatmap():
    model = PINNModel()

    model.load_state_dict(
        torch.load(
            "temperature_model.pth",
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    resolution = 100

    x = np.linspace(0, 1, resolution)
    y = np.linspace(0, 1, resolution)

    X, Y = np.meshgrid(x, y)

    Z = np.full_like(X, 0.5)
    T = np.full_like(X, 0.5)

    points = np.stack(
        [X.flatten(), Y.flatten(),
         Z.flatten(), T.flatten()],
        axis=1
    )

    inputs = torch.tensor(
        points, dtype=torch.float32
    )

    with torch.no_grad():
        predictions = model(inputs)

    temperature = predictions.numpy().reshape(
        resolution, resolution
    )

    plt.figure(figsize=(8, 6))

    plt.imshow(
        temperature,
        extent=[0, 1, 0, 1],
        origin="lower",
        cmap="hot"
    )

    plt.colorbar(label="Temperature")

    plt.title("PINN Temperature Heatmap")
    plt.xlabel("X Coordinate")
    plt.ylabel("Y Coordinate")

    plt.savefig("temperature_heatmap.png")
    plt.show()

if __name__ == "__main__":
    generate_heatmap()