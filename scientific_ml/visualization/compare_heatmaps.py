import torch
import math
import numpy as np
import matplotlib.pyplot as plt
from scientific_ml.models.pinn_model import PINNModel

def exact_temperature(x, y, z, t):
    return (
        torch.exp(-3 * math.pi**2 * 0.01 * t)
        * torch.sin(math.pi * x)
        * torch.sin(math.pi * y)
        * torch.sin(math.pi * z)
    )

def compare_heatmaps():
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

    x = inputs[:, 0:1]
    y = inputs[:, 1:2]
    z = inputs[:, 2:3]
    t = inputs[:, 3:4]

    with torch.no_grad():
        predicted = model(inputs)
        actual = exact_temperature(x, y, z, t)

        error = torch.abs(actual - predicted)

    predicted = predicted.numpy().reshape(
        resolution, resolution
    )

    actual = actual.numpy().reshape(
        resolution, resolution
    )

    error = error.numpy().reshape(
        resolution, resolution
    )

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    vmin = min(actual.min(), predicted.min())
    vmax = max(actual.max(), predicted.max())

    im1 = axes[0].imshow(
        actual,
        extent=[0, 1, 0, 1],
        origin="lower",
        cmap="hot",
        vmin=vmin,
        vmax=vmax
    )

    axes[0].set_title("Exact Temperature")
    fig.colorbar(im1, ax=axes[0])

    im2 = axes[1].imshow(
        predicted,
        extent=[0, 1, 0, 1],
        origin="lower",
        cmap="hot",
        vmin=vmin,
        vmax=vmax
    )

    axes[1].set_title("PINN Prediction")
    fig.colorbar(im2, ax=axes[1])

    im3 = axes[2].imshow(
        error,
        extent=[0, 1, 0, 1],
        origin="lower",
        cmap="viridis"
    )

    axes[2].set_title("Absolute Error")
    fig.colorbar(im3, ax=axes[2])

    for ax in axes:
        ax.set_xlabel("X Coordinate")
        ax.set_ylabel("Y Coordinate")

    plt.tight_layout()
    plt.savefig("temperature_comparison.png", dpi=300)
    plt.show()

    print("Temperature comparison completed.")
    print(f"Mean Absolute Error: {error.mean():.6f}")
    print(f"Maximum Error: {error.max():.6f}")

if __name__ == "__main__":
    compare_heatmaps()