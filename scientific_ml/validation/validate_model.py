import torch
import math
from scientific_ml.models.pinn_model import PINNModel

def exact_temperature(x, y, z, t):
    return (
        torch.exp(-3 * math.pi**2 * 0.01 * t)
        * torch.sin(math.pi * x)
        * torch.sin(math.pi * y)
        * torch.sin(math.pi * z)
    )

def validate_model():
    model = PINNModel()
    model.load_state_dict(
        torch.load(
            "temperature_model.pth",
            map_location="cpu",
            weights_only=True
        )
    )
    model.eval()

    points = torch.rand(1000, 4)
    x = points[:, 0:1]
    y = points[:, 1:2]
    z = points[:, 2:3]
    t = points[:, 3:4]

    with torch.no_grad():
        predicted = model(points)
        actual = exact_temperature(x, y, z, t)

        mae = torch.mean(torch.abs(predicted - actual))
        mse = torch.mean((predicted - actual)**2)
        rmse = torch.sqrt(mse)

    print("Model Validation Results")
    print("------------------------")
    print(f"MAE: {mae.item():.6f}")
    print(f"MSE: {mse.item():.6f}")
    print(f"RMSE: {rmse.item():.6f}")

if __name__ == "__main__":
    validate_model()